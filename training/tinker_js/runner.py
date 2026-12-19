"""CPU environment orchestration; model compute is delegated to Tinker.

The environment owns teacher state. Only ``start.messages`` and observations
returned by ``step`` may enter a sampled conversation. Sampled token IDs and
log probabilities are saved verbatim and handed unchanged to the RL adapter.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import selectors
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any

from .adapter import (
    AdapterError,
    ContextOverflow,
    build_handover_opsd_teacher_messages,
    score_handover_continuation,
)
from .learning import (DIFFICULTY_SAMPLING_DEFAULTS, choose_validation_checkpoint, compression_coefficient,
                       curriculum_pick, difficulty_pick, estimate_trace_length_units, execution_advantages,
                       external_prefix_shaping_reward, likelihood_advantages, pick_turn_target, sft_epoch_rows,
                       task_metadata, trace_length_scaling_params, update_curriculum, update_task_difficulty)
from .metrics import paired_statistics, summarize_records, task_eval_bucket
from .spec_to_exec import (
    extract_spec_to_exec_prompt_prefix,
    is_spec_to_exec_row,
)


DEFAULTS: dict[str, Any] = {
    "model": "thinkingmachines/Inkling-2-Mini:peft:65536:free",
    "seed": 17,
    "split_seed": 17,
    "evaluation_seed": 17,
    "effort": 0.5,
    "max_context_tokens": 65536,
    "max_tokens": 2048,
    "temperature": 1.0,
    "learning_rate": 1e-4,
    "sft_learning_rate": 1e-4,
    "rl_learning_rate": 1e-5,
    "sft_weighting": "example",
    "rl_loss_fn": "importance_sampling",
    "rl_loss_fn_config": {},
    "reference_kl_coef": 0.0,
    "reference_kl_clip": 20.0,
    "lora_rank": 32,
    "dataset": "training/fixtures/executor.jsonl",
    "output_dir": "runs/tinker-mini",
    "holdout_fraction": 0.2,
    "validation_fraction": 0.2,
    "sft_epochs": 1,
    "batch_size": 2,
    "rl_steps": 1,
    "group_size": 4,
    "max_turns": 8,
    "max_generated_tokens": 8192,
    "evaluation_samples": 1,
    "max_eval_tasks": None,
    "evaluation_manifest": None,
    "checkpoint_every": 1,
    "length_penalty": 0.25,
    "length_scale_tokens": 2048,
    "length_trace_log_scale": 0.0,
    "length_trace_free_budget_fraction": 0.0,
    "length_trace_penalty_decay": 0.0,
    "length_trace_ref_units": 256.0,
    "code_load_latency_tokens": 0.0,
    "external_prefix_shaping_weight": 0.0,
    "advantage_mode": "decoupled",
    "rl_objective": "likelihood",
    "target_anchor_weight": 0.25,
    "tool_turn_anchor_weight": None,
    "likelihood_std_floor": 0.5,
    "confident_length_std_floor": 64.0,
    "compress_only_accurate_groups": False,
    "compression_ll_threshold": None,
    "opsd_coef": 0.0,
    "opsd_clip": 5.0,
    "opsd_ll_threshold": -0.5,
    "opsd_max_trace_chars": 12000,
    "opsd_teacher": "self",
    "opsd_norm_mode": "trajectory",
    "opsd_center_deltas": False,
    "rl_group_temperature_spread": 0.0,
    "multiturn_rollout_fraction": 0.0,
    "multiturn_opsd_on_failure": False,
    "multiturn_failure_anchor_weight": None,
    "handover_pressure_tokens": None,
    "handover_continuation_opsd": False,
    "enable_handover_on_long_tasks": False,
    "handover_long_task_min_prompt_tokens": 8192,
    "compression_warmup_steps": 0,
    "compression_ramp_steps": 4,
    "compression_min_accuracy": 0.5,
    "validation_every": 25,
    "accuracy_tolerance": 0.02,
    "min_token_saving": 0.1,
    "bootstrap_samples": 1000,
    "confidence_level": 0.95,
    "minimum_evaluation_families": 30,
    "final_test": True,
    "evaluation_only": False,
    "diagnostic_only": False,
    "initial_sft_checkpoint": None,
    "trace_format": "full",
    "reasoning_channel": "auto",
    "prompt_style": "standard",
    "rl_prompts_per_step": 1,
    "rl_token_normalization": "none",
    "rl_max_length_scale": 4.0,
    "rl_min_length_scale": 0.25,
    "rl_length_norm_floor_tokens": 64,
    "rollout_concurrency": 1,
    "lr_schedule": "constant",
    "lr_warmup_fraction": 0.0,
    "lr_min_ratio": 0.1,
    "checkpoint_every_update": True,
    "recovery_checkpoint_ttl_seconds": 86400,
    "enforce_turn_budget": False,
    "curriculum": {"enabled": False, "retention_fraction": 0.25, "groups_per_tier": 20,
                   "window_groups": 20, "minimum_groups": 4, "advance_success_rate": 0.25},
    "difficulty_sampling": copy.deepcopy(DIFFICULTY_SAMPLING_DEFAULTS),
    "bridge_timeout_seconds": 60,
    "skip_failed_exports": True,
    "tolerate_rollout_errors": False,
    "skip_baseline_eval": False,
    "rollback_on_validation_regression": True,
    "mid_rollout_loop_guard": False,
}


def resolve_reasoning_channel(config: dict) -> str:
    channel = config.get("reasoning_channel", "auto")
    if channel == "auto":
        return "thinking" if config.get("effort", 0.5) > 0 else "text"
    return channel


def scheduled_learning_rate(base_lr: float, step_index: int, total_steps: int, config: dict) -> float:
    """Optional linear warmup + cosine/linear decay; constant by default."""
    schedule = config.get("lr_schedule", "constant")
    if schedule == "constant" or total_steps <= 1:
        return base_lr
    min_lr = base_lr * config.get("lr_min_ratio", 0.1)
    warmup_steps = int(round(total_steps * config.get("lr_warmup_fraction", 0.0)))
    step = max(0, min(step_index, total_steps - 1))
    if warmup_steps > 0 and step < warmup_steps:
        return min_lr + (base_lr - min_lr) * ((step + 1) / warmup_steps)
    decay_steps = max(1, total_steps - warmup_steps - 1)
    progress = min(1.0, max(0.0, (step - warmup_steps) / decay_steps))
    if schedule == "linear":
        return base_lr - (base_lr - min_lr) * progress
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def json_text(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def json_preserve_order(value: Any) -> str:
    """Serialize JSON preserving JS own-property insertion order."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def digest(value: Any) -> str:
    return hashlib.sha256(json_text(value).encode()).hexdigest()


def implementation_identity(repo: Path) -> dict:
    """Bind experiments to Tinker-relevant executable sources and locked dependencies.

    Scoped to the runtime, host boundary, Tinker JS modules, and Python trainer
    so unrelated documentation or legacy repo cleanups do not invalidate studies.
    """
    paths: set[Path] = set()
    paths.update((repo / "training/tinker_js").glob("*.py"))
    paths.update((repo / "training/tinker_py").glob("*.py"))
    paths.update((repo / "training/tinker_sql").glob("*.py"))
    paths.update((repo / "training/tinker_multilang").glob("*.py"))
    paths.update((repo / "src/training").glob("tinker-*.js"))
    paths.update((repo / "src/host").glob("*.js"))
    for relative in (
        "tools/tinker-execution.mjs",
        "tools/effectful-reference-worker.mjs",
        "tools/tinker-execution-py.py",
        "tools/python-reference-worker.py",
        "src/runtime.js",
        "src/frontend.js",
        "src/values.js",
        "src/typescript.js",
        "src/semantic/normalize.js",
        "src/semantic/source-reference.js",
        "src/training/native-trace.js",
        "src/training/fixture-broker.js",
        "src/training/graph.js",
        "src/training/data-graph-contract.js",
        "src/training/profile.js",
        "package-lock.json",
        "training/uv.lock",
    ):
        path = repo / relative
        if path.is_file():
            paths.add(path)
    entries = [(str(path.relative_to(repo)), hashlib.sha256(path.read_bytes()).hexdigest())
               for path in sorted(paths)]
    try:
        revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True,
                                  text=True, timeout=10, check=False)
        commit = revision.stdout.strip() if revision.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        commit = None
    return {"hash": digest(entries), "files": len(entries), "git_revision": commit}


def _sync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)
    _sync_directory(path.parent)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w") as handle:
        for row in rows:
            handle.write(json_preserve_order(row) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)
    _sync_directory(path.parent)


def append_jsonl(path: Path, row: dict, *, durable: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.write(json_preserve_order(row) + "\n")
        handle.flush()
        if durable:
            os.fsync(handle.fileno())
    if durable:
        _sync_directory(path.parent)


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open() as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError as error:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {error}") from error
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
            rows.append(row)
    return rows


def load_config(path: Path | None = None, overrides: dict | None = None) -> dict:
    config = copy.deepcopy(DEFAULTS)
    if path:
        supplied = json.loads(path.read_text())
        if not isinstance(supplied, dict):
            raise ValueError("experiment config must be an object")
        config.update(supplied)
    config.update({key: value for key, value in (overrides or {}).items() if value is not None})
    for name in ("seed", "split_seed", "evaluation_seed"):
        if (isinstance(config[name], bool) or not isinstance(config[name], int)
                or not 0 <= config[name] < 2147483648):
            raise ValueError(f"{name} must be an integer in [0, 2**31)")
    if not isinstance(config["final_test"], bool):
        raise ValueError("final_test must be a boolean")
    for name in ("evaluation_only", "diagnostic_only"):
        if not isinstance(config[name], bool):
            raise ValueError(f"{name} must be a boolean")
    if config["diagnostic_only"]:
        config["evaluation_only"] = True
        if config["holdout_fraction"] != 0 or config["validation_fraction"] != 0:
            raise ValueError("diagnostic_only datasets require zero holdout_fraction and validation_fraction and explicit test splits")
    reactive_turns = config.get("reactive_max_turns")
    if reactive_turns is not None and (type(reactive_turns) is not int or reactive_turns < 1):
        raise ValueError("reactive_max_turns must be a positive integer")
    initial = config["initial_sft_checkpoint"]
    if initial is not None:
        if (not isinstance(initial, dict) or set(initial) != {"training_path", "sampler_path"}
                or any(not isinstance(value, str) or not value.startswith("tinker://") or len(value) <= 9 for value in initial.values())):
            raise ValueError("initial_sft_checkpoint requires Tinker training_path and sampler_path")
    for name in ("max_context_tokens", "max_tokens", "batch_size", "group_size", "max_turns",
                 "max_generated_tokens", "evaluation_samples", "checkpoint_every", "length_scale_tokens",
                 "bootstrap_samples", "minimum_evaluation_families", "rl_prompts_per_step",
                 "rollout_concurrency", "recovery_checkpoint_ttl_seconds",
                 "handover_long_task_min_prompt_tokens"):
        value = config[name]
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    for name in ("checkpoint_every_update", "enforce_turn_budget",
                 "compress_only_accurate_groups", "multiturn_opsd_on_failure",
                 "handover_continuation_opsd", "enable_handover_on_long_tasks",
                 "opsd_center_deltas"):
        if not isinstance(config[name], bool):
            raise ValueError(f"{name} must be a boolean")
    if config["multiturn_failure_anchor_weight"] is not None:
        val = config["multiturn_failure_anchor_weight"]
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val < 0:
            raise ValueError("multiturn_failure_anchor_weight must be null or finite and nonnegative")
    if config["rl_max_length_scale"] is not None:
        val = config["rl_max_length_scale"]
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val < 1.0:
            raise ValueError("rl_max_length_scale must be null or >= 1.0")
    if config["rl_min_length_scale"] is not None:
        val = config["rl_min_length_scale"]
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or not 0.0 < val <= 1.0:
            raise ValueError("rl_min_length_scale must be null or in (0, 1]")
    if (isinstance(config["rl_length_norm_floor_tokens"], bool)
            or not isinstance(config["rl_length_norm_floor_tokens"], int)
            or config["rl_length_norm_floor_tokens"] <= 0):
        raise ValueError("rl_length_norm_floor_tokens must be a positive integer")
    pressure_toks = config.get("handover_pressure_tokens")
    if pressure_toks is not None and (isinstance(pressure_toks, bool) or not isinstance(pressure_toks, int) or pressure_toks <= 0):
        raise ValueError("handover_pressure_tokens must be null or a positive integer")
    for name in ("sft_epochs", "rl_steps", "validation_every", "compression_warmup_steps", "compression_ramp_steps"):
        if isinstance(config[name], bool) or not isinstance(config[name], int) or config[name] < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    if config["group_size"] < 2:
        raise ValueError("group_size must be at least two for group-relative RL")
    maximum = config["max_eval_tasks"]
    if maximum is not None and (isinstance(maximum, bool) or not isinstance(maximum, int) or maximum <= 0):
        raise ValueError("max_eval_tasks must be null for the full split or a positive integer")
    for name in ("holdout_fraction", "validation_fraction"):
        if not 0 <= config[name] < 1:
            raise ValueError(f"{name} must be in [0, 1)")
    if config["holdout_fraction"] + config["validation_fraction"] >= 1:
        raise ValueError("held-out fractions must leave training families")
    if not 0 <= config["length_penalty"] < 1:
        raise ValueError("length_penalty must be in [0, 1), so every verified success beats failure")
    for name in ("length_trace_log_scale", "length_trace_penalty_decay"):
        value = config[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative")
    free_frac = config["length_trace_free_budget_fraction"]
    if isinstance(free_frac, bool) or not isinstance(free_frac, (int, float)) or not math.isfinite(free_frac) or not 0 <= free_frac <= 2:
        raise ValueError("length_trace_free_budget_fraction must be finite in [0, 2]")
    ref_units = config["length_trace_ref_units"]
    if isinstance(ref_units, bool) or not isinstance(ref_units, (int, float)) or not math.isfinite(ref_units) or ref_units <= 0:
        raise ValueError("length_trace_ref_units must be finite and positive")
    if (isinstance(config["code_load_latency_tokens"], bool)
            or not isinstance(config["code_load_latency_tokens"], (int, float))
            or not math.isfinite(config["code_load_latency_tokens"])
            or config["code_load_latency_tokens"] < 0):
        raise ValueError("code_load_latency_tokens must be finite and nonnegative")
    for name in ("learning_rate", "sft_learning_rate", "rl_learning_rate", "reference_kl_clip",
                 "bridge_timeout_seconds", "confident_length_std_floor"):
        value = config[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    if (isinstance(config["reference_kl_coef"], bool) or not isinstance(config["reference_kl_coef"], (int, float))
            or not math.isfinite(config["reference_kl_coef"]) or config["reference_kl_coef"] < 0):
        raise ValueError("reference_kl_coef must be finite and nonnegative")
    if (isinstance(config["target_anchor_weight"], bool) or not isinstance(config["target_anchor_weight"], (int, float))
            or not math.isfinite(config["target_anchor_weight"]) or config["target_anchor_weight"] < 0):
        raise ValueError("target_anchor_weight must be finite and nonnegative")
    if config["tool_turn_anchor_weight"] is not None:
        if (isinstance(config["tool_turn_anchor_weight"], bool)
                or not isinstance(config["tool_turn_anchor_weight"], (int, float))
                or not math.isfinite(config["tool_turn_anchor_weight"])
                or config["tool_turn_anchor_weight"] < 0):
            raise ValueError("tool_turn_anchor_weight must be null or finite and nonnegative")
    if config["compression_ll_threshold"] is not None:
        if (isinstance(config["compression_ll_threshold"], bool)
                or not isinstance(config["compression_ll_threshold"], (int, float))
                or not math.isfinite(config["compression_ll_threshold"])):
            raise ValueError("compression_ll_threshold must be null or finite")
    if (isinstance(config["likelihood_std_floor"], bool) or not isinstance(config["likelihood_std_floor"], (int, float))
            or not math.isfinite(config["likelihood_std_floor"]) or config["likelihood_std_floor"] < 0):
        raise ValueError("likelihood_std_floor must be finite and nonnegative")
    if (isinstance(config["opsd_coef"], bool) or not isinstance(config["opsd_coef"], (int, float))
            or not math.isfinite(config["opsd_coef"]) or config["opsd_coef"] < 0):
        raise ValueError("opsd_coef must be finite and nonnegative")
    if (isinstance(config["opsd_clip"], bool) or not isinstance(config["opsd_clip"], (int, float))
            or not math.isfinite(config["opsd_clip"]) or config["opsd_clip"] <= 0):
        raise ValueError("opsd_clip must be finite and positive")
    if config["opsd_ll_threshold"] is not None:
        if (isinstance(config["opsd_ll_threshold"], bool)
                or not isinstance(config["opsd_ll_threshold"], (int, float))
                or not math.isfinite(config["opsd_ll_threshold"])):
            raise ValueError("opsd_ll_threshold must be null or finite")
    if (isinstance(config["opsd_max_trace_chars"], bool) or not isinstance(config["opsd_max_trace_chars"], int)
            or config["opsd_max_trace_chars"] <= 0):
        raise ValueError("opsd_max_trace_chars must be a positive integer")
    if config["opsd_teacher"] not in {"self", "reference"}:
        raise ValueError("opsd_teacher must be self or reference")
    for name in ("accuracy_tolerance", "min_token_saving", "compression_min_accuracy",
                 "rl_group_temperature_spread", "multiturn_rollout_fraction",
                 "external_prefix_shaping_weight"):
        value = config[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"{name} must be finite in [0, 1]")
    if not isinstance(config["confidence_level"], (int, float)) or not 0 < config["confidence_level"] < 1:
        raise ValueError("confidence_level must be in (0, 1)")
    for name, choices in (("advantage_mode", {"decoupled", "centered"}),
                          ("rl_objective", {"likelihood", "compression", "correctness"}),
                          ("sft_weighting", {"example", "token"}),
                          ("rl_loss_fn", {"importance_sampling", "ppo"}),
                          ("trace_format", {"full", "compact", "actions-only"}),
                          ("reasoning_channel", {"auto", "thinking", "text"}),
                          ("rl_token_normalization", {"none", "trajectory"}),
                          ("opsd_norm_mode", {"trajectory", "sqrt", "none"}),
                          ("lr_schedule", {"constant", "cosine", "linear"}),
                          ("prompt_style", {"standard", "concise"})):
        if config[name] not in choices:
            raise ValueError(f"{name} must be one of {sorted(choices)}")
    if (isinstance(config["lr_warmup_fraction"], bool) or not isinstance(config["lr_warmup_fraction"], (int, float))
            or not math.isfinite(config["lr_warmup_fraction"]) or not 0 <= config["lr_warmup_fraction"] <= 0.5):
        raise ValueError("lr_warmup_fraction must be finite in [0, 0.5]")
    if (isinstance(config["lr_min_ratio"], bool) or not isinstance(config["lr_min_ratio"], (int, float))
            or not math.isfinite(config["lr_min_ratio"]) or not 0 < config["lr_min_ratio"] <= 1):
        raise ValueError("lr_min_ratio must be finite in (0, 1]")
    loss_config = config["rl_loss_fn_config"]
    if (not isinstance(loss_config, dict)
            or any(not isinstance(key, str) or isinstance(value, bool) or not isinstance(value, (int, float))
                   or not math.isfinite(value) or value <= 0 for key, value in loss_config.items())):
        raise ValueError("rl_loss_fn_config must map names to finite positive numbers")
    if config["rl_loss_fn"] == "importance_sampling" and loss_config:
        raise ValueError("importance_sampling does not accept PPO clipping configuration")
    if config["rl_loss_fn"] == "ppo" and set(loss_config) - {"clip_low_threshold", "clip_high_threshold"}:
        raise ValueError("PPO supports clip_low_threshold and clip_high_threshold")
    if loss_config.get("clip_low_threshold", 0.8) >= 1 or loss_config.get("clip_high_threshold", 1.2) <= 1:
        raise ValueError("PPO clipping thresholds must bracket one")
    if config["evaluation_manifest"] is not None and not isinstance(config["evaluation_manifest"], (str, dict)):
        raise ValueError("evaluation_manifest must be a path or a split-to-IDs object")
    curriculum = config["curriculum"]
    if not isinstance(curriculum, dict) or not isinstance(curriculum.get("enabled", False), bool):
        raise ValueError("curriculum must be an object with boolean enabled")
    curriculum = {**DEFAULTS["curriculum"], **curriculum}
    for name in ("groups_per_tier", "window_groups", "minimum_groups"):
        value = curriculum[name]
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"curriculum.{name} must be a positive integer")
    if curriculum["minimum_groups"] > curriculum["window_groups"]:
        raise ValueError("curriculum.minimum_groups exceeds its history window")
    for name, upper in (("retention_fraction", .9), ("advance_success_rate", 1.0)):
        value = curriculum[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= upper:
            raise ValueError(f"curriculum.{name} must be finite in [0, {upper}]")
    config["curriculum"] = curriculum
    ds = config["difficulty_sampling"]
    if not isinstance(ds, dict) or not isinstance(ds.get("enabled", False), bool):
        raise ValueError("difficulty_sampling must be an object with boolean enabled")
    unknown_ds = set(ds) - set(DEFAULTS["difficulty_sampling"])
    if unknown_ds:
        raise ValueError(f"difficulty_sampling has unsupported fields: {sorted(unknown_ds)}")
    ds = {**DEFAULTS["difficulty_sampling"], **ds}
    for name in ("effectful_boost", "unit_test_boost", "tier5_boost", "long_boost",
                 "hard_weight", "easy_weight", "tool_turn_boost", "easy_token_threshold",
                 "polyglot_boost", "handover_boost", "cli_stateful_boost", "spec_to_exec_boost"):
        value = ds[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"difficulty_sampling.{name} must be finite and positive")
    if ds.get("max_weight") is not None:
        mw = ds["max_weight"]
        if isinstance(mw, bool) or not isinstance(mw, (int, float)) or not math.isfinite(mw) or mw <= 0:
            raise ValueError("difficulty_sampling.max_weight must be null or finite and positive")
    for name in ("hard_ll_threshold", "easy_ll_threshold"):
        value = ds[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"difficulty_sampling.{name} must be finite")
    if ds["hard_ll_threshold"] > ds["easy_ll_threshold"]:
        raise ValueError("difficulty_sampling.hard_ll_threshold must not exceed easy_ll_threshold")
    config["difficulty_sampling"] = ds
    if not 0 <= config["effort"] < 1:
        raise ValueError("effort must be in [0, 1)")
    if config["bridge_timeout_seconds"] <= 0:
        raise ValueError("bridge_timeout_seconds must be positive")
    return config


class BridgeError(RuntimeError):
    pass


class RolloutError(BridgeError):
    """Infrastructure failure with every sample already received attached."""

    def __init__(self, message: str, record: dict):
        super().__init__(message)
        self.record = record


class _JsonlWorker:
    """One owned line-delimited JSON worker subprocess with bounded waits."""

    def __init__(self, command: list[str], cwd: Path, timeout: float, label: str):
        self.timeout = timeout
        self.label = label
        self._sequence = 0
        self._buffer = b""
        self._poisoned = False
        self._closed = False
        self._stderr = tempfile.TemporaryFile()
        self.process = subprocess.Popen(
            command, cwd=cwd,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._stderr,
        )
        self._selector = selectors.DefaultSelector()
        self._selector.register(self.process.stdout, selectors.EVENT_READ)

    def _poison_and_close(self) -> None:
        self._poisoned = True
        try:
            self.close()
        except Exception:
            pass

    def is_healthy(self) -> bool:
        return (not self._poisoned) and (not self._closed) and (self.process.poll() is None)

    def request(self, op: str, payload: dict[str, Any]) -> dict:
        if not self.is_healthy():
            raise BridgeError(f"{self.label} worker is closed or poisoned")
        self._sequence += 1
        request = {"id": self._sequence, "op": op, **payload}
        assert self.process.stdin is not None
        try:
            self.process.stdin.write((json_preserve_order(request) + "\n").encode())
            self.process.stdin.flush()
        except (BrokenPipeError, OSError) as error:
            self._poison_and_close()
            raise BridgeError(f"{self.label} exited before accepting a request") from error
        deadline = time.monotonic() + self.timeout
        while b"\n" not in self._buffer:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not self._selector.select(remaining):
                self._poison_and_close()
                raise BridgeError(f"{self.label} exceeded {self.timeout:g}s for {op}")
            data = os.read(self.process.stdout.fileno(), 65536)
            if not data:
                self._stderr.seek(0)
                detail = self._stderr.read().decode(errors="replace")[-2000:]
                self._poison_and_close()
                raise BridgeError(f"{self.label} exited during {op}: {detail}")
            self._buffer += data
            if len(self._buffer) > 128 * 1024 * 1024:
                self._poison_and_close()
                raise BridgeError(f"{self.label} response exceeded 128 MiB")
        line, self._buffer = self._buffer.split(b"\n", 1)
        try:
            response = json.loads(line)
        except ValueError as error:
            self._poison_and_close()
            raise BridgeError(f"{self.label} emitted non-JSON stdout") from error
        if response.get("id") != self._sequence:
            self._poison_and_close()
            raise BridgeError(f"{self.label} response ID mismatch")
        if not response.get("ok"):
            raise BridgeError(f"{self.label} {op} failed: {response.get('error', 'unknown error')}")
        return response["result"]

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self.process.stdin:
                self.process.stdin.close()
        except Exception:
            pass
        try:
            self.process.wait(timeout=1.5)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            try:
                self.process.wait(timeout=1.5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        try:
            self._selector.close()
        except Exception:
            pass
        try:
            if self.process.stdout:
                self.process.stdout.close()
        except Exception:
            pass
        try:
            self._stderr.close()
        except Exception:
            pass


class Bridge:
    """Owned JS/TS Node worker plus lazy Python worker for mixed-language dispatch."""

    def __init__(self, repo: Path, timeout: float = 60):
        self.repo = Path(repo).resolve()
        self.timeout = timeout
        self._lock = threading.Lock()
        self._js_worker = _JsonlWorker(
            ["node", str(self.repo / "tools/tinker-execution.mjs")],
            self.repo, timeout, "JS environment",
        )
        self.process = self._js_worker.process
        self._py_worker: _JsonlWorker | None = None
        self._session_backends: dict[str, str] = {}

    @staticmethod
    def _py_languages() -> frozenset[str]:
        try:
            from tinker_multilang.execution import MULTILANG_LANGUAGES
            return frozenset(("py", "sql", *MULTILANG_LANGUAGES))
        except Exception:
            return frozenset((
                "py", "sql", "java", "rust", "go", "ruby", "php", "c", "cpp",
                "bash", "perl", "tcl", "awk", "lua", "jq", "zig", "racket", "haskell", "lean", "dafny",
            ))

    @staticmethod
    def _is_py_task(task: Any) -> bool:
        if not isinstance(task, dict):
            return False
        inner = task.get("task") if isinstance(task.get("task"), dict) else task
        return inner.get("worldMode") == "reactive" or inner.get("language") in Bridge._py_languages()

    def _drop_sessions_for(self, backend: str) -> None:
        stale = [sid for sid, b in self._session_backends.items() if b == backend]
        for sid in stale:
            self._session_backends.pop(sid, None)

    def _worker_for(self, backend: str) -> _JsonlWorker:
        if backend == "py":
            if self._py_worker is None or not self._py_worker.is_healthy():
                if self._py_worker is not None:
                    self._py_worker.close()
                    self._drop_sessions_for("py")
                self._py_worker = _JsonlWorker(
                    [sys.executable, str(self.repo / "tools/tinker-execution-py.py")],
                    self.repo, self.timeout, "Python environment",
                )
            return self._py_worker
        if self._js_worker is None or not self._js_worker.is_healthy():
            if self._js_worker is not None:
                self._js_worker.close()
                self._drop_sessions_for("js")
            self._js_worker = _JsonlWorker(
                ["node", str(self.repo / "tools/tinker-execution.mjs")],
                self.repo, self.timeout, "JS environment",
            )
            self.process = self._js_worker.process
        return self._js_worker

    def request(self, op: str, **payload: Any) -> dict:
        with self._lock:
            if op in ("export", "start"):
                backend = "py" if self._is_py_task(payload.get("task")) else "js"
                result = self._worker_for(backend).request(op, payload)
                if op == "start" and isinstance(result, dict) and isinstance(result.get("sessionId"), str):
                    self._session_backends[result["sessionId"]] = backend
                return result
            if op in ("step", "grade", "close"):
                session_id = payload.get("sessionId")
                backend = self._session_backends.get(session_id, "js")
                try:
                    return self._worker_for(backend).request(op, payload)
                finally:
                    if op == "close" and session_id is not None:
                        self._session_backends.pop(session_id, None)
            if op == "audit":
                tasks = payload.get("tasks")
                if isinstance(tasks, list) and tasks:
                    py_tasks = [t for t in tasks if self._is_py_task(t)]
                    js_tasks = [t for t in tasks if not self._is_py_task(t)]
                    if py_tasks and not js_tasks:
                        return self._worker_for("py").request(op, payload)
                    if js_tasks and not py_tasks:
                        return self._worker_for("js").request(op, payload)
                    js_res = self._worker_for("js").request(op, {**payload, "tasks": js_tasks})
                    py_res = self._worker_for("py").request(op, {**payload, "tasks": py_tasks})
                    return {
                        **js_res,
                        "valid": bool(js_res.get("valid") and py_res.get("valid")),
                        "success": bool(js_res.get("success") and py_res.get("success")),
                        "allReplayed": bool(js_res.get("allReplayed") and py_res.get("allReplayed")),
                        "inputTasks": len(tasks),
                        "sampleTasks": js_res.get("sampleTasks", 0) + py_res.get("sampleTasks", 0),
                        "rows": [*js_res.get("rows", []), *py_res.get("rows", [])],
                        "causalPairs": [*js_res.get("causalPairs", []), *py_res.get("causalPairs", [])],
                    }
                return self._worker_for("js").request(op, payload)
            if op == "health" and payload.get("language") in self._py_languages():
                return self._worker_for("py").request(op, payload)
            return self._worker_for("js").request(op, payload)

    def close(self) -> None:
        with self._lock:
            try:
                self._js_worker.close()
            finally:
                if self._py_worker is not None:
                    self._py_worker.close()
                    self._py_worker = None
                self._session_backends.clear()

    def __enter__(self) -> Bridge:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


def split_examples(rows: list[dict], seed: int, holdout_fraction: float,
                   validation_fraction: float, *, evaluation_only: bool = False) -> tuple[list[dict], dict]:
    """Split connected components of family, lineage and source identity.

    Ancestors share the family namespace, so descendants also connect to rows
    whose family names an ancestor. Source copies and lineage chains merge
    transitively rather than being assigned independent held-out splits.
    """
    if not rows:
        raise ValueError("cannot split an empty dataset")
    parents = list(range(len(rows)))

    def find(i: int) -> int:
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    seen: dict[tuple[str, str], int] = {}
    ids: set[str] = set()
    lineage: dict[int, set[str]] = {}
    for index, row in enumerate(rows):
        if not isinstance(row.get("id"), str) or not row["id"] or row["id"] in ids:
            raise ValueError("each exported task requires a unique nonempty string id")
        ids.add(row["id"])
        for field in ("family", "sourceHash"):
            if not isinstance(row.get(field), str) or not row[field]:
                raise ValueError(f"task {row['id']} requires {field}")
        additional_sources = row.get("sourceHashes", [])
        if (not isinstance(additional_sources, list)
                or any(not isinstance(source, str) or not source for source in additional_sources)):
            raise ValueError(f"task {row['id']} sourceHashes must be a list of nonempty strings")
        task = row.get("task", {})
        if not isinstance(task, dict):
            raise ValueError(f"task {row['id']} task must be an object")
        metadata = task_metadata(row)
        ancestors = set()
        for declared in (row.get("ancestors", []), task.get("ancestors", []), metadata.get("lineage", [])):
            if (not isinstance(declared, list) or len(declared) > 256
                    or any(not isinstance(name, str) or not name.strip() or len(name) > 1024
                           for name in declared)):
                raise ValueError(f"task {row['id']} ancestors must contain at most 256 nonempty strings of at most 1024 characters")
            ancestors.update(declared)
        if len(ancestors) > 256:
            raise ValueError(f"task {row['id']} has more than 256 combined ancestors")
        lineage[index] = ancestors
        identities = [("family", name) for name in {row["family"], *ancestors}] + [("sourceHash", source)
                       for source in {row["sourceHash"], *additional_sources}]
        template = metadata.get("template")
        if template is not None:
            if not isinstance(template, str) or not template.strip() or len(template) > 1024:
                raise ValueError("metadata.template must be a nonempty string of at most 1024 characters")
            identities.append(("template", template))
        for key in identities:
            if key in seen:
                parents[find(index)] = find(seen[key])
            else:
                seen[key] = index
    groups: dict[int, list[int]] = {}
    for index in range(len(rows)):
        groups.setdefault(find(index), []).append(index)
    components = sorted(groups.values(), key=lambda indexes: min(rows[i]["id"] for i in indexes))
    random.Random(seed).shuffle(components)
    explicit: dict[int, str] = {}
    for component_index, indexes in enumerate(components):
        choices = {rows[i].get("split", rows[i].get("task", {}).get("split")) for i in indexes}
        choices.discard(None)
        if choices - {"train", "validation", "test"}:
            raise ValueError("explicit split must be train, validation, or test")
        if len(choices) > 1:
            raise ValueError("contradictory explicit splits in the same family/source component")
        if choices:
            explicit[component_index] = choices.pop()
    count = len(components)
    targets = {
        "test": max(1, round(count * holdout_fraction)) if holdout_fraction else 0,
        "validation": max(1, round(count * validation_fraction)) if validation_fraction else 0,
    }
    if sum(targets.values()) >= count:
        raise ValueError("not enough independent source families for nonempty train/held-out splits")
    assignments = dict(explicit)
    unassigned = [i for i in range(count) if i not in assignments]
    for split in ("test", "validation"):
        missing = max(0, targets[split] - sum(value == split for value in assignments.values()))
        for _ in range(missing):
            if not unassigned:
                raise ValueError("explicit splits leave no families for required held-out split")
            assignments[unassigned.pop(0)] = split
    assignments.update({i: "train" for i in unassigned})
    if not evaluation_only and "train" not in assignments.values():
        raise ValueError("explicit splits leave no training families")
    output = [copy.deepcopy(row) for row in rows]
    manifest_groups = []
    for component_index, indexes in enumerate(components):
        split = assignments[component_index]
        members = sorted(rows[i]["id"] for i in indexes)
        component = digest(members)
        for index in indexes:
            output[index]["split"] = split
            output[index]["split_component"] = component
        manifest_groups.append({"split": split, "ids": members, "component": component,
                                "families": sorted({rows[i]["family"] for i in indexes}),
                                "templates": sorted({task_metadata(rows[i])["template"] for i in indexes
                                                     if task_metadata(rows[i]).get("template")}),
                                "ancestor_families": sorted({name for i in indexes for name in lineage[i]}),
                                "source_hashes": sorted({source for i in indexes
                                    for source in [rows[i]["sourceHash"], *rows[i].get("sourceHashes", [])]})})
    manifest = {"seed": seed, "holdout_fraction": holdout_fraction, "evaluation_only": evaluation_only,
                "validation_fraction": validation_fraction,
                "components": sorted(manifest_groups, key=lambda group: group["ids"])}
    manifest["hash"] = digest(manifest)
    return output, manifest


def export_dataset(repo: Path, config: dict, output_dir: Path, bridge: Any,
                   *, refresh: bool = False) -> tuple[list[dict], dict]:
    source = Path(config["dataset"])
    if not source.is_absolute():
        source = repo / source
    input_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    implementation = implementation_identity(repo)
    export_settings = {key: config[key] for key in ("trace_format", "prompt_style", "evaluation_only", "diagnostic_only")}
    export_settings["reasoning_channel"] = resolve_reasoning_channel(config)
    state_path = output_dir / "state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else None
    if state and state.get("config_hash") != config_fingerprint(config):
        raise ValueError("config differs from the checkpoint; use a new output directory")
    if state and state.get("implementation_hash") != implementation["hash"]:
        raise ValueError("implementation changed since the checkpoint; use a new output directory")
    if refresh and state:
        raise ValueError("cannot refresh a dataset attached to checkpoint state; use a new output directory")
    manifest_path = output_dir / "dataset-manifest.json"
    dataset_path = output_dir / "dataset.jsonl"
    if not refresh and manifest_path.exists() and dataset_path.exists():
        frozen = json.loads(manifest_path.read_text())
        if frozen.get("implementation_hash") != implementation["hash"]:
            raise ValueError("implementation changed since frozen export; use --refresh-export before training or a new directory")
        split = frozen.get("split_manifest", {})
        matches = (frozen.get("input_sha256") == input_hash and frozen.get("export_settings") == export_settings
            and split.get("seed") == config["split_seed"] and all(
            split.get(key) == config[key] for key in ("holdout_fraction", "validation_fraction"))
        )
        if matches:
            rows = read_jsonl(dataset_path)
            if digest(rows) != frozen["dataset_hash"]:
                raise ValueError("frozen dataset checksum failed; do not train on modified artifacts")
            if digest({key: value for key, value in split.items() if key != "hash"}) != split.get("hash"):
                raise ValueError("split manifest checksum failed")
            if state and state.get("dataset_hash") != frozen["dataset_hash"]:
                raise ValueError("frozen dataset differs from checkpoint state")
            return rows, frozen
        if state:
            raise ValueError("dataset input or split settings changed since checkpoint; use a new output directory")
    tasks = read_jsonl(source)
    diagnostic_flags = [bool(task.get("diagnosticOnly") or task.get("metadata", {}).get("diagnosticOnly")) for task in tasks]
    if config["diagnostic_only"]:
        if not all(diagnostic_flags) or any(task.get("split") != "test" for task in tasks):
            raise ValueError("diagnostic_only requires every input task marked diagnosticOnly with explicit test split")
    elif any(diagnostic_flags):
        raise ValueError("diagnosticOnly tasks require a separate diagnostic_only evaluation dataset")
    exported: list[dict] = []
    channel = resolve_reasoning_channel(config)
    skip_failed = bool(config.get("skip_failed_exports", True))
    export_errors: list[dict] = []

    def _is_preexported_row(item: dict) -> bool:
        return (
            isinstance(item.get("messages"), list)
            and bool(item["messages"])
            and isinstance(item.get("sourceHash"), str)
            and isinstance(item.get("task"), dict)
        )

    def _export_one(active_bridge: Any, task: dict) -> dict | None:
        if _is_preexported_row(task):
            row = copy.deepcopy(task)
            row["metadata"] = task_metadata(row)
            return row
        try:
            row = active_bridge.request("export", task=task, traceFormat=config["trace_format"], reasoningChannel=channel)
            row["metadata"] = {**task.get("metadata", {}), **row.get("metadata", {})}
            if task.get("diagnosticOnly"):
                row["metadata"]["diagnosticOnly"] = True
            row["metadata"] = task_metadata(row)
            row["messages"] = prompt_messages(row["messages"], config)
            return row
        except BridgeError as error:
            if skip_failed:
                err_rec = {"task_id": task.get("id", "(missing id)"), "error": str(error)}
                export_errors.append(err_rec)
                append_jsonl(output_dir / "export-errors.jsonl", err_rec)
                print(f"warning: skipping failed export {err_rec['task_id']}: {error}", file=sys.stderr, flush=True)
                return None
            raise BridgeError(f"task {task.get('id', '(missing id)')}: {error}") from error

    raw_count = sum(1 for task in tasks if not _is_preexported_row(task))
    if raw_count == 0:
        exported = [row for row in (_export_one(bridge, task) for task in tasks) if row is not None]
        if len(tasks) > 100:
            print(f"export: loaded {len(exported)} pre-exported rows without re-execution", file=sys.stderr, flush=True)
    else:
        export_workers = min(6, max(1, os.cpu_count() or 1)) if isinstance(bridge, Bridge) and raw_count > 32 else 1
        if export_workers == 1:
            for idx, task in enumerate(tasks, 1):
                row = _export_one(bridge, task)
                if row is not None:
                    exported.append(row)
                if len(tasks) > 100 and idx % 100 == 0:
                    print(f"export: {idx}/{len(tasks)}", file=sys.stderr, flush=True)
        else:
            ordered_exported: list[dict | None] = [None] * len(tasks)
            extra_bridges = [Bridge(repo, config["bridge_timeout_seconds"]) for _ in range(export_workers - 1)]
            bridges = [bridge, *extra_bridges]
            progress_lock = threading.Lock()
            done_export = 0
            next_index = 0

            def _worker(worker_bridge: Bridge) -> None:
                nonlocal next_index, done_export
                while True:
                    with progress_lock:
                        if next_index >= len(tasks):
                            return
                        idx = next_index
                        next_index += 1
                    result = _export_one(worker_bridge, tasks[idx])
                    ordered_exported[idx] = result
                    with progress_lock:
                        done_export += 1
                        if done_export % 100 == 0 or done_export == len(tasks):
                            print(f"export: {done_export}/{len(tasks)}", file=sys.stderr, flush=True)

            try:
                with concurrent.futures.ThreadPoolExecutor(max_workers=export_workers) as pool:
                    futs = [pool.submit(_worker, b) for b in bridges]
                    for fut in concurrent.futures.as_completed(futs):
                        fut.result()
            finally:
                for extra in extra_bridges:
                    try:
                        extra.close()
                    except Exception:
                        pass
            exported = [row for row in ordered_exported if row is not None]
    if not exported:
        raise BridgeError("all dataset tasks failed during export")
    rows, split_manifest = split_examples(exported, config["split_seed"], config["holdout_fraction"],
                                          config["validation_fraction"], evaluation_only=config["evaluation_only"])
    if implementation_identity(repo)["hash"] != implementation["hash"]:
        raise ValueError("implementation changed during dataset export; retry after edits finish")
    manifest = {"schema": "tinker-js-dataset-v1", "input_sha256": input_hash, "export_settings": export_settings,
                "implementation_hash": implementation["hash"], "implementation_files": implementation["files"],
                "git_revision": implementation["git_revision"],
                "dataset_hash": digest(rows), "split_manifest": split_manifest,
                "counts": {split: sum(row["split"] == split for row in rows)
                           for split in ("train", "validation", "test")}}
    if state:
        if state.get("dataset_hash") != manifest["dataset_hash"]:
            raise ValueError("dataset changed since the saved checkpoint; use a new output directory")
    write_jsonl(output_dir / "dataset.jsonl", rows)
    for split in ("train", "validation", "test"):
        write_jsonl(output_dir / f"{split}.jsonl", [row for row in rows if row["split"] == split])
    atomic_json(output_dir / "dataset-manifest.json", manifest)
    return rows, manifest


def visible_text(message: dict) -> str:
    content = message.get("content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(part.get("text", "") for part in content
                         if isinstance(part, dict) and part.get("type") in ("text", "output_text"))
    raise ValueError("sampled assistant message content must be text or structured parts")


CONCISE_INSTRUCTION = ("Execute the supplied program accurately. Keep any explanation concise; "
                       "include every required external action and the complete observable outcome.")


def prompt_messages(messages: list[dict], config: dict) -> list[dict]:
    result = copy.deepcopy(messages)
    if config.get("prompt_style", "standard") == "concise":
        result.insert(0, {"role": "system", "content": CONCISE_INSTRUCTION})
    return result


def compression_reward(
    success: bool,
    generated_tokens: int,
    config: dict,
    *,
    trace_length_units: float | None = None,
) -> float:
    if not success:
        return 0.0
    coefficient = config["length_penalty"] if config.get("rl_objective", "likelihood") in ("compression", "likelihood") else 0.0
    scaling = trace_length_scaling_params(config, float(coefficient), 0.0 if trace_length_units is None else float(trace_length_units))
    excess = max(0.0, float(generated_tokens) - scaling["free_budget"])
    return 1.0 - scaling["effective_coefficient"] * min(excess / scaling["effective_scale"], 1.0)


def _has_thinking_without_text(message: dict, text: str) -> bool:
    if text.strip() or message.get("tool_calls"):
        return False
    content = message.get("content")
    return isinstance(content, list) and any(
        isinstance(part, dict) and part.get("type") == "thinking" and str(part.get("thinking", "")).strip()
        for part in content
    )


def _step_action(message: dict, text: str | None = None) -> Any:
    if message.get("tool_calls"):
        return message
    return visible_text(message) if text is None else text


_HANDOVER_SUPPORTED_LANGUAGES = frozenset({None, "", "js", "javascript", "ts", "typescript", "py", "python"})
_HANDOVER_LONG_TASK_MIN_FILES = 6
_HANDOVER_SYSTEM_HINT = (
    '- Context compaction: you may invoke context.handover with '
    '{"state":"...","load":[...],"drop_previous_code":true} to compact conversation '
    'history into a fresh lean window while preserving all completed external effects '
    'and mutable virtual world state.'
)
_CONTEXT_HANDOVER_TOOL_SPEC: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "context.handover",
        "description": (
            "Compact conversation history mid-episode into a fresh lean window while preserving all live runtime/world state and completed external effects. "
            'Pass {"state":"...","load":[...],"drop_previous_code":true} (or {"arguments":[{"state":"...","load":[...],"drop_previous_code":true}]}). '
            "state must describe active call stack, line/phase, live mutated variables & aliases, completed external effects, and exact next step; "
            'load is an optional array of code.load directives ({path, mode: "file"|"range"|"outline"|"imports", startLine?, endLine?, symbol?}) to preload into the fresh window.'
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "state": {
                    "type": "string",
                    "description": "Structured prose describing active call stack, line/phase, live mutated variables & aliases, completed external effects, and exact next step.",
                },
                "load": {
                    "type": "array",
                    "description": "Optional list of code.load directives ({path, mode?, startLine?, endLine?, symbol?}) to preload into the compacted window.",
                },
                "drop_previous_code": {
                    "type": "boolean",
                    "description": "Whether to drop previously loaded code from the compacted window (default true).",
                },
            },
            "required": ["state"],
        },
    },
}


def _task_handover_enabled(task: dict) -> bool:
    if not isinstance(task, dict):
        return False
    inner = task.get("task") if isinstance(task.get("task"), dict) else task
    pressure = task.get("handoverPressureTokens")
    if pressure is None:
        pressure = inner.get("handoverPressureTokens")
    declared = task.get("declaredTools") or inner.get("declaredTools") or []
    return bool(
        task.get("enableHandover")
        or inner.get("enableHandover")
        or (isinstance(pressure, int) and not isinstance(pressure, bool) and pressure > 0)
        or (isinstance(declared, list) and "context.handover" in declared)
    )


def _estimate_task_prompt_tokens(task: dict) -> int:
    if not isinstance(task, dict):
        return 0
    inner = task.get("task") if isinstance(task.get("task"), dict) else task
    chars = 0
    files = inner.get("files")
    if isinstance(files, dict) and files:
        for path, content in files.items():
            chars += len(str(path)) + 48 + len(str(content or ""))
    else:
        source = inner.get("source")
        if isinstance(source, str):
            chars += len(source)
    for field in ("initialHtml", "initialUrl", "stdin"):
        val = inner.get(field)
        if isinstance(val, str):
            chars += len(val)
    for field in ("args", "argv", "initialWorld"):
        val = inner.get(field)
        if val is not None:
            chars += len(json_text(val))
    return (chars + 3) // 4


def _should_auto_enable_handover(task: dict, config: dict) -> bool:
    """Return True if a non-dedicated long/multi-file task qualifies for handover self-rescue."""
    if not isinstance(config, dict) or not config.get("enable_handover_on_long_tasks", False):
        return False
    if not isinstance(task, dict):
        return False
    inner = task.get("task") if isinstance(task.get("task"), dict) else task
    lang = inner.get("language")
    if isinstance(lang, str):
        lang = lang.strip().lower()
    if lang not in _HANDOVER_SUPPORTED_LANGUAGES:
        return False
    files = inner.get("files")
    if isinstance(files, dict) and len(files) >= _HANDOVER_LONG_TASK_MIN_FILES:
        return True
    min_tokens = int(config.get("handover_long_task_min_prompt_tokens") or 8192)
    return _estimate_task_prompt_tokens(inner) >= min_tokens


def _ensure_handover_prompt_injection(messages: list[dict]) -> list[dict]:
    """Ensure `context.handover` is declared once in `tool_declare` and noted concisely in `system`."""
    out = [copy.deepcopy(m) for m in messages]
    # 1. Inject concise system prompt mention if not already present.
    for msg in out:
        if msg.get("role") == "system" and isinstance(msg.get("content"), str):
            if "context.handover" not in msg["content"]:
                msg["content"] = msg["content"].rstrip() + "\n" + _HANDOVER_SYSTEM_HINT
            break
    # 2. Inject tool declaration without duplicating if already present.
    tool_msg_idx = next((i for i, m in enumerate(out) if m.get("role") == "tool_declare"), None)
    if tool_msg_idx is not None:
        raw_content = out[tool_msg_idx].get("content")
        parsed_tools: list[Any] | None = None
        if isinstance(raw_content, str):
            try:
                loaded = json.loads(raw_content)
                if isinstance(loaded, list):
                    parsed_tools = loaded
            except ValueError:
                parsed_tools = None
        elif isinstance(raw_content, list):
            parsed_tools = list(raw_content)
        if parsed_tools is not None:
            existing_names = {
                t.get("function", {}).get("name")
                for t in parsed_tools
                if isinstance(t, dict) and isinstance(t.get("function"), dict)
            }
            if "context.handover" not in existing_names:
                parsed_tools.append(copy.deepcopy(_CONTEXT_HANDOVER_TOOL_SPEC))
                out[tool_msg_idx]["content"] = (
                    json.dumps(parsed_tools, separators=(",", ":"))
                    if isinstance(raw_content, str)
                    else parsed_tools
                )
    else:
        insert_idx = 1 if (out and out[0].get("role") == "system") else 0
        out.insert(insert_idx, {
            "role": "tool_declare",
            "content": json.dumps([copy.deepcopy(_CONTEXT_HANDOVER_TOOL_SPEC)], separators=(",", ":")),
        })
    return out


def _messages_declare_tool(messages: list[dict], tool_name: str) -> bool:
    """Return True iff `tool_name` is explicitly declared in a `tool_declare` message."""
    for m in messages:
        if not isinstance(m, dict) or m.get("role") != "tool_declare":
            continue
        raw = m.get("content")
        parsed: list[Any] | None = None
        if isinstance(raw, str):
            try:
                loaded = json.loads(raw)
                if isinstance(loaded, list):
                    parsed = loaded
            except ValueError:
                parsed = None
        elif isinstance(raw, list):
            parsed = raw
        if parsed:
            for item in parsed:
                if not isinstance(item, dict):
                    continue
                fn = item.get("function") if isinstance(item.get("function"), dict) else {}
                if fn.get("name") == tool_name or item.get("name") == tool_name:
                    return True
    return False


def _extract_message_thinking_tail(message: Any, max_chars: int = 900) -> str:
    """Extract the tail of an assistant message's own thinking block (for truncation recovery)."""
    if not isinstance(message, dict):
        return ""
    parts: list[str] = []
    if isinstance(message.get("thinking"), str) and message["thinking"].strip():
        parts.append(message["thinking"].strip())
    content = message.get("content")
    if isinstance(content, list):
        for blk in content:
            if isinstance(blk, dict) and blk.get("type") == "thinking":
                t = str(blk.get("thinking") or blk.get("text") or "").strip()
                if t:
                    parts.append(t)
    elif isinstance(content, str) and "<|content_thinking|>" in content:
        after = content.split("<|content_thinking|>", 1)[1]
        for marker in ("<|content_text|>", "<|content_invoke_tool_json|>", "<|end_message|>"):
            if marker in after:
                after = after.split(marker, 1)[0]
        if after.strip():
            parts.append(after.strip())
    joined = "\n".join(parts).strip()
    if not joined:
        return ""
    return joined[-max_chars:] if len(joined) > max_chars else joined


def _ensure_scratch_mem_prompt_injection(messages: list[dict]) -> list[dict]:
    """Ensure `scratch.mem` is declared once in `tool_declare` and offload guidance is noted in `system`."""
    from tinker_js.prompt_standards import enhance_messages_prompts
    from tinker_js.scratch_memory import SCRATCH_MEM_TOOL_DECLARATION, SCRATCH_MEM_TOOL_NAME

    out = enhance_messages_prompts(messages, allow_scratch_memory=True, auto_strategy=False)
    tool_msg_idx = next((i for i, m in enumerate(out) if m.get("role") == "tool_declare"), None)
    if tool_msg_idx is not None:
        raw_content = out[tool_msg_idx].get("content")
        parsed_tools: list[Any] | None = None
        if isinstance(raw_content, str):
            try:
                loaded = json.loads(raw_content)
                if isinstance(loaded, list):
                    parsed_tools = loaded
            except ValueError:
                parsed_tools = None
        elif isinstance(raw_content, list):
            parsed_tools = list(raw_content)
        if parsed_tools is not None:
            existing_names = {
                t.get("function", {}).get("name")
                for t in parsed_tools
                if isinstance(t, dict) and isinstance(t.get("function"), dict)
            }
            if SCRATCH_MEM_TOOL_NAME not in existing_names:
                parsed_tools.append(copy.deepcopy(SCRATCH_MEM_TOOL_DECLARATION))
                out[tool_msg_idx]["content"] = (
                    json.dumps(parsed_tools, separators=(",", ":"))
                    if isinstance(raw_content, str)
                    else parsed_tools
                )
    else:
        insert_idx = 1 if (out and out[0].get("role") == "system") else 0
        out.insert(insert_idx, {
            "role": "tool_declare",
            "content": json.dumps([copy.deepcopy(SCRATCH_MEM_TOOL_DECLARATION)], separators=(",", ":")),
        })
    return out


def _partition_scratch_tool_calls(message: dict) -> tuple[list[dict], list[dict]]:
    """Split assistant `tool_calls` into `(scratch_mem_calls, other_calls)`."""
    from tinker_js.scratch_memory import SCRATCH_MEM_TOOL_NAME

    tcs = message.get("tool_calls")
    if not isinstance(tcs, list) or not tcs:
        return [], []
    scratch_tcs: list[dict] = []
    other_tcs: list[dict] = []
    for tc in tcs:
        if not isinstance(tc, dict):
            other_tcs.append(tc)
            continue
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
        name = fn.get("name") or tc.get("name")
        if name == SCRATCH_MEM_TOOL_NAME:
            scratch_tcs.append(tc)
        else:
            other_tcs.append(tc)
    return scratch_tcs, other_tcs


def _execute_scratch_tool_calls(scratch_store: Any, scratch_tcs: list[dict]) -> list[dict]:
    """Execute intercepted `scratch.mem` calls purely locally (untracked by Bridge)."""
    from tinker_js.scratch_memory import SCRATCH_MEM_TOOL_NAME

    obs: list[dict] = []
    for idx, tc in enumerate(scratch_tcs):
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
        raw_args = fn.get("arguments")
        if raw_args is None:
            raw_args = tc.get("arguments")
        if isinstance(raw_args, str):
            try:
                parsed_args = json.loads(raw_args)
            except ValueError as exc:
                parsed_args = None
                res = {"ok": False, "error": f"invalid_json_arguments:{exc}"}
        elif isinstance(raw_args, dict):
            parsed_args = raw_args
        else:
            parsed_args = None
            res = {"ok": False, "error": "arguments must be a JSON object"}
        if parsed_args is not None:
            res = scratch_store.execute(parsed_args)
        tool_obs: dict[str, Any] = {
            "role": "tool",
            "name": SCRATCH_MEM_TOOL_NAME,
            "content": json.dumps(res, ensure_ascii=False),
        }
        if tc.get("id") is not None:
            tool_obs["tool_call_id"] = tc["id"]
        else:
            tool_obs["tool_call_id"] = f"scratch_{scratch_store.calls}_{idx}"
        obs.append(tool_obs)
    return obs


def _estimate_active_prompt_tokens(messages: list[dict], samples: list[dict], last_segment_start_sample: int) -> int:
    if samples and len(samples) > last_segment_start_sample:
        last_sample = samples[-1]
        base_prompt = len(last_sample.get("prompt_tokens") or [])
        base_gen = len(last_sample.get("token_ids") or [])
        # Estimate tokens added by trailing tool/user observations since the last assistant sample.
        tail_chars = 0
        for msg in reversed(messages):
            if msg.get("role") == "assistant":
                break
            tail_chars += len(json_text(msg))
        return base_prompt + base_gen + (tail_chars + 3) // 4
    return (len(json_text(messages)) + 3) // 4


def rollout(
    bridge: Any,
    adapter: Any,
    task: dict,
    config: dict,
    seed: int,
    *,
    temperature: float | None = None,
    prompt_override: list[dict] | None = None,
) -> dict:
    """Sample a complete execution, never showing private task fields to the model.

    Supports multi-segment chained `context.handover` compaction: when a step returns
    `compacted: True` with `compactedMessages`, the active conversation resets to the
    compacted window while ALL samples across both pre-handover and post-handover
    segments remain in `samples` for end-to-end RL credit assignment.

    For `spec_to_exec` tasks (`taskMode == "spec_to_exec"`), replaces the bridge's
    initial source-code prompt messages with the verified NL-spec prompt prefix
    `[system, (tool_declare,) user]` (ZERO source code!) while keeping the bridge's
    live tool and flat semantic outcome verifier 100% active.
    """
    is_spec_mode = is_spec_to_exec_row(task)
    spec_prefix: list[dict] | None = None
    if prompt_override:
        spec_prefix = copy.deepcopy(prompt_override)
    elif is_spec_mode:
        spec_prefix = extract_spec_to_exec_prompt_prefix(task)
    if is_spec_mode and not spec_prefix:
        raise ValueError(
            "spec_to_exec rollout requires a verified NL-spec prompt prefix "
            "(refusing to fall back to bridge source-code prompt)"
        )

    already_handover = _task_handover_enabled(task)
    auto_handover = (not already_handover) and (not is_spec_mode) and _should_auto_enable_handover(task, config)
    effective_task = task
    if auto_handover or "specPromptMessages" in effective_task:
        effective_task = {k: v for k, v in task.items() if k != "specPromptMessages"}
        if auto_handover:
            effective_task["enableHandover"] = True
            if isinstance(effective_task.get("task"), dict):
                inner_copy = dict(effective_task["task"])
                inner_copy["enableHandover"] = True
                effective_task["task"] = inner_copy
    started = bridge.request("start", task=effective_task)
    session_id = started["sessionId"]
    started_messages = spec_prefix if spec_prefix is not None else started["messages"]
    if (already_handover or auto_handover) and not _messages_declare_tool(started_messages, "context.handover"):
        started_messages = _ensure_handover_prompt_injection(started_messages)
    scratch_enabled = bool(config.get("enable_scratch_mem"))
    scratch_store: Any | None = None
    if scratch_enabled:
        from tinker_js.scratch_memory import ScratchMemoryStore

        scratch_store = ScratchMemoryStore()
        started_messages = _ensure_scratch_mem_prompt_injection(started_messages)
    messages = prompt_messages(started_messages, config)
    samples: list[dict] = []
    handover_events: list[dict] = []
    segment_index = 0
    segment_start_sample = 0
    initial_prompt_tokens = _estimate_active_prompt_tokens(messages, [], 0)
    segment_start_tokens = initial_prompt_tokens
    pressure_notified_segment = -1
    pressure_notified_count = 0
    handover_enabled = (already_handover or auto_handover) and _messages_declare_tool(messages, "context.handover")
    task_pressure = effective_task.get("handoverPressureTokens")
    pressure_threshold = (
        task_pressure
        if isinstance(task_pressure, int) and not isinstance(task_pressure, bool) and task_pressure > 0
        else config.get("handover_pressure_tokens")
    )
    if auto_handover and pressure_threshold is None:
        pressure_threshold = max(16384, int(config.get("handover_long_task_min_prompt_tokens") or 8192))
    total = 0
    done = False
    forced_failure = None
    thinking_only_turn = False
    max_trunc_recoveries = max(0, int(config.get("recoverable_truncation_turns") or 0))
    trunc_recoveries = 0
    loop_guard_enabled = bool(config.get("mid_rollout_loop_guard", False))
    loop_guard = None
    loop_abort_reason: str | None = None
    _detect_turn_loop_fn = None
    if loop_guard_enabled:
        from tinker_js.likelihood_opsd_rl import MidRolloutLoopGuard, detect_turn_repetition_loop

        loop_guard = MidRolloutLoopGuard()
        _detect_turn_loop_fn = detect_turn_repetition_loop

    def _extract_msg_parts_for_loop(msg: Any, fallback_text: str = "") -> tuple[str, str]:
        if not isinstance(msg, dict):
            return "", str(fallback_text or "")
        content = msg.get("content")
        th_parts: list[str] = []
        tx_parts: list[str] = []
        if isinstance(content, list):
            for part in content:
                if not isinstance(part, dict):
                    continue
                if part.get("type") == "thinking":
                    th_parts.append(str(part.get("thinking") or part.get("text") or ""))
                elif part.get("type") == "text":
                    tx_parts.append(str(part.get("text") or ""))
        elif isinstance(content, str):
            tx_parts.append(content)
        vis_s = "".join(tx_parts) or str(fallback_text or "")
        if not vis_s and msg.get("tool_calls"):
            vis_s = "<tool_call>{}</tool_call>"
        return "".join(th_parts), vis_s

    def _canonical_tool_calls_sig(tcs: Any) -> str:
        if not isinstance(tcs, list):
            return str(tcs or "")
        cleaned = []
        for tc in tcs:
            if isinstance(tc, dict):
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                cleaned.append({
                    "name": tc.get("name") or fn.get("name") or "",
                    "arguments": tc.get("arguments") if "arguments" in tc else fn.get("arguments"),
                })
            else:
                cleaned.append(tc)
        return json.dumps(cleaned, sort_keys=True, ensure_ascii=False)

    grade: dict = {}
    try:
        turn_budget = config["max_turns"]
        inner_task = effective_task.get("task", effective_task)
        if isinstance(inner_task, dict) and inner_task.get("worldMode") == "reactive":
            turn_budget = config.get("reactive_max_turns") or turn_budget
        for turn in range(turn_budget):
            remaining = config["max_generated_tokens"] - total
            if remaining <= 0:
                forced_failure = "generated_token_budget_exhausted"
                break
            if (
                handover_enabled
                and pressure_threshold is not None
                and pressure_notified_segment < segment_index
                and pressure_notified_count < 3
                and len(samples) > segment_start_sample
            ):
                active_tokens = _estimate_active_prompt_tokens(messages, samples, segment_start_sample)
                base_seg0_tokens = (
                    len(samples[0]["prompt_tokens"])
                    if samples and isinstance(samples[0].get("prompt_tokens"), list)
                    else initial_prompt_tokens
                )
                seg0_margin = min(1536, max(1, pressure_threshold // 3))
                seg_next_margin = max(1024, min(2048, pressure_threshold // 2))
                effective_threshold = (
                    max(pressure_threshold, base_seg0_tokens + seg0_margin)
                    if segment_index == 0
                    else max(pressure_threshold, segment_start_tokens + seg_next_margin)
                )
                if active_tokens >= effective_threshold:
                    messages.append({
                        "role": "user",
                        "content": (
                            f"[Context Budget Notice] Active context (~{active_tokens} tokens) has reached "
                            f"the compaction threshold ({effective_threshold} tokens). Call context.handover "
                            "with a complete structured semantic state summary (active call stack, live mutated variables, "
                            "completed external effects, exact next step), "
                            "and only the code slices needed for the next phase before continuing."
                        ),
                    })
                    pressure_notified_segment = segment_index
                    pressure_notified_count += 1
            sample_kwargs: dict[str, Any] = {
                "max_tokens": min(config["max_tokens"], remaining),
                "seed": (seed + turn) % 2147483647,
            }
            if temperature is not None and _accepts_kwarg(adapter.sample, "temperature"):
                sample_kwargs["temperature"] = temperature
            if turn > 0 and _accepts_kwarg(adapter.sample, "clamp_to_context"):
                sample_kwargs["clamp_to_context"] = True
            try:
                sample = adapter.sample(copy.deepcopy(messages), **sample_kwargs)
            except ContextOverflow:
                if turn > 0:
                    forced_failure = "context_budget_exhausted"
                    break
                raise
            token_ids = sample.get("token_ids")
            if not isinstance(token_ids, list) or any(isinstance(token, bool) or not isinstance(token, int)
                                                      for token in token_ids):
                raise ValueError("sampling adapter must preserve all generated token IDs")
            sample_copy = copy.deepcopy(sample)
            sample_copy["segment_index"] = segment_index
            sample_copy["prefix_messages"] = copy.deepcopy(messages)
            samples.append(sample_copy)
            total += len(token_ids)
            if total > config["max_generated_tokens"]:
                forced_failure = "generated_token_budget_exceeded"
                break
            message = sample.get("message")
            if isinstance(message, dict) and message.get("role") == "assistant":
                messages.append(copy.deepcopy(message))
            if not sample.get("complete", True) or sample.get("stop_reason") in ("length", "max_tokens", "max_length"):
                is_truncated = sample.get("stop_reason") in ("length", "max_tokens", "max_length")
                if loop_guard is not None and _detect_turn_loop_fn is not None:
                    th_m, vis_m = _extract_msg_parts_for_loop(message, str(sample.get("text") or ""))
                    if _detect_turn_loop_fn(token_ids, th_m, vis_m, truncated=is_truncated):
                        loop_abort_reason = "truncated_turn_repetition_loop"
                        forced_failure = "repetition_loop_abort"
                        break
                can_recover = (
                    is_truncated
                    and not sample.get("failure_reason")
                    and not sample.get("provenance_error")
                    and not sample.get("parse_error")
                    and trunc_recoveries < max_trunc_recoveries
                    and turn < turn_budget - 1
                    and total < config["max_generated_tokens"]
                )
                if can_recover:
                    trunc_recoveries += 1
                    samples[-1]["truncated_recovered"] = True
                    scratch_hint = (
                        " Offload large tables/state to `scratch.mem` if needed."
                        if scratch_store is not None
                        else ""
                    )
                    # Inkling strips prior assistant thinking blocks on subsequent turns, so
                    # surface the tail of the model's own partial derivation to avoid re-tracing from byte 0.
                    th_tail = _extract_message_thinking_tail(message, max_chars=900)
                    tail_block = (
                        f"\nTail of your own partial derivation before cap:\n```\n{th_tail}\n```\n"
                        if th_tail
                        else " "
                    )
                    messages.append({
                        "role": "user",
                        "content": (
                            "[Turn Output Cap Reached] Your previous turn hit the per-turn token cap before "
                            f"emitting a tool call or final JSON answer.{tail_block}"
                            "Do NOT restart or re-trace from scratch—resume directly from your computed values above, "
                            f"keep your next thought concise (<300 tokens),{scratch_hint} and immediately emit your next "
                            "tool call(s) or final JSON result."
                        ),
                    })
                    continue
                forced_failure = (sample.get("failure_reason")
                    or ("sampling_provenance_error" if sample.get("provenance_error") else None)
                    or ("truncated_sample" if is_truncated else None)
                    or ("sample_parse_error" if (sample.get("parse_error") or not sample.get("complete", True)) else None)
                    or "truncated_sample")
                break
            if not isinstance(message, dict) or message.get("role") != "assistant":
                raise ValueError("sampling adapter must return an assistant message")
            text = sample.get("text")
            if text is None:
                text = visible_text(message)
            if _has_thinking_without_text(message, text):
                thinking_only_turn = True
            scratch_obs: list[dict] = []
            bridge_message = message
            if scratch_store is not None:
                scratch_tcs, other_tcs = _partition_scratch_tool_calls(message)
                if scratch_tcs:
                    scratch_obs = _execute_scratch_tool_calls(scratch_store, scratch_tcs)
                    if not other_tcs:
                        # Pure scratch turn: never forward to Bridge (100% untracked/uncounted!)
                        messages.extend(scratch_obs)
                        if loop_guard is not None and _detect_turn_loop_fn is not None:
                            th_m, vis_m = _extract_msg_parts_for_loop(message, text)
                            turn_lp = _detect_turn_loop_fn(token_ids, th_m, vis_m, truncated=False)
                            act_sig = _canonical_tool_calls_sig(scratch_tcs)
                            obs_sig = json.dumps(scratch_obs, sort_keys=True, ensure_ascii=False)
                            aborted, reason = loop_guard.record_turn(
                                action_sig=act_sig,
                                obs_sig=obs_sig,
                                turn_loop=turn_lp,
                            )
                            if aborted:
                                loop_abort_reason = reason
                                forced_failure = "repetition_loop_abort"
                                break
                        continue
                    bridge_message = dict(message)
                    bridge_message["tool_calls"] = other_tcs
            response = bridge.request("step", sessionId=session_id, action=_step_action(bridge_message, text), generatedTokens=total)
            observations = response.get("messages", [])
            if any(not isinstance(observation, dict) or observation.get("role") not in ("user", "tool")
                   for observation in observations):
                raise BridgeError("environment attempted to insert a teacher assistant correction or non-observation role")
            if response.get("compacted"):
                compacted_msgs = response.get("compactedMessages")
                if (
                    not isinstance(compacted_msgs, list)
                    or not compacted_msgs
                    or any(
                        not isinstance(m, dict) or m.get("role") not in ("system", "tool_declare", "user")
                        for m in compacted_msgs
                    )
                ):
                    raise BridgeError("environment returned invalid or non-public compactedMessages during context.handover")
                handover_events.append({
                    "segment_index": segment_index,
                    "sample_index": len(samples) - 1,
                    "handover_count": int(response.get("handoverCount") or (len(handover_events) + 1)),
                    "pre_handover_messages": copy.deepcopy(messages),
                    "compacted_messages": copy.deepcopy(compacted_msgs),
                })
                samples[-1]["is_handover_turn"] = True
                if scratch_store is not None:
                    compacted_msgs = _ensure_scratch_mem_prompt_injection(compacted_msgs)
                    manifest = scratch_store.compact_manifest()
                    if manifest:
                        compacted_msgs = list(compacted_msgs) + [{
                            "role": "user",
                            "content": "[Scratch Memory Manifest] Persisted keys across handover: " + json.dumps(manifest, ensure_ascii=False),
                        }]
                messages = prompt_messages(compacted_msgs, config)
                segment_index += 1
                segment_start_sample = len(samples)
                segment_start_tokens = _estimate_active_prompt_tokens(messages, samples, segment_start_sample)
            else:
                if scratch_obs:
                    messages.extend(scratch_obs)
                messages.extend(copy.deepcopy(observations))
            done = bool(response.get("done"))
            if done:
                grade = response.get("grade") or bridge.request("grade", sessionId=session_id,
                                                                totalGeneratedTokens=total)
                break
            if loop_guard is not None and _detect_turn_loop_fn is not None and not response.get("compacted"):
                th_m, vis_m = _extract_msg_parts_for_loop(message, text)
                turn_lp = _detect_turn_loop_fn(token_ids, th_m, vis_m, truncated=False)
                act_sig = (
                    _canonical_tool_calls_sig(bridge_message.get("tool_calls"))
                    if isinstance(bridge_message, dict) and bridge_message.get("tool_calls")
                    else str(text or "")
                )
                obs_sig = json.dumps(observations, sort_keys=True, ensure_ascii=False)
                aborted, reason = loop_guard.record_turn(
                    action_sig=act_sig,
                    obs_sig=obs_sig,
                    turn_loop=turn_lp,
                )
                if aborted:
                    loop_abort_reason = reason
                    forced_failure = "repetition_loop_abort"
                    break
        if not done and forced_failure is None:
            forced_failure = "turn_budget_exhausted"
        if not grade:
            grade = bridge.request("grade", sessionId=session_id, totalGeneratedTokens=total)
        grade = copy.deepcopy(grade)
        grade["environmentReward"] = grade.get("reward")
        if forced_failure:
            # The CPU session is merely unfinished; the sampler/budget failure
            # is the more specific cause and must not inherit that category.
            grade.pop("failureCategory", None)
            grade.update(success=False, reason=forced_failure)
        grade["success"] = bool(done and grade.get("success") and not forced_failure)
        if not grade["success"] and not forced_failure and thinking_only_turn:
            grade["failureCategory"] = "thinking_without_text"
        if handover_enabled or handover_events:
            grade["handoverCount"] = max(int(grade.get("handoverCount") or 0), len(handover_events))
        if scratch_store is not None:
            grade["scratchStats"] = scratch_store.stats()
            grade["scratchCalls"] = int(scratch_store.calls)
        if trunc_recoveries > 0:
            grade["truncationRecoveries"] = trunc_recoveries
        if loop_abort_reason:
            grade["loopAborted"] = True
            grade["loopAbortReason"] = loop_abort_reason
        expected_ext = grade.get("expectedExternalCalls")
        if expected_ext is None:
            expected_ext = grade.get("expected_external_calls")
        if expected_ext is None:
            fixture_calls = (task.get("fixture") or {}).get("calls")
            expected_ext = len(fixture_calls) if isinstance(fixture_calls, list) else 0
        matched_ext = grade.get("matchedExternalCalls")
        if matched_ext is None:
            matched_ext = grade.get("matched_external_calls")
        if matched_ext is None:
            matched_ext = int(grade.get("externalCalls") or 0)
        grade["matchedExternalCalls"] = int(matched_ext)
        grade["expectedExternalCalls"] = int(expected_ext)
        grade["matched_external_calls"] = int(matched_ext)
        grade["expected_external_calls"] = int(expected_ext)
        if grade["success"]:
            grade["reward"] = compression_reward(
                True, total, config, trace_length_units=estimate_trace_length_units(task)
            )
        else:
            grade["reward"] = external_prefix_shaping_reward(grade, config)
        grade["generatedTokens"] = total
        failing_sample_index = (len(samples) - 1) if (not grade["success"] and samples) else None
        result_record = {"task_id": task.get("id"), "family": task.get("family"), "seed": seed,
                         "backend": getattr(adapter, "backend_name", "test-double"), "samples": samples, "messages": messages,
                         "generated_tokens": total, "complete": bool(done and not forced_failure and grade.get("complete", True)),
                         "failing_sample_index": failing_sample_index,
                         "grade": grade}
        if handover_events:
            result_record["handover_count"] = len(handover_events)
            result_record["handover_events"] = handover_events
        return result_record
    except Exception as error:
        partial_record = {"task_id": task.get("id"), "family": task.get("family"), "seed": seed,
                          "backend": getattr(adapter, "backend_name", "test-double"),
                          "samples": samples, "messages": messages, "generated_tokens": total,
                          "complete": False, "grade": None,
                          "infrastructure_error": {"type": type(error).__name__, "message": str(error)}}
        raise RolloutError(f"rollout infrastructure failure: {error}", partial_record) from error
    finally:
        primary_error = sys.exc_info()[0] is not None
        try:
            bridge.request("close", sessionId=session_id)
        except Exception as error:
            if not primary_error:
                print(f"warning: completed environment session cleanup failed: {error}", file=sys.stderr)


def group_advantages(rewards: list[float]) -> list[float]:
    """Generic standardization retained for diagnostics, never the RL objective."""
    if not rewards or any(not math.isfinite(reward) for reward in rewards):
        raise ValueError("group rewards must be finite and nonempty")
    mean = statistics.fmean(rewards)
    deviation = math.sqrt(statistics.fmean((reward - mean) ** 2 for reward in rewards))
    if deviation < 1e-12:
        return [0.0] * len(rewards)
    return [(reward - mean) / deviation for reward in rewards]


def evaluation_selection(rows: list[dict], config: dict, output_dir: Path, split: str) -> tuple[list[dict], dict]:
    population = sorted((row for row in rows if row["split"] == split), key=lambda row: row["id"])
    if not population:
        raise ValueError(f"no {split} tasks are available for evaluation")
    declared = config.get("evaluation_manifest")
    if isinstance(declared, str):
        declared = json.loads(Path(declared).read_text())
    if declared is not None:
        if not isinstance(declared, dict):
            raise ValueError("evaluation manifest must map split names to task IDs")
        declared = declared.get("splits", declared)
        if not isinstance(declared, dict) or split not in declared:
            raise ValueError(f"evaluation manifest has no {split} selection")
        ids = declared[split]
        if not isinstance(ids, list) or not ids or any(not isinstance(item, str) for item in ids) or len(set(ids)) != len(ids):
            raise ValueError("evaluation manifest IDs must be a nonempty list of unique strings")
        indexed = {row["id"]: row for row in population}
        if set(ids) - set(indexed):
            raise ValueError("evaluation manifest selects missing tasks or tasks from another split")
        selected = [indexed[identifier] for identifier in ids]
        if config["max_eval_tasks"] is not None and len(selected) > config["max_eval_tasks"]:
            raise ValueError("explicit evaluation manifest exceeds max_eval_tasks; do not silently truncate it")
        method = "explicit_manifest"
    elif config["max_eval_tasks"] is not None and len(population) > config["max_eval_tasks"]:
        # Round-robin families within tier strata. Ordering is seeded, then
        # frozen, so an ID prefix cannot accidentally define the benchmark.
        strata: dict[int, dict[str, list[dict]]] = {}
        for row in population:
            tier = task_metadata(row)["tier"]
            family = row.get("split_component") or row["family"]
            strata.setdefault(tier, {}).setdefault(family, []).append(row)
        queues = []
        for tier, families in sorted(strata.items()):
            rng = random.Random(config["evaluation_seed"] + tier)
            names = sorted(families)
            rng.shuffle(names)
            for family in names:
                rng.shuffle(families[family])
            queue = []
            while any(families.values()):
                for family in names:
                    if families[family]:
                        queue.append(families[family].pop())
            queues.append(queue)
        selected = []
        while len(selected) < config["max_eval_tasks"]:
            for queue in queues:
                if queue and len(selected) < config["max_eval_tasks"]:
                    selected.append(queue.pop(0))
        method = "seeded_tier_and_family_round_robin"
    else:
        selected, method = population, "full_split"
    identity = lambda row: {"id": row["id"], "task_hash": digest(row["task"]), "source_hash": row["sourceHash"],
                            "family": row["family"], "component": row.get("split_component"),
                            "metadata": task_metadata(row)}
    selection = {"split": split, "method": method, "evaluation_seed": config["evaluation_seed"],
                 "evaluation_samples": config["evaluation_samples"], "population_size": len(population),
                 "population_hash": digest([identity(row) for row in population]),
                 "selected": [identity(row) for row in selected]}
    selection["hash"] = digest(selection)
    path = output_dir / "evaluations" / f"selection-{split}.json"
    if path.exists() and json.loads(path.read_text()) != selection:
        raise ValueError("frozen evaluation selection changed; use a new run directory")
    atomic_json(path, selection)
    return selected, selection


def evaluate(bridge: Any, adapter: Any, rows: list[dict], config: dict, output_dir: Path,
             stage: str, split: str = "test", *, resume: bool = False,
             checkpoint: str | None = None) -> dict:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", stage):
        raise ValueError("stage must be a short filename-safe name")
    manifest_path = output_dir / "dataset-manifest.json"
    implementation_hash = json.loads(manifest_path.read_text()).get("implementation_hash") if manifest_path.exists() else None
    selected, selection = evaluation_selection(rows, config, output_dir, split)
    destination = output_dir / "evaluations" / f"{stage}-{split}.jsonl"
    partial = destination.with_suffix(".partial.jsonl")
    records = read_jsonl(destination if destination.exists() else partial) if resume and (destination.exists() or partial.exists()) else []
    expected = {(row["id"], repeat): row for row in selected for repeat in range(config["evaluation_samples"])}
    completed = set()
    for record in records:
        key = (record["task_id"], record["repeat"])
        if key not in expected or key in completed:
            raise ValueError("saved evaluation has unexpected or duplicated tasks")
        if (record.get("configuration_hash") != config_fingerprint(config)
                or record.get("task_hash") != digest(expected[key]["task"])
                or record.get("sampling_checkpoint") != checkpoint
                or record.get("implementation_hash") != implementation_hash
                or record.get("selection_hash") != selection["hash"]
                or record.get("source_hash") != expected[key]["sourceHash"]
                or record.get("family") != expected[key]["family"]
                or record.get("seed") != int(digest([config["evaluation_seed"], key[0], key[1]])[:8], 16) % 2147483647):
            raise ValueError("saved evaluation differs in config, task, or checkpoint")
        completed.add(key)
    write_jsonl(partial, records)
    selected_order = {row["id"]: index for index, row in enumerate(selected)}
    pending_jobs = [
        (row, repeat, int(digest([config["evaluation_seed"], row["id"], repeat])[:8], 16) % 2147483647)
        for row in selected for repeat in range(config["evaluation_samples"])
        if (row["id"], repeat) not in completed
    ]
    total_jobs = len(expected)
    done_count = len(records)
    ok_count = sum(1 for r in records if r["grade"]["success"])
    tok_sum = sum(r["generated_tokens"] for r in records)
    started_at = time.monotonic()

    def _run_eval_job(row: dict, repeat: int, seed: int) -> dict:
        eval_kwargs: dict[str, Any] = {}
        if is_spec_to_exec_row(row):
            eval_kwargs["prompt_override"] = extract_spec_to_exec_prompt_prefix(row)
        record = rollout(bridge, adapter, row["task"], config, seed, **eval_kwargs)
        lang = row.get("language") or (row.get("task") or {}).get("language")
        extra_lang = {"language": lang} if lang else {}
        record.update(task_id=row["id"], family=row["family"], source_hash=row["sourceHash"],
                      stage=stage, split=split, repeat=repeat,
                      configuration_hash=config_fingerprint(config), model=config["model"],
                      task_hash=digest(row["task"]), sampling_checkpoint=checkpoint,
                      implementation_hash=implementation_hash, selection_hash=selection["hash"],
                      split_component=row.get("split_component"),
                      features=task_metadata(row)["features"], tier=task_metadata(row)["tier"],
                      **extra_lang)
        return record

    def _record_eval_result(record: dict) -> None:
        nonlocal done_count, ok_count, tok_sum
        records.append(record)
        append_jsonl(partial, record)
        done_count += 1
        ok_count += int(bool(record["grade"]["success"]))
        tok_sum += record["generated_tokens"]
        print(f"[{done_count}/{total_jobs}] {stage}/{split}: {record['task_id']} sample {record['repeat'] + 1}: "
              f"success={record['grade']['success']} tokens={record['generated_tokens']} "
              f"(acc={ok_count / done_count:.1%}, mean_tok={tok_sum / done_count:.0f})",
              file=sys.stderr, flush=True)

    tolerate_errors = bool(config.get("tolerate_rollout_errors", False))
    infra_error_count = 0
    max_tolerated_errors = max(5, int(0.10 * total_jobs))

    def _infra_failure_eval_record(row: dict, repeat: int, error: Exception) -> dict:
        lang = row.get("language") or (row.get("task") or {}).get("language")
        extra_lang = {"language": lang} if lang else {}
        base_rec = getattr(error, "record", None)
        rec = copy.deepcopy(base_rec) if isinstance(base_rec, dict) else {
            "task_id": row["id"],
            "infrastructure_error": {"type": type(error).__name__, "message": str(error)},
            "samples": [], "messages": [], "generated_tokens": 0,
        }
        gen_toks = int(rec.get("generated_tokens") or 0)
        rec.update(
            task_id=row["id"], family=row["family"], source_hash=row["sourceHash"],
            stage=stage, split=split, repeat=repeat,
            configuration_hash=config_fingerprint(config), model=config["model"],
            task_hash=digest(row["task"]), sampling_checkpoint=checkpoint,
            implementation_hash=implementation_hash, selection_hash=selection["hash"],
            split_component=row.get("split_component"),
            features=task_metadata(row)["features"], tier=task_metadata(row)["tier"],
            complete=False,
            grade={"success": False, "reward": 0.0, "reason": "infrastructure_error",
                   "failureCategory": "infrastructure_error", "generatedTokens": gen_toks,
                   "externalCalls": 0, "complete": False, "environmentReward": 0.0},
            **extra_lang,
        )
        return rec

    concurrency = max(1, int(config.get("rollout_concurrency", 1)))
    if concurrency == 1 or len(pending_jobs) <= 1:
        for row, repeat, seed in pending_jobs:
            try:
                _record_eval_result(_run_eval_job(row, repeat, seed))
            except (RolloutError, AdapterError, BridgeError) as error:
                err_rec = getattr(error, "record", None)
                err_payload = err_rec if isinstance(err_rec, dict) else {
                    "task_id": row["id"], "error": {"type": type(error).__name__, "message": str(error)}}
                append_jsonl(output_dir / "infrastructure-errors.jsonl", {
                    **err_payload, "phase": "evaluation", "stage": stage, "split": split,
                    "repeat": repeat, "configuration_hash": config_fingerprint(config),
                    "sampling_checkpoint": checkpoint})
                infra_error_count += 1
                if not tolerate_errors or infra_error_count > max_tolerated_errors:
                    raise
                print(f"warning: tolerating eval rollout error on {row['id']}: {error}", file=sys.stderr, flush=True)
                _record_eval_result(_infra_failure_eval_record(row, repeat, error))
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(concurrency, len(pending_jobs))) as pool:
            futures = {pool.submit(_run_eval_job, row, repeat, seed): (row, repeat)
                       for row, repeat, seed in pending_jobs}
            try:
                for future in concurrent.futures.as_completed(futures):
                    row, repeat = futures[future]
                    try:
                        record = future.result()
                    except (RolloutError, AdapterError, BridgeError) as error:
                        err_rec = getattr(error, "record", None)
                        err_payload = err_rec if isinstance(err_rec, dict) else {
                            "task_id": row["id"], "error": {"type": type(error).__name__, "message": str(error)}}
                        append_jsonl(output_dir / "infrastructure-errors.jsonl", {
                            **err_payload, "phase": "evaluation", "stage": stage, "split": split,
                            "repeat": repeat, "configuration_hash": config_fingerprint(config),
                            "sampling_checkpoint": checkpoint})
                        infra_error_count += 1
                        if not tolerate_errors or infra_error_count > max_tolerated_errors:
                            raise
                        print(f"warning: tolerating eval rollout error on {row['id']}: {error}", file=sys.stderr, flush=True)
                        record = _infra_failure_eval_record(row, repeat, error)
                    _record_eval_result(record)
            except Exception:
                for future in futures:
                    future.cancel()
                raise
        records.sort(key=lambda r: (selected_order[r["task_id"]], r["repeat"]))
        write_jsonl(partial, records)
    partial.replace(destination)
    summary = summarize_records(records)
    elapsed = time.monotonic() - started_at
    acc = summary["complete_execution_accuracy"] or 0.0
    mean_tok = summary["mean_generated_tokens"] or 0.0
    med_tok = summary["median_generated_tokens"] or 0.0
    print(f"{stage}/{split} done ({elapsed:.1f}s): acc={acc:.1%} ({summary['successes']}/{summary['executions']}) "
          f"mean_tok={mean_tok:.0f} median_tok={med_tok:.0f} failures={summary['failure_categories']}",
          file=sys.stderr, flush=True)
    atomic_json(output_dir / "evaluations" / f"{stage}-{split}.summary.json", summary)
    return summary


def _restore_tuples(value: Any) -> Any:
    return tuple(_restore_tuples(item) for item in value) if isinstance(value, list) else value


def config_fingerprint(config: dict) -> str:
    return digest({key: value for key, value in config.items() if key != "output_dir"})


class UpdateRecoveryError(RuntimeError):
    """An optimizer attempt cannot safely be repeated or silently abandoned."""


def _optimizer_lineage(state: dict) -> dict:
    return copy.deepcopy(state.get("optimizer_lineage") or {
        "origin_training_path": state.get("training_path"),
        "sft_updates": 0, "rl_updates": 0, "last_update_id": None,
    })


def _update_attempts(output_dir: Path) -> dict[str, dict]:
    path = output_dir / "update-ledger.jsonl"
    attempts: dict[str, dict] = {}
    allowed = {"submitted", "optimizer_confirmed", "outcome_unknown", "recovery_error",
               "checkpoint_persisted", "state_committed", "resume_recovered"}
    for row in read_jsonl(path) if path.exists() else []:
        attempt_id, event = row.get("attempt_id"), row.get("event")
        if not isinstance(attempt_id, str) or event not in allowed:
            raise UpdateRecoveryError("invalid optimizer update ledger; refusing to infer or repeat updates")
        if event == "submitted":
            if attempt_id in attempts or digest(row.get("identity")) != row.get("identity_hash"):
                raise UpdateRecoveryError("duplicate or changed optimizer submission identity")
            attempts[attempt_id] = {"submission": row, "events": {}}
        attempt = attempts.get(attempt_id)
        if attempt is None or row.get("identity_hash") != attempt["submission"]["identity_hash"]:
            raise UpdateRecoveryError("optimizer outcome has no matching submission identity")
        if event in attempt["events"] and event != "recovery_error":
            raise UpdateRecoveryError("duplicate optimizer update outcome")
        if event in {"checkpoint_persisted", "state_committed", "resume_recovered"} and (
                "optimizer_confirmed" not in attempt["events"]):
            raise UpdateRecoveryError("optimizer recovery was recorded without a confirmed update")
        if event == "state_committed" and "checkpoint_persisted" not in attempt["events"] and not row.get("checkpoint_skipped"):
            raise UpdateRecoveryError("optimizer progress was recorded before a recovery checkpoint")
        attempt["events"][event] = row
    return attempts


def _update_event(output_dir: Path, pending: dict, event: str, **values: Any) -> None:
    append_jsonl(output_dir / "update-ledger.jsonl", {
        "event": event, "attempt_id": pending["attempt_id"],
        "identity_hash": pending["identity_hash"], "recorded_at": time.time(), **values,
    }, durable=True)


def optimizer_update_accounting(output_dir: Path) -> dict:
    """Count durable attempts, not the progress of a selected/rolled-back model.

    A pre-dispatch record cannot establish server acceptance. Unknown attempts
    may have committed, including when the process died before an acknowledgement.
    """
    attempts = _update_attempts(output_dir)
    def counts(items: list[dict]) -> dict:
        confirmed = sum("optimizer_confirmed" in item["events"] for item in items)
        recovered = sum("checkpoint_persisted" in item["events"] for item in items)
        return {"submission_attempts": len(items), "confirmed_optimizer_updates": confirmed,
                "unknown_outcome_attempts": len(items) - confirmed,
                "recovery_checkpointed_updates": recovered,
                "confirmed_without_recovery_checkpoint": confirmed - recovered,
                "state_committed_updates": sum("state_committed" in item["events"] for item in items),
                "repaired_on_resume": sum("resume_recovered" in item["events"] for item in items)}
    pending_path = output_dir / "pending-update.json"
    pending = json.loads(pending_path.read_text()) if pending_path.exists() else None
    values = list(attempts.values())
    by_stage = {stage: counts([item for item in values if item["submission"]["identity"]["stage"] == stage])
                for stage in sorted({item["submission"]["identity"]["stage"] for item in values})}
    backends = sorted({item["submission"]["identity"]["backend"] for item in values})
    return {**counts(values), "by_stage": by_stage, "backends": backends,
            "pending_attempt": pending["attempt_id"] if pending else None,
            "prepared_without_submission_record": int(bool(pending and pending["attempt_id"] not in attempts)),
            "ledger": "update-ledger.jsonl",
            "scope": "Durable adapter dispatch attempts, including work later rolled back. A dispatch record does not prove server acceptance; confirmed updates are a lower bound when any outcome is unknown. These are not billing totals or the number of updates retained by the selected model."}


def _unresolved_update(output_dir: Path, pending: dict, attempts: dict) -> UpdateRecoveryError:
    attempt = attempts.get(pending["attempt_id"])
    confirmed = bool(attempt and "optimizer_confirmed" in attempt["events"])
    status = "confirmed but missing a durable recovery checkpoint" if confirmed else "of unknown optimizer outcome"
    safe = pending["identity"]["policy"]["training_path"]
    return UpdateRecoveryError(
        f"Optimizer attempt {pending['attempt_id']} is {status}; automatic resume is refused. "
        f"Last safe optimizer checkpoint: {safe!r}. Preserve state.json, pending-update.json, updates/, "
        "update-ledger.jsonl and rollouts/. Resolve the original service operation/checkpoint, or explicitly "
        "start a separate recovery lineage from this saved state and checkpoint, without copying later rollouts. "
        "Deleting the marker or repeating this update would discard evidence and may repeat committed work.")


def _finish_update_recovery(output_dir: Path, pending: dict, *, resumed: bool = False) -> dict:
    """Install an acknowledged recovery receipt without issuing any model call."""
    attempts = _update_attempts(output_dir)
    attempt = attempts.get(pending["attempt_id"])
    receipt_path = output_dir / "updates" / f"{pending['attempt_id']}.recovery.json"
    if not receipt_path.exists():
        if attempt and "optimizer_confirmed" not in attempt["events"] and "outcome_unknown" not in attempt["events"]:
            _update_event(output_dir, pending, "outcome_unknown", error_type="InterruptedBeforeAcknowledgement")
        raise _unresolved_update(output_dir, pending, attempts)
    receipt = json.loads(receipt_path.read_text())
    checksum = receipt.pop("hash", None)
    state = receipt.get("state", {})
    if (attempt is None or "optimizer_confirmed" not in attempt["events"]
            or attempt["submission"]["identity_hash"] != pending["identity_hash"]
            or digest(receipt) != checksum or receipt.get("attempt_id") != pending["attempt_id"]
            or receipt.get("identity_hash") != pending["identity_hash"]
            or digest(pending["identity"]) != pending["identity_hash"]
            or digest(state) != receipt.get("state_hash")
            or state.get("last_recovered_update") != pending["attempt_id"]
            or any(not receipt.get("checkpoint", {}).get(key)
                   or state.get(key) != receipt["checkpoint"][key] for key in ("training_path", "sampler_path"))):
        raise UpdateRecoveryError("optimizer recovery receipt identity/checksum is invalid")
    persisted = attempt["events"].get("checkpoint_persisted")
    if persisted and (persisted.get("receipt_hash") != checksum
                      or persisted.get("checkpoint") != receipt["checkpoint"]):
        raise UpdateRecoveryError("optimizer checkpoint ledger differs from its recovery receipt")
    input_path = output_dir / "updates" / f"{pending['attempt_id']}.input.json"
    inputs = json.loads(input_path.read_text())
    if (digest(inputs) != pending["identity"]["input_hash"]
            or digest(inputs["before_state"]) != pending["identity"]["before_state_hash"]
            or any(state.get(key) != inputs["before_state"].get(key)
                   for key in ("config_hash", "dataset_hash", "implementation_hash"))):
        raise UpdateRecoveryError("optimizer recovery inputs or run identity changed")
    current = json.loads((output_dir / "state.json").read_text())
    if digest(current) not in {pending["identity"]["before_state_hash"], receipt["state_hash"]}:
        raise UpdateRecoveryError("local state is neither the before-update state nor its recovery receipt")
    if "checkpoint_persisted" not in attempt["events"]:
        _update_event(output_dir, pending, "checkpoint_persisted", checkpoint=receipt["checkpoint"],
                      receipt_hash=checksum)
    if digest(current) != receipt["state_hash"]:
        atomic_json(output_dir / "state.json", state)
    if "state_committed" not in attempt["events"]:
        _update_event(output_dir, pending, "state_committed", state_hash=receipt["state_hash"])
    if resumed and "resume_recovered" not in attempt["events"]:
        _update_event(output_dir, pending, "resume_recovered", state_hash=receipt["state_hash"])
    if receipt.get("published_name"):
        path = output_dir / "checkpoints.jsonl"
        published = read_jsonl(path) if path.exists() else []
        if not any(item.get("recovery_attempt") == pending["attempt_id"] for item in published):
            append_jsonl(path, {"name": receipt["published_name"], "recovery_attempt": pending["attempt_id"],
                               **copy.deepcopy(state)}, durable=True)
    (output_dir / "pending-update.json").unlink()
    _sync_directory(output_dir)
    return state


def _recover_updates(output_dir: Path, state: dict) -> dict:
    pending_path = output_dir / "pending-update.json"
    if pending_path.exists():
        state = _finish_update_recovery(output_dir, json.loads(pending_path.read_text()), resumed=True)
    if any("state_committed" not in item["events"] for item in _update_attempts(output_dir).values()):
        raise UpdateRecoveryError("unfinished optimizer ledger entry has no pending marker; automatic resume is refused")
    return state


def _require_clean_updates(output_dir: Path, state: dict, rng: random.Random) -> None:
    if (output_dir / "pending-update.json").exists() or any(
            "state_committed" not in item["events"] for item in _update_attempts(output_dir).values()):
        raise UpdateRecoveryError("unfinished optimizer attempt; use --resume to check its durable recovery receipt")
    if not (output_dir / "state.json").exists():
        save_state(output_dir, state, rng)


def _submit_update(adapter: Any, output_dir: Path, state: dict, config: dict, *, stage: str,
                   step: int, payload: dict, context: dict, call: Any) -> tuple[dict, dict]:
    """Write intent before dispatch; an exception never licenses another update."""
    attempt_id = f"{stage}-{step:06d}"
    input_path = output_dir / "updates" / f"{attempt_id}.input.json"
    if input_path.exists() or (output_dir / "pending-update.json").exists():
        raise UpdateRecoveryError("optimizer attempt already has durable evidence; refusing to repeat it")
    before_state = json.loads((output_dir / "state.json").read_text())
    policy = {"training_path": state.get("training_path"), "sampler_path": state.get("sampler_path"),
              "lineage": _optimizer_lineage(state), "model": config["model"],
              "training_identity": copy.deepcopy(getattr(adapter, "training_identity", None))}
    inputs = {"call": payload, "context": context, "policy": policy, "before_state": before_state}
    identity = {"stage": stage, "step": step, "backend": getattr(adapter, "backend_name", "unknown"),
                "input_hash": digest(inputs), "before_state_hash": digest(before_state), "policy": policy,
                "config_hash": config_fingerprint(config), "dataset_hash": state.get("dataset_hash"),
                "implementation_hash": state.get("implementation_hash")}
    pending = {"attempt_id": attempt_id, "identity": identity, "identity_hash": digest(identity)}
    atomic_json(input_path, inputs)
    atomic_json(output_dir / "pending-update.json", pending)
    _update_event(output_dir, pending, "submitted", identity=identity)
    try:
        metrics = call()
    except BaseException as error:
        _update_event(output_dir, pending, "outcome_unknown", error_type=type(error).__name__)
        raise
    _update_event(output_dir, pending, "optimizer_confirmed", metrics_hash=digest(metrics))
    return metrics, pending


def _commit_update(adapter: Any, output_dir: Path, state: dict, rng: random.Random,
                   pending: dict, *, published: bool, validation_pending: bool = False,
                   config: dict | None = None) -> None:
    attempt_id = pending["attempt_id"]
    checkpoint_every_update = True if config is None else config.get("checkpoint_every_update", True)
    if not published and not checkpoint_every_update:
        lineage = _optimizer_lineage(state)
        lineage[pending["identity"]["stage"] + "_updates"] += 1
        lineage["last_update_id"] = attempt_id
        state.update(optimizer_lineage=lineage, last_recovered_update=attempt_id)
        save_state(output_dir, state, rng)
        _update_event(output_dir, pending, "state_committed", state_hash=digest(state), checkpoint_skipped=True)
        (output_dir / "pending-update.json").unlink()
        _sync_directory(output_dir)
        return
    name = attempt_id if published else f"recovery-{attempt_id}"
    ttl = None if published or config is None else config.get("recovery_checkpoint_ttl_seconds")
    saved = None
    try:
        saved = adapter.checkpoint(name, ttl_seconds=ttl) if ttl is not None and _accepts_kwarg(adapter.checkpoint, "ttl_seconds") else adapter.checkpoint(name)
        if not saved.get("training_path") or not saved.get("sampler_path"):
            raise RuntimeError("recovery checkpoint must include optimizer state and sampler weights")
        recovered = copy.deepcopy(state)
        recovered.update(saved)
        lineage = _optimizer_lineage(state)
        lineage[pending["identity"]["stage"] + "_updates"] += 1
        lineage["last_update_id"] = attempt_id
        recovered.update(optimizer_lineage=lineage, last_recovered_update=attempt_id, rng_state=rng.getstate())
        if validation_pending:
            recovered["pending_validation"] = {"stage": attempt_id, "training_path": saved["training_path"],
                                                "sampler_path": saved["sampler_path"]}
        receipt = {"attempt_id": attempt_id, "identity_hash": pending["identity_hash"],
                   "checkpoint": saved, "state": recovered, "state_hash": digest(recovered),
                   "published_name": attempt_id if published else None}
        atomic_json(output_dir / "updates" / f"{attempt_id}.recovery.json", {**receipt, "hash": digest(receipt)})
    except BaseException as error:
        _update_event(output_dir, pending, "recovery_error", error_type=type(error).__name__,
                      acknowledged_checkpoint=saved)
        raise
    recovered = _finish_update_recovery(output_dir, pending)
    state.clear()
    state.update(recovered)
    if not published and isinstance(saved, dict):
        append_jsonl(output_dir / "recovery-checkpoints.jsonl", {
            "name": name, "recovery_attempt": attempt_id,
            "training_path": saved.get("training_path"), "sampler_path": saved.get("sampler_path"),
        }, durable=True)
    prune_remote_checkpoints(adapter, state, output_dir)


def _accepts_kwarg(func: Any, name: str) -> bool:
    import inspect
    try:
        params = inspect.signature(func).parameters
        return name in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    except (TypeError, ValueError):
        return False


def load_state(output_dir: Path, config: dict, manifest: dict, resume: bool) -> tuple[dict, random.Random]:
    path = output_dir / "state.json"
    rng = random.Random(config["seed"])
    if path.exists():
        if not resume:
            raise ValueError("output directory already has experiment state; use --resume or a new directory")
        state = json.loads(path.read_text())
        if state.get("config_hash") != config_fingerprint(config):
            raise ValueError("config differs from the checkpoint; resume requires the recorded configuration")
        if state.get("dataset_hash") != manifest["dataset_hash"]:
            raise ValueError("dataset differs from the checkpoint")
        if state.get("implementation_hash") != manifest.get("implementation_hash"):
            raise ValueError("implementation differs from the checkpoint")
        state = _recover_updates(output_dir, state)
        if state.get("rng_state"):
            rng.setstate(_restore_tuples(state["rng_state"]))
        return state, rng
    if (output_dir / "pending-update.json").exists() or (output_dir / "update-ledger.jsonl").exists():
        raise UpdateRecoveryError("optimizer evidence exists without state.json; refusing to start a fresh learner")
    state = {"schema": "tinker-js-run-v1", "config_hash": config_fingerprint(config),
             "dataset_hash": manifest["dataset_hash"], "split_hash": manifest["split_manifest"]["hash"],
             "implementation_hash": manifest.get("implementation_hash"), "git_revision": manifest.get("git_revision"),
             "sft_batches_completed": 0, "rl_steps_completed": 0, "phase": "created",
             "rl_optimizer_updates": 0,
             "training_path": None, "sampler_path": None, "evaluations": [], "backend": "tinker"}
    if config.get("initial_sft_checkpoint"):
        initial = config["initial_sft_checkpoint"]
        initial_phase = "created" if config.get("sft_epochs", 0) > 0 else "sft_done"
        state.update(training_path=initial["training_path"], sampler_path=initial["sampler_path"],
                     sft_training_path=initial["training_path"], sft_sampler_path=initial["sampler_path"],
                     phase=initial_phase, initial_sft_checkpoint=copy.deepcopy(initial))
    state["optimizer_lineage"] = _optimizer_lineage(state)
    save_state(output_dir, state, rng)
    return state, rng


def save_state(output_dir: Path, state: dict, rng: random.Random) -> None:
    state["rng_state"] = rng.getstate()
    atomic_json(output_dir / "state.json", state)


def prune_remote_checkpoints(adapter: Any, state: dict, output_dir: Path) -> None:
    """Delete superseded remote Tinker checkpoints (keeping active, selected, pending, and SFT anchor)."""
    deleter = getattr(adapter, "delete_checkpoint", None)
    if not callable(deleter):
        return
    keep: set[str] = set()
    for key in ("training_path", "sampler_path", "sft_training_path", "sft_sampler_path"):
        val = state.get(key)
        if isinstance(val, str) and val.startswith("tinker://"):
            keep.add(val)
    for container_key in ("selected_checkpoint", "pending_validation"):
        container = state.get(container_key)
        if isinstance(container, dict):
            for key in ("training_path", "sampler_path"):
                val = container.get(key)
                if isinstance(val, str) and val.startswith("tinker://"):
                    keep.add(val)
    val_candidates = [
        c for c in (state.get("validation_candidates") or [])
        if isinstance(c, dict) and c.get("split") == "validation"
        and c.get("summary", {}).get("complete_execution_accuracy") is not None
    ]
    if val_candidates:
        best_acc_candidate = max(
            val_candidates,
            key=lambda c: (
                c["summary"]["complete_execution_accuracy"],
                -(c["summary"].get("tokens_per_verified_success") or float("inf")),
            ),
        )
        for key in ("training_path", "sampler_path"):
            val = best_acc_candidate.get(key)
            if isinstance(val, str) and val.startswith("tinker://"):
                keep.add(val)
    pruned = set(state.get("pruned_checkpoints", []))
    entries = []
    for fname in ("checkpoints.jsonl", "recovery-checkpoints.jsonl"):
        p = output_dir / fname
        if p.exists():
            entries.extend(read_jsonl(p))
    if not entries:
        return
    for entry in entries:
        for key in ("training_path", "sampler_path"):
            path = entry.get(key)
            if isinstance(path, str) and path.startswith("tinker://") and path not in keep and path not in pruned:
                if deleter(path):
                    pruned.add(path)
    if pruned != set(state.get("pruned_checkpoints", [])):
        state["pruned_checkpoints"] = sorted(pruned)
        if (output_dir / "state.json").exists():
            atomic_json(output_dir / "state.json", state)


def save_checkpoint(adapter: Any, output_dir: Path, state: dict, rng: random.Random, name: str,
                    *, validation_pending: bool = False) -> None:
    saved = adapter.checkpoint(name)
    if not saved.get("training_path") or not saved.get("sampler_path"):
        raise RuntimeError("checkpoint must contain optimizer-resumable state and separate sampler weights")
    state.update(saved)
    if state["phase"] == "sft_done":
        state.update(sft_training_path=saved["training_path"], sft_sampler_path=saved["sampler_path"])
    if validation_pending:
        state["pending_validation"] = {"stage": name, "training_path": saved["training_path"],
                                       "sampler_path": saved["sampler_path"]}
    save_state(output_dir, state, rng)
    append_jsonl(output_dir / "checkpoints.jsonl", {"name": name, **copy.deepcopy(state)})
    prune_remote_checkpoints(adapter, state, output_dir)


def _ensure_initial_checkpoint(adapter: Any, output_dir: Path, state: dict,
                               rng: random.Random, stage: str) -> None:
    # Bind even a newly initialized learner to retrievable, exact weights before
    # the first rollout/update. A seed or process-local training-step label is
    # not a durable sampling-policy identity.
    state.setdefault("optimizer_lineage", _optimizer_lineage(state))
    if not state.get("training_path") or not state.get("sampler_path"):
        save_checkpoint(adapter, output_dir, state, rng, f"{stage}-initial")
    else:
        save_state(output_dir, state, rng)


def record_validation(bridge: Any, adapter: Any, rows: list[dict], config: dict, output_dir: Path,
                      state: dict, rng: random.Random, stage: str,
                      training_path: str | None, sampler_path: str | None) -> dict | None:
    """Durably record validation and select checkpoints without consulting test."""
    if config.get("diagnostic_only") or any(task_metadata(row).get("diagnosticOnly") for row in rows):
        raise ValueError("diagnostic-only tasks cannot drive validation or checkpoint selection")
    if not any(row["split"] == "validation" for row in rows):
        state["compression_gate_open"] = False
        state["validation_unavailable"] = True
        state["pending_validation"] = None
        save_state(output_dir, state, rng)
        return None
    if state.get("final_selection_hash"):
        raise ValueError("final test selection is sealed; further validation requires a new experiment")
    pending = {"stage": stage, "training_path": training_path, "sampler_path": sampler_path}
    if state.get("pending_validation") not in (None, pending):
        raise ValueError("another checkpoint has unfinished validation")
    state["pending_validation"] = pending
    save_state(output_dir, state, rng)
    adapter.create_sampling_client(checkpoint=sampler_path)
    summary = evaluate(bridge, adapter, rows, config, output_dir, stage, "validation", resume=True,
                       checkpoint=sampler_path)
    candidate = {**pending, "split": "validation", "summary": summary,
                 "sft_batches_completed": state.get("sft_batches_completed", 0),
                 "rl_steps_completed": state.get("rl_steps_completed", 0),
                 "optimizer_lineage": _optimizer_lineage(state) if training_path
                 and training_path == state.get("training_path") else _optimizer_lineage({"training_path": training_path})}
    candidates = state.setdefault("validation_candidates", [])
    existing = next((item for item in candidates if item["stage"] == stage), None)
    if existing is not None and existing != candidate:
        raise ValueError("validation stage changed its checkpoint or summary")
    if existing is None:
        candidates.append(candidate)
    state["selected_checkpoint"] = choose_validation_checkpoint(candidates, config)
    trained = [item for item in candidates if item["training_path"]]
    state["best_trained_checkpoint"] = choose_validation_checkpoint(trained, config)
    anchor = max(item["summary"]["complete_execution_accuracy"] for item in candidates)
    accuracy = summary["complete_execution_accuracy"]
    gate = accuracy >= config["compression_min_accuracy"] and accuracy >= anchor - config["accuracy_tolerance"]
    state["compression_gate_open"] = gate
    previous = state.get("last_validation_summary")
    alert = bool(previous and accuracy < previous["complete_execution_accuracy"]
                 and summary["mean_generated_tokens"] < previous["mean_generated_tokens"])
    state["last_validation_summary"] = summary
    state["pending_validation"] = None
    append_jsonl(output_dir / "metrics.jsonl", {"stage": "validation", "checkpoint_stage": stage,
                 "accuracy_anchor": anchor, "compression_gate_open": gate,
                 "accuracy_fell_while_tokens_fell": alert, "summary": summary,
                 "selected_stage": state["selected_checkpoint"]["stage"]})
    # Keep rollback inside the durable validation transaction. Resuming a
    # partially completed validation must perform the same restoration as an
    # uninterrupted run, even when the RL step itself was already checkpointed.
    best = state.get("best_trained_checkpoint")
    # Roll back on compression-gate failure during compression RL, or on a real
    # accuracy regression beyond accuracy_tolerance during likelihood/correctness RL (never
    # merely because accuracy is still climbing below compression_min_accuracy).
    regressed = (not gate) if config.get("rl_objective", "likelihood") == "compression" else (accuracy < anchor - config["accuracy_tolerance"])
    if (config.get("rollback_on_validation_regression", True)
            and stage.startswith("rl-") and regressed and best and best["training_path"] != state.get("training_path")):
        event = {"step": state.get("rl_steps_completed", 0), "validation_stage": stage,
                 "from": state.get("training_path"), "to": best["training_path"],
                 "reason": "validation accuracy below compression gate; restore selected optimizer state"}
        adapter.create_training_client(checkpoint=best["training_path"])
        state.update(training_path=best["training_path"], sampler_path=best["sampler_path"],
                     optimizer_lineage=_optimizer_lineage(best))
        state.setdefault("rollback_events", []).append(event)
        append_jsonl(output_dir / "metrics.jsonl", {"stage": "rollback", **event})
    save_state(output_dir, state, rng)
    return candidate


def resume_validation(bridge: Any, adapter: Any, rows: list[dict], config: dict, output_dir: Path,
                      state: dict, rng: random.Random) -> None:
    pending = state.get("pending_validation")
    if pending:
        record_validation(bridge, adapter, rows, config, output_dir, state, rng, **pending)


def maybe_validate_checkpoint(bridge: Any, adapter: Any, rows: list[dict], config: dict,
                              output_dir: Path, state: dict, rng: random.Random,
                              name: str, *, force: bool = False) -> dict | None:
    if not force and not config["validation_every"]:
        return None
    return record_validation(bridge, adapter, rows, config, output_dir, state, rng, name,
                             state.get("training_path"), state.get("sampler_path"))


def require_training_data(rows: list[dict], config: dict) -> None:
    if (config.get("evaluation_only") or config.get("diagnostic_only")
            or any(row.get("diagnosticOnly") or task_metadata(row).get("diagnosticOnly") for row in rows)):
        raise ValueError("evaluation-only or diagnosticOnly datasets are prohibited from training")


def _compact_initial_user_text_for_sft(initial_user_text: str) -> str:
    """Strip inline preloaded code blocks from initial user prompt to match compacted window."""
    if "```" not in initial_user_text:
        return initial_user_text.strip()
    lines = initial_user_text.splitlines()
    kept: list[str] = []
    in_fence = False
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        if stripped.startswith("File: ") and ("(" in stripped and ")" in stripped):
            continue
        kept.append(line)
    compact = "\n".join(kept).strip()
    return compact or initial_user_text.strip()


def _merge_leading_user_messages(segment_msgs: list[dict]) -> list[dict]:
    """Ensure a compacted segment has a single merged user turn (no consecutive user messages)."""
    out: list[dict] = []
    for msg in segment_msgs:
        if (
            out
            and out[-1].get("role") == "user"
            and msg.get("role") == "user"
            and isinstance(out[-1].get("content"), str)
            and isinstance(msg.get("content"), str)
        ):
            out[-1] = {
                "role": "user",
                "content": f"{out[-1]['content'].rstrip()}\n\n{msg['content'].lstrip()}",
            }
        else:
            out.append(copy.deepcopy(msg))
    return out


def _extract_post_handover_gold(row_item: dict) -> tuple[list[dict], str | None]:
    """Extract remaining post-handover gold assistant/tool actions plus optional pre-handover thinking traces."""
    meta = row_item.get("metadata") or {}
    segs = meta.get("handoverSegments") if isinstance(meta, dict) else None
    if isinstance(segs, dict) and isinstance(segs.get("segment1"), list):
        seg1 = segs["segment1"]
        first_asst = next((i for i, m in enumerate(seg1) if isinstance(m, dict) and m.get("role") == "assistant"), 0)
        pre_traces = []
        for m in (segs.get("segment0") or []):
            if isinstance(m, dict) and m.get("role") == "assistant" and isinstance(m.get("content"), list):
                for part in m["content"]:
                    if isinstance(part, dict) and part.get("type") == "thinking" and part.get("thinking"):
                        pre_traces.append(str(part["thinking"]).strip())
        return list(seg1[first_asst:]), ("\n---\n".join(pre_traces) if pre_traces else None)
    msgs = row_item.get("messages") or []
    for idx, m in enumerate(msgs):
        if isinstance(m, dict) and m.get("role") == "tool" and m.get("name") == "context.handover":
            rest = msgs[idx + 1 :]
            first_asst = next((i for i, rm in enumerate(rest) if isinstance(rm, dict) and rm.get("role") == "assistant"), 0)
            return list(rest[first_asst:]), None
    # No reference handover boundary present in this row: do NOT fall back to turn 0.
    return [], None


def expand_handover_sft_examples(row: dict) -> list[dict]:
    """Expand handover rows into true fresh-window Segment 0 + Segment 1..K SFT examples.

    Without splitting, flat handover transcripts keep the entire pre-handover history above
    `[Context Handover #N]`, creating a train/eval mismatch where SFT can cheat by reading
    back across the boundary while live RL/eval replaces history with `compactedMessages`.
    """
    meta = task_metadata(row)
    raw_meta = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
    segs = raw_meta.get("handoverSegments") if isinstance(raw_meta, dict) else None
    if isinstance(segs, dict) and isinstance(segs.get("segment0"), list) and isinstance(segs.get("segment1"), list):
        expanded: list[dict] = []
        seg_keys = sorted(
            (k for k in segs.keys() if k.startswith("segment") and isinstance(segs[k], list)),
            key=lambda k: int(k[7:]) if k[7:].isdigit() else 999,
        )
        for sk in seg_keys:
            seg_msgs = _merge_leading_user_messages(segs[sk])
            if any(isinstance(m, dict) and m.get("role") == "assistant" for m in seg_msgs):
                expanded.append({"messages": seg_msgs, "metadata": {**meta, "handover_sft_segment": sk}})
        if expanded:
            return expanded

    msgs = row.get("messages") or []
    boundaries: list[tuple[int, int]] = []  # (assistant_handover_idx, handover_user_idx)
    for idx, msg in enumerate(msgs):
        if not isinstance(msg, dict) or msg.get("role") != "assistant":
            continue
        tcs = msg.get("tool_calls") or []
        if not any(
            isinstance(tc, dict)
            and ((tc.get("function") or {}).get("name") or tc.get("name")) == "context.handover"
            for tc in tcs
        ):
            continue
        # Find the immediately following `[Context Handover #...]` user message after tool obs.
        ho_user_idx = None
        for j in range(idx + 1, min(len(msgs), idx + 8)):
            mj = msgs[j]
            if not isinstance(mj, dict):
                continue
            if mj.get("role") == "assistant":
                break
            if mj.get("role") == "user" and "[Context Handover #" in str(mj.get("content") or ""):
                ho_user_idx = j
                break
        if ho_user_idx is not None:
            boundaries.append((idx, ho_user_idx))

    if not boundaries:
        return [{"messages": msgs, "metadata": meta}]

    prefix = [copy.deepcopy(m) for m in msgs[:3] if isinstance(m, dict) and m.get("role") in ("system", "tool_declare")]
    first_user = next((m for m in msgs if isinstance(m, dict) and m.get("role") == "user"), None)
    compact_header = _compact_initial_user_text_for_sft(str(first_user.get("content") or "")) if first_user else ""

    expanded_rows: list[dict] = []
    # Segment 0: from start up to & including the first context.handover assistant turn
    seg0 = copy.deepcopy(msgs[: boundaries[0][0] + 1])
    if any(isinstance(m, dict) and m.get("role") == "assistant" for m in seg0):
        expanded_rows.append({"messages": seg0, "metadata": {**meta, "handover_sft_segment": "segment0"}})

    # Segments 1..K: fresh compacted window starting from `[system, tool_declare, merged_user]`
    for b_idx, (_asst_idx, ho_user_idx) in enumerate(boundaries):
        end_idx = (boundaries[b_idx + 1][0] + 1) if (b_idx + 1 < len(boundaries)) else len(msgs)
        ho_user_text = str(msgs[ho_user_idx].get("content") or "")
        merged_content = f"{compact_header}\n\n{ho_user_text}".strip() if compact_header else ho_user_text
        seg_msgs = [
            *copy.deepcopy(prefix),
            {"role": "user", "content": merged_content},
            *copy.deepcopy(msgs[ho_user_idx + 1 : end_idx]),
        ]
        if any(isinstance(m, dict) and m.get("role") == "assistant" for m in seg_msgs):
            expanded_rows.append(
                {"messages": seg_msgs, "metadata": {**meta, "handover_sft_segment": f"segment{b_idx + 1}"}}
            )

    return expanded_rows if expanded_rows else [{"messages": msgs, "metadata": meta}]


def train_sft(bridge: Any, adapter: Any, rows: list[dict], config: dict, output_dir: Path,
              state: dict, rng: random.Random) -> None:
    require_training_data(rows, config)
    _require_clean_updates(output_dir, state, rng)
    resume_validation(bridge, adapter, rows, config, output_dir, state, rng)
    if state["phase"] in ("rl", "rl_done"):
        raise ValueError("cannot restart the SFT stage after RL in the same run directory")
    if state["phase"] == "sft_done":
        finish_sft_selection(adapter, config, output_dir, state, rng)
        return
    train_rows = sorted((row for row in rows if row["split"] == "train"), key=lambda row: row["id"])
    if not train_rows:
        raise ValueError("no training rows")
    adapter.create_training_client(checkpoint=state.get("training_path"))
    _ensure_initial_checkpoint(adapter, output_dir, state, rng, "sft")
    epoch_plans = [sft_epoch_rows(train_rows, config, epoch) for epoch in range(config["sft_epochs"])]
    total_batches = sum((len(ordered) + config["batch_size"] - 1) // config["batch_size"] for ordered in epoch_plans)
    batch_index = 0
    for epoch, ordered in enumerate(epoch_plans):
        for start in range(0, len(ordered), config["batch_size"]):
            batch_index += 1
            if batch_index <= state["sft_batches_completed"]:
                continue
            batch_started = time.monotonic()
            batch = ordered[start:start + config["batch_size"]]
            examples: list[dict] = []
            for row in batch:
                examples.extend(expand_handover_sft_examples(row))
            lr = scheduled_learning_rate(config["sft_learning_rate"], batch_index - 1, total_batches, config)
            options = {"learning_rate": lr}
            metrics, pending = _submit_update(adapter, output_dir, state, config, stage="sft", step=batch_index,
                payload={"method": "sft_train", "examples": examples, "options": options},
                context={"epoch": epoch, "ids": [row["id"] for row in batch],
                         "source_hashes": [row["sourceHash"] for row in batch]},
                call=lambda: adapter.sft_train(examples, **options))
            state.update(sft_batches_completed=batch_index, phase="sft")
            append_jsonl(output_dir / "metrics.jsonl", {"stage": "sft", "batch": batch_index,
                         "update_attempt_id": pending["attempt_id"],
                         "epoch": epoch, "ids": [row["id"] for row in batch], "metrics": metrics,
                         "learning_rate": lr, "weighting": config["sft_weighting"],
                         "tiers": [task_metadata(row)["tier"] for row in batch],
                         "features": sorted({feature for row in batch for feature in task_metadata(row)["features"]})})
            inner_metrics = metrics.get("metrics", {}) if isinstance(metrics, dict) else {}
            loss_val = inner_metrics.get("loss:sum", inner_metrics.get("loss"))
            loss_str = f"{loss_val:.4f}" if isinstance(loss_val, (int, float)) else "n/a"
            print(f"sft batch {batch_index}/{total_batches} (epoch {epoch + 1}/{config['sft_epochs']}): "
                  f"lr={lr:.2e} loss={loss_str} ({time.monotonic() - batch_started:.1f}s)",
                  file=sys.stderr, flush=True)
            validate = bool(config["validation_every"] and batch_index % config["validation_every"] == 0)
            _commit_update(adapter, output_dir, state, rng, pending,
                           published=batch_index % config["checkpoint_every"] == 0 or validate,
                           validation_pending=validate, config=config)
            if validate:
                maybe_validate_checkpoint(bridge, adapter, rows, config, output_dir, state, rng,
                                          f"sft-{batch_index:06d}")
    state["phase"] = "sft_done"
    final_name = f"sft-final-{batch_index:06d}"
    save_checkpoint(adapter, output_dir, state, rng, final_name, validation_pending=True)
    maybe_validate_checkpoint(bridge, adapter, rows, config, output_dir, state, rng, final_name, force=True)
    finish_sft_selection(adapter, config, output_dir, state, rng)
    adapter.refresh_sampler()


def finish_sft_selection(adapter: Any, config: dict, output_dir: Path, state: dict, rng: random.Random) -> None:
    sft_candidates = [candidate for candidate in state.get("validation_candidates", [])
                      if candidate["stage"].startswith("sft-")]
    selected = choose_validation_checkpoint(sft_candidates, config)
    if selected:
        state.update(sft_training_path=selected["training_path"], sft_sampler_path=selected["sampler_path"],
                     training_path=selected["training_path"], sampler_path=selected["sampler_path"],
                     optimizer_lineage=_optimizer_lineage(selected))
        adapter.create_training_client(checkpoint=state["training_path"])
        save_state(output_dir, state, rng)


def train_rl(bridge: Any, adapter: Any, rows: list[dict], config: dict, output_dir: Path,
             state: dict, rng: random.Random, training_ready: bool = False) -> None:
    require_training_data(rows, config)
    _require_clean_updates(output_dir, state, rng)
    resume_validation(bridge, adapter, rows, config, output_dir, state, rng)
    if state["phase"] == "rl_done":
        return
    if int(config.get("rl_steps", 0)) <= 0:
        state["phase"] = "rl_done"
        save_state(output_dir, state, rng)
        return
    train_rows = sorted((row for row in rows if row["split"] == "train"), key=lambda row: row["id"])
    if not train_rows:
        raise ValueError("no training rows")
    if not training_ready:
        adapter.create_training_client(checkpoint=state.get("training_path"))
    _ensure_initial_checkpoint(adapter, output_dir, state, rng, "rl")
    if (state.get("sft_sampler_path") and not any(candidate["sampler_path"] == state["sft_sampler_path"]
            for candidate in state.get("validation_candidates", []))):
        record_validation(bridge, adapter, rows, config, output_dir, state, rng, "sft-initial",
                          state.get("sft_training_path", state.get("training_path")), state["sft_sampler_path"])
    needs_reference = bool(config["reference_kl_coef"]) or (
        config.get("opsd_coef", 0.0) > 0 and config.get("opsd_teacher") == "reference"
    )
    if needs_reference:
        if not state.get("sft_sampler_path"):
            raise ValueError("reference KL or reference OPSD teacher requires the recorded SFT sampler checkpoint")
        adapter.set_reference_checkpoint(state["sft_sampler_path"])
    prompts_per_step = config.get("rl_prompts_per_step", 1)
    concurrency = max(1, int(config.get("rollout_concurrency", 1)))
    likelihood_mode = config.get("rl_objective") == "likelihood"
    rollout_fraction = float(config.get("multiturn_rollout_fraction", 0.0)) if likelihood_mode else 0.0
    temp_spread = float(config.get("rl_group_temperature_spread", 0.0))
    base_temp = float(config["temperature"])
    group_size = config["group_size"]
    if temp_spread > 0.0 and group_size >= 2:
        group_temps = [base_temp + temp_spread * (i / (group_size - 1)) for i in range(group_size)]
    else:
        group_temps = [base_temp] * group_size
    turn_cache: dict[str, list[dict]] = {}
    ephemeral_sampler_active = False
    for step in range(state["rl_steps_completed"], config["rl_steps"]):
        step_started = time.monotonic()
        if not ephemeral_sampler_active:
            adapter.create_sampling_client(checkpoint=state["sampler_path"])
        active_sampler = getattr(adapter, "sampling_revision", state["sampler_path"]) if ephemeral_sampler_active else state["sampler_path"]
        policy = {"training_path": state["training_path"], "sampler_path": active_sampler,
                  "lineage": _optimizer_lineage(state)}
        coefficient = compression_coefficient(config, step, gate_open=state.get("compression_gate_open", False))
        batch_groups = []
        for _ in range(prompts_per_step):
            row, curriculum_selection = curriculum_pick(train_rows, config, state, rng)
            meta = task_metadata(row)
            ext_calls = meta.get("externalCalls", 0)
            code_load_calls = meta.get("codeLoadCalls", 0)
            has_ext = (
                (isinstance(ext_calls, (int, float)) and not isinstance(ext_calls, bool) and ext_calls > 0)
                or (isinstance(code_load_calls, (int, float)) and not isinstance(code_load_calls, bool) and code_load_calls > 0)
                or isinstance((row.get("task") or {}).get("files"), dict)
            )
            if likelihood_mode:
                if rollout_fraction > 0.0 and has_ext and rng.random() < rollout_fraction:
                    group_mode = "rollout"
                    turn_target = None
                else:
                    group_mode = "likelihood"
                    turns = turn_cache.get(row["id"])
                    if turns is None:
                        if is_spec_to_exec_row(row) and _accepts_kwarg(adapter.extract_turn_targets, "task"):
                            turns = adapter.extract_turn_targets(row["messages"], task=row["task"])
                        else:
                            turns = adapter.extract_turn_targets(row["messages"])
                        turn_cache[row["id"]] = turns
                    if not turns:
                        raise ValueError(f"Task {row['id']} has no assistant turns for likelihood RL")
                    turn_target = pick_turn_target(turns, config, rng)
            else:
                group_mode = "rollout"
                turn_target = None
            seeds = [rng.randrange(2147483647) for _ in range(group_size)]
            batch_groups.append((row, curriculum_selection, seeds, turn_target, group_mode))
        if prompts_per_step == 1:
            row, curriculum_selection, seeds, turn_target, group_mode = batch_groups[0]
            group_context = digest({"step": step + 1, "task": row["task"], "seeds": seeds,
                                    **({"turn_index": turn_target["turn_index"]} if turn_target is not None else {}),
                                    **({"mode": group_mode} if rollout_fraction > 0.0 else {}),
                                    "config_hash": config_fingerprint(config), "compression_coefficient": coefficient,
                                    "curriculum": curriculum_selection,
                                    "implementation_hash": state.get("implementation_hash"),
                                    "policy": policy})
        else:
            group_context = digest({"step": step + 1,
                                    "groups": [{"task": r["task"], "seeds": s, "curriculum": c,
                                                **({"turn_index": tt["turn_index"]} if tt is not None else {}),
                                                **({"mode": gm} if rollout_fraction > 0.0 else {})}
                                               for r, c, s, tt, gm in batch_groups],
                                    "config_hash": config_fingerprint(config), "compression_coefficient": coefficient,
                                    "implementation_hash": state.get("implementation_hash"),
                                    "policy": policy})
        expected_total = prompts_per_step * group_size
        flat_plan = [
            (r, c, s, tt, gm, group_temps[idx])
            for r, c, seeds, tt, gm in batch_groups
            for idx, s in enumerate(seeds)
        ]
        destination = output_dir / "rollouts" / f"rl-{step + 1:06d}.jsonl"
        partial = destination.with_suffix(".partial.jsonl")
        records = read_jsonl(destination if destination.exists() else partial) if destination.exists() or partial.exists() else []
        if len(records) > expected_total or any(
                record.get("group_context") != group_context or record.get("seed") != flat_plan[index][2]
                or record.get("policy") != policy
                for index, record in enumerate(records)):
            raise ValueError("saved RL group differs in task, seeds, configuration, or policy checkpoint")
        write_jsonl(partial, records)
        pending_plan = flat_plan[len(records):]

        def _run_rl_rollout(row: dict, seed: int, turn_target: dict | None, group_mode: str, rollout_temp: float) -> dict:
            if group_mode == "likelihood":
                assert turn_target is not None
                score_teacher = bool(config.get("opsd_coef", 0.0) > 0)
                sample_kwargs: dict[str, Any] = {
                    "seed": seed,
                    "max_tokens": config["max_tokens"],
                    "temperature": rollout_temp,
                }
                if score_teacher:
                    sample_kwargs["score_teacher"] = True
                    sample_kwargs["teacher_ll_threshold"] = config.get("opsd_ll_threshold")
                    if config.get("opsd_teacher") == "reference":
                        sample_kwargs["teacher_scorer"] = adapter.reference_client
                sample = adapter.sample_thinking_and_score_target(turn_target, **sample_kwargs)
                terminated = bool(sample["terminated"] and sample["target_logprob_sum"] is not None)
                tool_call_count = int(turn_target.get("tool_call_count", 1 if turn_target["is_tool_call"] else 0))
                record = {
                    "seed": seed,
                    "samples": [sample],
                    "generated_tokens": sample["generated_tokens"],
                    "turns": 1,
                    "turn_index": turn_target["turn_index"],
                    "operation": turn_target["operation"],
                    "operations": list(
                        turn_target.get("operations")
                        or ([turn_target["operation"]] if turn_target["is_tool_call"] and turn_target.get("operation") else [])
                    ),
                    "tool_call_count": tool_call_count,
                    "is_parallel_tool_call": bool(turn_target.get("is_parallel_tool_call", tool_call_count > 1)),
                    "is_tool_call": turn_target["is_tool_call"],
                    "terminated": terminated,
                    "truncated": not terminated,
                    "target_logprob_sum": sample["target_logprob_sum"],
                    "target_logprob_mean": sample["target_logprob_mean"],
                    "grade": {
                        "success": terminated,
                        "reward": float(sample["target_logprob_sum"]) if terminated else -200.0,
                        "reason": "likelihood-scored" if terminated else "thinking-truncated",
                        "failureCategory": None if terminated else "truncation",
                        "generatedTokens": sample["generated_tokens"],
                        "externalCalls": tool_call_count,
                        "complete": terminated,
                    },
                    "token_categories": sample["token_categories"],
                }
            else:
                rollout_kwargs: dict[str, Any] = {"temperature": rollout_temp} if temp_spread > 0.0 else {}
                if is_spec_to_exec_row(row):
                    rollout_kwargs["prompt_override"] = extract_spec_to_exec_prompt_prefix(row)
                record = rollout(bridge, adapter, row["task"], config, seed, **rollout_kwargs)
            lang = row.get("language") or (row.get("task") or {}).get("language")
            extra_lang = {"language": lang} if lang else {}
            record.update(group_context=group_context, task_id=row["id"], family=row["family"],
                          source_hash=row["sourceHash"], split="train", step=step + 1,
                          policy=copy.deepcopy(policy),
                          split_component=row.get("split_component"), features=task_metadata(row)["features"],
                          tier=task_metadata(row)["tier"], **extra_lang)
            return record

        tolerate_rl_errors = bool(config.get("tolerate_rollout_errors", False))
        rl_step_infra_errors = 0

        def _infra_failure_rl_record(row: dict, seed: int, group_mode: str, error: Exception) -> dict:
            lang = row.get("language") or (row.get("task") or {}).get("language")
            extra_lang = {"language": lang} if lang else {}
            return {
                "task_id": row["id"], "family": row["family"], "seed": seed,
                "backend": getattr(adapter, "backend_name", "test-double"),
                "samples": [], "messages": [], "generated_tokens": 0,
                "complete": False, "terminated": False,
                "rl_mode": group_mode,
                "infrastructure_error": {"type": type(error).__name__, "message": str(error)},
                "grade": {"success": False, "reward": 0.0, "reason": "infrastructure_error",
                          "failureCategory": "infrastructure_error", "generatedTokens": 0,
                          "externalCalls": 0, "complete": False, "environmentReward": 0.0},
                "group_context": group_context, "source_hash": row["sourceHash"], "split": "train",
                "step": step + 1, "policy": copy.deepcopy(policy),
                "split_component": row.get("split_component"),
                "features": task_metadata(row)["features"], "tier": task_metadata(row)["tier"],
                **extra_lang,
            }

        if concurrency == 1 or len(pending_plan) <= 1:
            for row, _curriculum_selection, seed, turn_target, group_mode, rollout_temp in pending_plan:
                try:
                    record = _run_rl_rollout(row, seed, turn_target, group_mode, rollout_temp)
                except (RolloutError, AdapterError, BridgeError) as error:
                    err_rec = getattr(error, "record", None)
                    err_payload = err_rec if isinstance(err_rec, dict) else {
                        "task_id": row["id"], "error": {"type": type(error).__name__, "message": str(error)}}
                    append_jsonl(output_dir / "infrastructure-errors.jsonl", {
                        **err_payload, "phase": "rl", "step": step + 1,
                        "group_context": group_context, "configuration_hash": config_fingerprint(config)})
                    rl_step_infra_errors += 1
                    if not tolerate_rl_errors or rl_step_infra_errors >= len(pending_plan):
                        raise
                    print(f"warning: tolerating RL rollout error on {row['id']}: {error}", file=sys.stderr, flush=True)
                    record = _infra_failure_rl_record(row, seed, group_mode, error)
                records.append(record)
                append_jsonl(partial, record)
        else:
            ordered_results: list[dict | None] = [None] * len(pending_plan)
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(concurrency, len(pending_plan))) as pool:
                futures = {pool.submit(_run_rl_rollout, row, seed, turn_target, group_mode, rollout_temp): idx
                           for idx, (row, _c, seed, turn_target, group_mode, rollout_temp) in enumerate(pending_plan)}
                try:
                    for future in concurrent.futures.as_completed(futures):
                        idx = futures[future]
                        try:
                            ordered_results[idx] = future.result()
                        except (RolloutError, AdapterError, BridgeError) as error:
                            row_i, _c_i, seed_i, _tt_i, mode_i, _temp_i = pending_plan[idx]
                            err_rec = getattr(error, "record", None)
                            err_payload = err_rec if isinstance(err_rec, dict) else {
                                "task_id": row_i["id"], "error": {"type": type(error).__name__, "message": str(error)}}
                            append_jsonl(output_dir / "infrastructure-errors.jsonl", {
                                **err_payload, "phase": "rl", "step": step + 1,
                                "group_context": group_context, "configuration_hash": config_fingerprint(config)})
                            rl_step_infra_errors += 1
                            if not tolerate_rl_errors or rl_step_infra_errors >= len(pending_plan):
                                raise
                            print(f"warning: tolerating RL rollout error on {row_i['id']}: {error}",
                                  file=sys.stderr, flush=True)
                            ordered_results[idx] = _infra_failure_rl_record(row_i, seed_i, mode_i, error)
                except Exception:
                    for future in futures:
                        future.cancel()
                    raise
            for record in ordered_results:
                assert record is not None
                records.append(record)
                append_jsonl(partial, record)
        if any(sample.get("sampler_revision", policy["sampler_path"]) != policy["sampler_path"]
               for record in records for sample in record["samples"]):
            raise ValueError("sampled RL sequence does not match the durable sampler checkpoint")
        all_signals = []
        counters = state.setdefault("rl_group_counts", {"all_failure": 0, "mixed_success": 0,
                                                         "all_success": 0, "zero_advantage": 0, "useful": 0})
        curriculum_results = []
        multiturn_opsd_turns = 0
        multiturn_opsd_enabled = (
            likelihood_mode
            and rollout_fraction > 0.0
            and bool(config.get("multiturn_opsd_on_failure", False))
            and hasattr(adapter, "score_rollout_turn_failure")
        )
        handover_opsd_enabled = (
            bool(config.get("handover_continuation_opsd", False))
            and float(config.get("opsd_coef", 0.0)) > 0.0
            and hasattr(adapter, "score_handover_opsd")
        )

        for group_idx, (row, curriculum_selection, _seeds, turn_target, group_mode) in enumerate(batch_groups):
            group_records = records[group_idx * group_size:(group_idx + 1) * group_size]
            is_likelihood_group = (group_mode == "likelihood")
            trace_units = estimate_trace_length_units(row, turn_target=turn_target)
            sig = (
                likelihood_advantages(group_records, config, coefficient, trace_length_units=trace_units)
                if is_likelihood_group
                else execution_advantages(group_records, config, coefficient, trace_length_units=trace_units)
            )
            all_signals.append(sig)
            for index, record in enumerate(group_records):
                record.update(advantage=sig["advantages"][index],
                              correctness_advantage=sig["correctness_advantages"][index],
                              length_advantage=sig["length_advantages"][index],
                              length_contribution=sig["length_contributions"][index],
                              compression_coefficient=sig["effective_compression_coefficient"],
                              base_compression_coefficient=coefficient,
                              effective_compression_coefficient=sig["effective_compression_coefficient"],
                              effective_length_scale=sig["effective_length_scale"],
                              length_free_budget=sig["length_free_budget"],
                              trace_length_units=sig["trace_length_units"])
                if is_likelihood_group:
                    t_adv = sig["target_advantages"][index]
                    record["target_advantage"] = t_adv
                    if record["samples"]:
                        record["samples"][0]["target_advantage"] = t_adv
                    tok_adv = (sig.get("token_advantages") or [None] * len(group_records))[index]
                    if tok_adv is not None and record["samples"]:
                        record["samples"][0]["token_advantages"] = tok_adv
                    opsd_deltas = (sig.get("opsd_token_deltas") or [None] * len(group_records))[index]
                    if opsd_deltas is not None and record["samples"]:
                        record["samples"][0]["opsd_token_deltas"] = opsd_deltas
                    if (tok_adv is not None and any(abs(v) > 1e-12 for v in tok_adv)) or (
                        opsd_deltas is not None and any(abs(v) > 1e-12 for v in opsd_deltas)
                    ):
                        record["has_token_advantages"] = True
            if (not is_likelihood_group) and multiturn_opsd_enabled and row.get("messages"):
                row_is_spec = is_spec_to_exec_row(row)
                turns = turn_cache.get(row["id"])
                if turns is None:
                    if row_is_spec and _accepts_kwarg(adapter.extract_turn_targets, "task"):
                        turns = adapter.extract_turn_targets(row["messages"], task=row["task"])
                    else:
                        turns = adapter.extract_turn_targets(row["messages"])
                    turn_cache[row["id"]] = turns
                row_has_tools = any(m.get("role") == "tool" for m in row["messages"])
                row_has_code_load = (not row_is_spec) and (
                    isinstance((row.get("task") or {}).get("files"), dict)
                    or any(m.get("role") == "tool" and m.get("name") == "code.load" for m in row["messages"])
                )
                mt_opsd_scored = 0
                mt_opsd_active = 0
                mt_opsd_ratios: list[float] = []
                teacher_scorer = adapter.reference_client if config.get("opsd_teacher") == "reference" else None
                raw_tool_anchor = config.get("tool_turn_anchor_weight")
                base_anchor = float(config.get("target_anchor_weight", 0.25))
                for index, record in enumerate(group_records):
                    if record["grade"].get("success"):
                        continue
                    if record["grade"].get("reason") in ("turn_budget_exhausted", "generated_token_budget_exhausted", "context_budget_exhausted"):
                        continue
                    samples = record.get("samples") or []
                    if not samples or not turns:
                        continue
                    k = len(samples) - 1
                    fail_sample = samples[k]
                    if fail_sample.get("provenance_error"):
                        continue
                    rec_msgs = record.get("messages") or []
                    if (
                        rec_msgs
                        and isinstance(fail_sample.get("message"), dict)
                        and rec_msgs[-1].get("role") == "assistant"
                    ):
                        prefix_messages = rec_msgs[:-1]
                    else:
                        prefix_messages = rec_msgs
                    rec_has_code_load = any(
                        m.get("role") == "tool" and m.get("name") == "code.load"
                        for m in prefix_messages
                    )
                    turn_target = None
                    if row_has_code_load or rec_has_code_load:
                        # Flexible code.load rollouts may batch or choose different granularity
                        # than the teacher; only align to a teacher turn when the exact prefix
                        # tool observation sequence matches identically.
                        if all("message_index" in t for t in turns):
                            prefix_tool_obs = [
                                (m.get("name"), m.get("content"))
                                for m in prefix_messages
                                if m.get("role") == "tool"
                            ]
                            turn_target = next(
                                (
                                    t for t in turns
                                    if [
                                        (m.get("name"), m.get("content"))
                                        for m in row["messages"][:t["message_index"]]
                                        if m.get("role") == "tool"
                                    ] == prefix_tool_obs
                                ),
                                None,
                            )
                    else:
                        if row_has_tools and all("message_index" in t for t in turns):
                            prefix_tool_obs = [
                                (m.get("name"), m.get("content"))
                                for m in prefix_messages
                                if m.get("role") == "tool"
                            ]
                            tool_count_so_far = len(prefix_tool_obs)
                            row_has_multi_tool = any(
                                m.get("role") == "assistant"
                                and isinstance(m.get("tool_calls"), list)
                                and len(m["tool_calls"]) > 1
                                for m in row["messages"]
                            )
                            rec_has_multi_tool = any(
                                m.get("role") == "assistant"
                                and isinstance(m.get("tool_calls"), list)
                                and len(m["tool_calls"]) > 1
                                for m in prefix_messages
                            )
                            if row_has_multi_tool or rec_has_multi_tool:
                                from collections import Counter
                                prefix_counter = Counter(prefix_tool_obs)
                                turn_target = next(
                                    (
                                        t for t in turns
                                        if [
                                            (m.get("name"), m.get("content"))
                                            for m in row["messages"][:t["message_index"]]
                                            if m.get("role") == "tool"
                                        ] == prefix_tool_obs
                                    ),
                                    None,
                                )
                                if turn_target is None:
                                    turn_target = next(
                                        (
                                            t for t in turns
                                            if Counter(
                                                (m.get("name"), m.get("content"))
                                                for m in row["messages"][:t["message_index"]]
                                                if m.get("role") == "tool"
                                            ) == prefix_counter
                                        ),
                                        None,
                                    )
                            else:
                                if tool_count_so_far >= k:
                                    turn_target = next(
                                        (
                                            t for t in turns
                                            if sum(1 for m in row["messages"][:t["message_index"]] if m.get("role") == "tool")
                                            == tool_count_so_far
                                        ),
                                        None,
                                    )
                                if turn_target is None and k < len(turns):
                                    cand = turns[k]
                                    cand_tool_count = sum(
                                        1 for m in row["messages"][:cand["message_index"]] if m.get("role") == "tool"
                                    )
                                    if tool_count_so_far == 0 or cand_tool_count == tool_count_so_far:
                                        turn_target = cand
                        elif k < len(turns):
                            turn_target = turns[k]
                    if turn_target is None:
                        continue
                    raw_mt_fail_anchor = config.get("multiturn_failure_anchor_weight")
                    if raw_mt_fail_anchor is not None:
                        eff_anchor = float(raw_mt_fail_anchor)
                    else:
                        eff_anchor = (
                            float(raw_tool_anchor)
                            if (turn_target.get("is_tool_call") and raw_tool_anchor is not None)
                            else base_anchor
                        )
                    fail_kwargs: dict[str, Any] = {
                        "opsd_coef": float(config.get("opsd_coef", 0.0)),
                        "opsd_clip": float(config.get("opsd_clip", 5.0)),
                        "teacher_scorer": teacher_scorer,
                        "anchor_weight": eff_anchor,
                    }
                    if bool(config.get("opsd_center_deltas", False)) and _accepts_kwarg(adapter.score_rollout_turn_failure, "opsd_center_deltas"):
                        fail_kwargs["opsd_center_deltas"] = True
                    if row_is_spec and _accepts_kwarg(adapter.score_rollout_turn_failure, "task"):
                        fail_kwargs["task"] = row["task"]
                    credit = adapter.score_rollout_turn_failure(
                        fail_sample,
                        prefix_messages,
                        turn_target,
                        **fail_kwargs,
                    )
                    opsd_deltas = credit.get("opsd_token_deltas")
                    anchor_sample = credit.get("anchor_sample")
                    scored_toks = int(credit.get("opsd_tokens_scored", 0) or 0)
                    base_adv = float(sig["advantages"][index])
                    assigned_credit = False
                    nonzero_credit = False
                    if opsd_deltas is not None:
                        fail_sample["opsd_token_deltas"] = opsd_deltas
                        fail_sample["token_advantages"] = [base_adv + float(d) for d in opsd_deltas]
                        if any(abs(float(d)) > 1e-12 for d in opsd_deltas):
                            record["has_token_advantages"] = True
                            assigned_credit = True
                            nonzero_credit = True
                    if scored_toks > 0:
                        mt_opsd_scored += 1
                        if opsd_deltas is not None and any(abs(float(d)) > 1e-12 for d in opsd_deltas):
                            mt_opsd_active += 1
                        if credit.get("opsd_mean_log_ratio") is not None:
                            mt_opsd_ratios.append(float(credit["opsd_mean_log_ratio"]))
                        assigned_credit = True
                    if anchor_sample is not None:
                        record["multiturn_anchor_sample"] = anchor_sample
                        assigned_credit = True
                        nonzero_credit = True
                    if assigned_credit:
                        record["multiturn_failed_turn_index"] = k
                        multiturn_opsd_turns += 1
                    if nonzero_credit:
                        sig["zero_advantage_group"] = False
                if mt_opsd_scored > 0:
                    sig["opsd_scored_rollouts"] = sig.get("opsd_scored_rollouts", 0) + mt_opsd_scored
                    sig["opsd_active_rollouts"] = sig.get("opsd_active_rollouts", 0) + mt_opsd_active
                    if mt_opsd_ratios:
                        sig["opsd_mean_log_ratio"] = statistics.fmean(mt_opsd_ratios)
            if (not is_likelihood_group) and handover_opsd_enabled:
                remaining_gold, gold_pre_trace = _extract_post_handover_gold(row)
                teacher_scorer = adapter.reference_client if config.get("opsd_teacher") == "reference" else None
                ho_scored = 0
                ho_active = 0
                ho_ratios: list[float] = []
                for index, record in enumerate(group_records):
                    if record["grade"].get("success"):
                        continue
                    ho_events = record.get("handover_events") or []
                    samples = record.get("samples") or []
                    if not ho_events or not samples or not remaining_gold:
                        continue
                    last_ev = ho_events[-1]
                    h_idx = int(last_ev["sample_index"])
                    if not (0 <= h_idx < len(samples)):
                        continue
                    h_sample = samples[h_idx]
                    if h_sample.get("provenance_error"):
                        continue
                    pre_msgs = last_ev.get("pre_handover_messages") or []
                    pre_prefix = pre_msgs[:-1] if (pre_msgs and pre_msgs[-1].get("role") == "assistant") else pre_msgs
                    if not pre_prefix:
                        continue
                    ho_kwargs: dict[str, Any] = {
                        "opsd_coef": float(config.get("opsd_coef", 0.0)),
                        "opsd_clip": float(config.get("opsd_clip", 5.0)),
                        "teacher_scorer": teacher_scorer,
                        "full_trace_text": gold_pre_trace,
                    }
                    if bool(config.get("opsd_center_deltas", False)) and _accepts_kwarg(adapter.score_handover_opsd, "opsd_center_deltas"):
                        ho_kwargs["opsd_center_deltas"] = True
                    ho_credit = adapter.score_handover_opsd(
                        h_sample,
                        pre_prefix,
                        remaining_gold,
                        **ho_kwargs,
                    )
                    ho_deltas = ho_credit.get("opsd_token_deltas")
                    if ho_deltas is not None and int(ho_credit.get("opsd_tokens_scored", 0) or 0) > 0:
                        base_adv = float(sig["advantages"][index])
                        h_sample["opsd_token_deltas"] = ho_deltas
                        h_sample["token_advantages"] = [base_adv + float(d) for d in ho_deltas]
                        ho_scored += 1
                        if ho_credit.get("opsd_mean_log_ratio") is not None:
                            ho_ratios.append(float(ho_credit["opsd_mean_log_ratio"]))
                        if any(abs(float(d)) > 1e-12 for d in ho_deltas):
                            ho_active += 1
                            record["has_token_advantages"] = True
                            record["handover_opsd_applied"] = True
                            sig["zero_advantage_group"] = False
                if ho_scored > 0:
                    sig["opsd_scored_rollouts"] = sig.get("opsd_scored_rollouts", 0) + ho_scored
                    sig["opsd_active_rollouts"] = sig.get("opsd_active_rollouts", 0) + ho_active
                    if ho_ratios:
                        sig["opsd_mean_log_ratio"] = statistics.fmean(ho_ratios)
            counters[sig["group_kind"]] += 1
            counters["zero_advantage" if sig["zero_advantage_group"] else "useful"] += 1
            curriculum_results.append(update_curriculum(train_rows, config, state, curriculum_selection, group_records))
            update_task_difficulty(config, state, row["id"], group_records, sig)
        signals = all_signals[0] if prompts_per_step == 1 else {
            "group_kind": "batched",
            "zero_advantage_group": all(s["zero_advantage_group"] for s in all_signals),
            "length_signal": any(s["length_signal"] for s in all_signals),
            "correctness_signal": any(s["correctness_signal"] for s in all_signals),
        }
        write_jsonl(destination, records)
        partial.unlink(missing_ok=True)
        if any(sample.get("provenance_error") for record in records for sample in record["samples"]):
            raise RuntimeError("sampled RL provenance is invalid; saved raw rollout and aborted the entire update")
        nonzero = [
            record for record in records
            if abs(record["advantage"]) > 1e-12
            or abs(record.get("target_advantage", 0.0)) > 1e-12
            or bool(record.get("has_token_advantages"))
            or record.get("multiturn_anchor_sample") is not None
        ]
        update_records = records if config["reference_kl_coef"] else nonzero
        regularization_only = bool(update_records) and not nonzero
        lr = scheduled_learning_rate(config["rl_learning_rate"], step, config["rl_steps"], config)
        pending = None
        if update_records:
            trajectories = [{"samples": record["samples"], "advantage": record["advantage"]}
                            for record in update_records]
            for record in update_records:
                anchor = record.get("multiturn_anchor_sample")
                if anchor is not None:
                    trajectories.append({"samples": [anchor], "advantage": 0.0, "is_anchor": True})
            options = {"loss_fn": config["rl_loss_fn"], "loss_fn_config": config["rl_loss_fn_config"],
                       "learning_rate": lr}
            metrics, pending = _submit_update(adapter, output_dir, state, config, stage="rl", step=step + 1,
                payload={"method": "rl_train", "trajectories": trajectories, "options": options},
                context={"group_context": group_context, "rollout_hash": digest(records),
                         "rollout_path": str(destination.relative_to(output_dir)), "policy": policy,
                         "reference_checkpoint": state.get("sft_sampler_path") if config["reference_kl_coef"] else None},
                call=lambda: adapter.rl_train(trajectories, **options))
            state["rl_optimizer_updates"] = state.get("rl_optimizer_updates", 0) + 1
            if regularization_only:
                state["rl_regularization_only_updates"] = state.get("rl_regularization_only_updates", 0) + 1
        else:
            metrics = {"skipped": True, "reason": "zero correctness and controlled length advantages"}
        state["rl_generated_tokens"] = state.get("rl_generated_tokens", 0) + sum(record["generated_tokens"] for record in records)
        curriculum_result = curriculum_results[-1]
        state.update(rl_steps_completed=step + 1, phase="rl")
        step_summary = summarize_records(records)
        useful_in_step = sum(not s["zero_advantage_group"] for s in all_signals)
        ll_means = [s["mean_target_ll"] for s in all_signals if s.get("mean_target_ll") is not None]
        ll_bests = [s["best_target_ll"] for s in all_signals if s.get("best_target_ll") is not None]
        opsd_enabled = likelihood_mode and config.get("opsd_coef", 0.0) > 0
        opsd_active = sum(s.get("opsd_active_rollouts", 0) for s in all_signals)
        opsd_scored = sum(s.get("opsd_scored_rollouts", 0) for s in all_signals)
        opsd_ratios = [s["opsd_mean_log_ratio"] for s in all_signals if s.get("opsd_mean_log_ratio") is not None]
        opsd_mean_ratio = statistics.fmean(opsd_ratios) if opsd_ratios else None
        multiturn_hybrid = likelihood_mode and rollout_fraction > 0.0
        multiturn_rollout_groups = sum(1 for _, _, _, _, gm in batch_groups if gm == "rollout")
        rollout_group_records = [
            rec for g_idx, (_, _, _, _, gm) in enumerate(batch_groups) if gm == "rollout"
            for rec in records[g_idx * group_size:(g_idx + 1) * group_size]
        ]
        multiturn_rollout_acc = (
            sum(1 for r in rollout_group_records if r["grade"]["success"]) / len(rollout_group_records)
            if rollout_group_records else None
        )
        mean_trace_units = statistics.fmean(s["trace_length_units"] for s in all_signals) if all_signals else 0.0
        mean_eff_scale = statistics.fmean(s["effective_length_scale"] for s in all_signals) if all_signals else float(config["length_scale_tokens"])
        mean_eff_coef = statistics.fmean(s["effective_compression_coefficient"] for s in all_signals) if all_signals else float(coefficient)
        mean_free_budget = statistics.fmean(s["length_free_budget"] for s in all_signals) if all_signals else 0.0
        append_jsonl(output_dir / "metrics.jsonl", {"stage": "rl", "step": step + 1,
                     "update_attempt_id": pending["attempt_id"] if pending else None,
                     "learning_rate": lr,
                     "task_id": batch_groups[0][0]["id"] if prompts_per_step == 1 else [g[0]["id"] for g in batch_groups],
                     "prompts_in_step": prompts_per_step,
                     **step_summary, "metrics": metrics,
                     **({"mean_target_ll": statistics.fmean(ll_means), "best_target_ll": statistics.fmean(ll_bests)}
                        if likelihood_mode and ll_means else {}),
                     **({"opsd_active_rollouts": opsd_active, "opsd_scored_rollouts": opsd_scored,
                         "opsd_mean_log_ratio": opsd_mean_ratio}
                        if opsd_enabled else {}),
                     **({"multiturn_rollout_groups": multiturn_rollout_groups,
                         "multiturn_rollout_acc": multiturn_rollout_acc,
                         "multiturn_opsd_turns": multiturn_opsd_turns}
                        if multiturn_hybrid else {}),
                     "group_kind": signals["group_kind"], "zero_advantage_group": signals["zero_advantage_group"],
                     "compression_coefficient": coefficient,
                     "effective_compression_coefficient": mean_eff_coef,
                     "effective_length_scale": mean_eff_scale,
                     "length_free_budget": mean_free_budget,
                     "trace_length_units": mean_trace_units,
                     "length_signal": signals["length_signal"],
                     "correctness_signal": signals["correctness_signal"], "curriculum": curriculum_result,
                     "regularization_only_update": regularization_only,
                     "group_counts": dict(counters), "optimizer_updates": state.get("rl_optimizer_updates", 0),
                     "useful_groups_per_thousand_tokens": 1000 * counters["useful"] / state["rl_generated_tokens"]
                     if state["rl_generated_tokens"] else None})
        step_acc = step_summary["complete_execution_accuracy"] or 0.0
        step_tok = step_summary["mean_generated_tokens"] or 0.0
        status_label = "updated" if pending else "skipped"
        if likelihood_mode:
            ll_str = f"{statistics.fmean(ll_means):.2f}" if ll_means else "n/a"
            best_str = f"{statistics.fmean(ll_bests):.2f}" if ll_bests else "n/a"
            opsd_str = ""
            if opsd_enabled:
                ratio_str = f"{opsd_mean_ratio:+.3f}" if opsd_mean_ratio is not None else "n/a"
                opsd_str = f" opsd={opsd_active}/{opsd_scored}({ratio_str})"
            mt_str = ""
            if multiturn_hybrid:
                mt_acc_str = f"{multiturn_rollout_acc:.1%}" if multiturn_rollout_acc is not None else "n/a"
                opsd_turns_str = f",opsd_turns={multiturn_opsd_turns}" if config.get("multiturn_opsd_on_failure") else ""
                mt_str = f" multiturn={multiturn_rollout_groups}/{len(batch_groups)}({mt_acc_str}{opsd_turns_str})"
            print(f"rl step {step + 1}/{config['rl_steps']}: lr={lr:.2e} "
                  f"mean_ll={ll_str} best_ll={best_str} term={step_acc:.1%} "
                  f"mean_tok={step_tok:.0f} useful={useful_in_step}/{len(all_signals)} "
                  f"coef={coefficient:.3f}{opsd_str}{mt_str} {status_label} ({time.monotonic() - step_started:.1f}s)",
                  file=sys.stderr, flush=True)
        else:
            print(f"rl step {step + 1}/{config['rl_steps']}: lr={lr:.2e} "
                  f"acc={step_acc:.1%} ({step_summary['successes']}/{step_summary['executions']}) "
                  f"mean_tok={step_tok:.0f} useful={useful_in_step}/{len(all_signals)} "
                  f"coef={coefficient:.3f} {status_label} ({time.monotonic() - step_started:.1f}s)",
                  file=sys.stderr, flush=True)
        validate = bool(config["validation_every"] and (step + 1) % config["validation_every"] == 0)
        published = (step + 1) % config["checkpoint_every"] == 0 or validate
        name = f"rl-{step + 1:06d}"
        if pending:
            _commit_update(adapter, output_dir, state, rng, pending, published=published,
                           validation_pending=validate, config=config)
            if not published and not config.get("checkpoint_every_update", True):
                adapter.refresh_sampler()
                ephemeral_sampler_active = True
            else:
                ephemeral_sampler_active = False
        elif published:
            save_checkpoint(adapter, output_dir, state, rng, name, validation_pending=validate)
            ephemeral_sampler_active = False
        else:
            save_state(output_dir, state, rng)
        if validate:
            maybe_validate_checkpoint(bridge, adapter, rows, config, output_dir, state, rng, name)
            ephemeral_sampler_active = False
    state["phase"] = "rl_done"
    name = f"rl-final-{state['rl_steps_completed']:06d}"
    save_checkpoint(adapter, output_dir, state, rng, name, validation_pending=True)
    maybe_validate_checkpoint(bridge, adapter, rows, config, output_dir, state, rng, name, force=True)



def make_report(output_dir: Path, config: dict | None = None) -> dict:
    config = config or json.loads((output_dir / "config.json").read_text())
    stages: dict[str, list[dict]] = {}
    validation_stages: dict[str, list[dict]] = {}
    for split, destination in (("test", stages), ("validation", validation_stages)):
        for path in sorted((output_dir / "evaluations").glob(f"*-{split}.jsonl")):
            destination[path.name.removesuffix(f"-{split}.jsonl")] = read_jsonl(path)
    report: dict[str, Any] = {"schema": "tinker-js-report-v1", "model": config["model"],
        "backend": "tinker", "generated_token_scope": "All sampled token IDs, including reasoning, protocol formatting and stop tokens",
        "test_used_for": "fixed final comparisons after validation selection; never gradient updates or checkpoint selection",
        "stages": {name: summarize_records(rows) for name, rows in stages.items()},
        "validation_stages": {name: summarize_records(rows) for name, rows in validation_stages.items()},
        "evaluation_unit": "Single attempt; repetitions are separate attempts and all sampled tokens count",
        "diagnostic_only": config.get("diagnostic_only", False),
        "paired": {}, "acceptance_criteria": {key: config[key] for key in
            ("accuracy_tolerance", "min_token_saving", "minimum_evaluation_families", "confidence_level")}}
    manifest_path = output_dir / "dataset-manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        report.update(dataset_hash=manifest["dataset_hash"], split_hash=manifest["split_manifest"]["hash"],
                      implementation_hash=manifest.get("implementation_hash"), git_revision=manifest.get("git_revision"))
    for records in [*stages.values(), *validation_stages.values()]:
        if any(row.get("backend") != "tinker" for row in records):
            raise ValueError("a Tinker performance report cannot contain fixture/mock backend records")
        if any(row.get("configuration_hash") != config_fingerprint(config) for row in records):
            raise ValueError("evaluation configuration differs; use separate run directories")
        if any(row.get("implementation_hash") != report.get("implementation_hash") for row in records):
            raise ValueError("evaluation implementation differs; use separate run directories")
    errors_path = output_dir / "infrastructure-errors.jsonl"
    errors = read_jsonl(errors_path) if errors_path.exists() else []
    report["interrupted_attempts"] = {"attempts": len(errors),
        "received_generated_tokens": sum(record["generated_tokens"] for record in errors),
        "note": "Infrastructure failures abort updates and are excluded from model accuracy; all received sample tokens remain in the audit."}
    report["optimizer_attempts"] = optimizer_update_accounting(output_dir)
    update_backends = report["optimizer_attempts"]["backends"]
    if any(backend != "tinker" for backend in update_backends):
        if stages or validation_stages or "tinker" in update_backends:
            raise ValueError("a Tinker performance report cannot mix fixture optimizer evidence with model evaluations")
        report.update(backend="fixture", model_performance_evidence=False,
                      evidence_kind="infrastructure tests; no model performance evidence")
    for name, records in stages.items():
        if name != "baseline" and "baseline" in stages:
            report["paired"][name] = paired_statistics(stages["baseline"], records, config)
    state_path = output_dir / "state.json"
    if state_path.exists():
        state = json.loads(state_path.read_text())
        report.update(checkpoint={key: state.get(key) for key in ("training_path", "sampler_path")},
                      selected_checkpoint=state.get("selected_checkpoint"),
                      validation_candidates=state.get("validation_candidates", []),
                      compression_gate_open=state.get("compression_gate_open", False),
                      rollback_events=state.get("rollback_events", []),
                      curriculum=state.get("curriculum"), curriculum_transitions=state.get("curriculum_transitions", []),
                      dataset_hash=state.get("dataset_hash"), split_hash=state.get("split_hash"),
                      implementation_hash=state.get("implementation_hash"), git_revision=state.get("git_revision"),
                      training_updates={"sft_batches": state.get("sft_batches_completed", 0),
                                        "rl_optimizer_steps": state.get("rl_optimizer_updates", 0),
                                        "rl_regularization_only_steps": state.get("rl_regularization_only_updates", 0),
                                        "sampled_rl_groups": state.get("rl_steps_completed", 0),
                                        "scope": "Durably recovered execution progress; cumulative optimizer attempts are reported separately"},
                      active_checkpoint_optimizer_lineage=_optimizer_lineage(state),
                      selected_checkpoint_optimizer_lineage=(state.get("selected_checkpoint") or {}).get("optimizer_lineage"),
                      rl_group_counts=state.get("rl_group_counts", {}),
                      rl_generated_tokens=state.get("rl_generated_tokens", 0))
    selections = {}
    for path in sorted((output_dir / "evaluations").glob("selection-*.json")):
        selection = json.loads(path.read_text())
        selections[selection["split"]] = selection
    report["evaluation_selections"] = selections
    atomic_json(output_dir / "report.json", report)
    lines = ["# JavaScript execution training report", "", f"Model: `{config['model']}`", "",
             "All sampled tokens count, including reasoning and formatting. Accuracy requires the complete "
             "return/exception, input mutations, and externally visible behavior to match.", "",
             "| Stage | Attempts | Complete accuracy | Mean tokens | P95 tokens | Failed tokens | Tokens per success |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    order = ["baseline", "sft", "selected", "rl"] + sorted(set(stages) - {"baseline", "sft", "selected", "rl"})
    for name in order:
        if name not in report["stages"]:
            continue
        summary = report["stages"][name]
        accuracy = summary["complete_execution_accuracy"]
        cost = summary["tokens_per_verified_success"]
        lines.append(f"| {name} | {summary['executions']} | {accuracy:.1%} | {summary['mean_generated_tokens']:.1f} | "
                     f"{summary['p95_generated_tokens']:.1f} | {summary['failed_execution_tokens']} | "
                     f"{cost if cost is not None else 'undefined: no successes'} |")
    if not stages:
        lines.extend(["", "No final test evaluation has been recorded. Validation-only results are development evidence."])
    attempts = report["optimizer_attempts"]
    lines.extend(["", f"Optimizer dispatch attempts: {attempts['submission_attempts']}; "
                  f"confirmed optimizer updates: {attempts['confirmed_optimizer_updates']}; "
                  f"unknown outcomes: {attempts['unknown_outcome_attempts']}; "
                  f"confirmed updates without a recovery checkpoint: {attempts['confirmed_without_recovery_checkpoint']}.", "",
                  "These cumulative attempts include work later rolled back and are separate from recovered progress "
                  "and the selected model's update lineage. Dispatch records do not establish server acceptance or billing; "
                  "unknown outcomes may include committed updates. Every confirmed update requires a durable recovery "
                  "checkpoint before another update may run."])
    selected = report.get("selected_checkpoint")
    if selected:
        lines.extend(["", f"Selected on validation: `{selected['stage']}`. "
                      "The selection applies the predeclared accuracy tolerance and minimum cost saving."])
    for name, pair in report["paired"].items():
        lines.extend(["", f"## Baseline versus {name}", "",
                      f"Independent family components: {pair['uncertainty']['independent_components']}. "
                      f"Acceptance status: **{pair['acceptance']['status']}**.", "",
                      "Paired family-bootstrap intervals, both-correct comparisons, full failure costs, and task-level "
                      "identities are retained in `report.json`. Degenerate or small samples do not establish a precise accuracy margin."])
    lines.extend(["", "Held-out source families and evaluation selections are frozen before use. "
                  "Validation drives checkpoint selection; final test results never drive updates.", "",
                  "The JSON report includes per-family/feature/tier failures, token categories, useful-group counts, "
                  "curriculum transitions, checkpoint selection, and infrastructure interruption costs.", ""])
    (output_dir / "report.md").write_text("\n".join(lines))
    return report



def validate_fixtures(bridge: Any, rows: list[dict]) -> dict:
    """Replay supervised targets to check fixtures, explicitly without a model."""
    results = []
    agent_rows = 0
    for row in rows:
        teacher_messages = row["messages"]
        if row.get("metadata", {}).get("importedFrom") == "agent-tool-conversation":
            # Agent examples supervise code selection. Only their attached
            # executor task has an oracle; this does not verify the agent goal.
            teacher_messages = bridge.request("export", task=row["task"])["messages"]
            agent_rows += 1
        started = bridge.request("start", task=row["task"])
        session = started["sessionId"]
        done = False
        grade = {}
        try:
            for message in teacher_messages:
                if message.get("role") != "assistant":
                    continue
                response = bridge.request("step", sessionId=session, action=_step_action(message), generatedTokens=0)
                if response.get("done"):
                    done = True
                    grade = response.get("grade") or bridge.request("grade", sessionId=session, totalGeneratedTokens=0)
                    break
            results.append({"id": row["id"], "valid": bool(done and grade.get("success"))})
        finally:
            bridge.request("close", sessionId=session)
    return {"kind": "offline_fixture_validation", "model_sampled": False, "training_performed": False,
            "scope": "attached_executor_tasks", "agentObjectiveVerified": False,
            "imported_agent_rows": agent_rows,
            "valid": sum(result["valid"] for result in results), "total": len(results),
            "failures": [result["id"] for result in results if not result["valid"]]}


def validate_token_budgets(bridge: Any, adapter: Any, rows: list[dict], config: dict) -> dict:
    """Render actual SFT data and initial rollout prompts without model compute.

    Also verifies that supervised teacher target lengths are compatible with the
    configured rollout generation budgets when enforce_turn_budget is enabled.
    """
    train_examples = 0
    train_tokens = []
    episode_assistant_tokens = []
    single_turn_assistant_tokens = []
    over_turn_budget: list[dict] = []
    over_episode_budget: list[dict] = []
    prompt_tokens = []
    for row in rows:
        try:
            if row["split"] == "train" and config.get("sft_epochs", 1) > 0:
                datums = adapter.render_sft(row["messages"])
                train_examples += len(datums)
                assistant_turns = sum(1 for message in row["messages"] if message.get("role") == "assistant")
                episode_trainable = 0
                for datum in datums:
                    target_data = datum.loss_fn_inputs["target_tokens"]
                    weight_data = datum.loss_fn_inputs["weights"]
                    targets = target_data.data if hasattr(target_data, "data") else list(target_data)
                    weights = weight_data.data if hasattr(weight_data, "data") else list(weight_data)
                    train_tokens.append(len(targets))
                    episode_trainable += sum(1 for w in weights if w > 0)
                episode_assistant_tokens.append(episode_trainable)
                if episode_trainable > config["max_generated_tokens"]:
                    over_episode_budget.append({"id": row["id"], "tokens": episode_trainable,
                                                "limit": config["max_generated_tokens"]})
                if assistant_turns == 1:
                    single_turn_assistant_tokens.append(episode_trainable)
                    if episode_trainable > config["max_tokens"]:
                        over_turn_budget.append({"id": row["id"], "tokens": episode_trainable,
                                                 "limit": config["max_tokens"]})
            if row.get("messages"):
                prefix = []
                for msg in row["messages"]:
                    if msg.get("role") == "assistant":
                        break
                    prefix.append(msg)
                checked = adapter.validate_prompt(prompt_messages(prefix, config), max_tokens=config["max_tokens"])
                prompt_tokens.append(checked["prompt_tokens"])
            else:
                started = bridge.request("start", task=row["task"])
                try:
                    checked = adapter.validate_prompt(prompt_messages(started["messages"], config), max_tokens=config["max_tokens"])
                    prompt_tokens.append(checked["prompt_tokens"])
                finally:
                    bridge.request("close", sessionId=started["sessionId"])
        except Exception as error:
            raise ValueError(f"token preflight for task {row['id']}: {error}") from error
    if config.get("enforce_turn_budget", False) and (over_turn_budget or over_episode_budget):
        detail = over_turn_budget[:3] or over_episode_budget[:3]
        raise ValueError(
            f"SFT teacher trace exceeds rollout generation budget ({len(over_turn_budget)} turns > "
            f"max_tokens={config['max_tokens']}, {len(over_episode_budget)} episodes > "
            f"max_generated_tokens={config['max_generated_tokens']}): {detail}"
        )
    return {"training_datums": train_examples, "max_training_tokens": max(train_tokens, default=0),
            "max_episode_assistant_tokens": max(episode_assistant_tokens, default=0),
            "max_single_turn_assistant_tokens": max(single_turn_assistant_tokens, default=0),
            "turns_exceeding_max_tokens": len(over_turn_budget),
            "episodes_exceeding_max_generated_tokens": len(over_episode_budget),
            "initial_prompts": len(prompt_tokens), "max_initial_prompt_tokens": max(prompt_tokens, default=0),
            "reserved_output_tokens": config["max_tokens"], "max_generated_tokens": config["max_generated_tokens"],
            "context_limit": config["max_context_tokens"], "model_sampled": False}


def _backend(config: dict) -> Any:
    from .adapter import TinkerAdapter
    return TinkerAdapter(config)


def final_test(bridge: Any, adapter: Any, rows: list[dict], config: dict, output_dir: Path,
               state: dict, rng: random.Random) -> None:
    selected = state.get("selected_checkpoint")
    if selected is None:
        raise ValueError("final test requires a checkpoint selected on validation")
    identity = digest(selected)
    if state.get("final_selection_hash") not in (None, identity):
        raise ValueError("checkpoint selection changed after final test was unsealed")
    state["final_selection_hash"] = identity
    comparisons = {"baseline": None, "selected": selected["sampler_path"]}
    if state.get("sft_sampler_path"):
        comparisons["sft"] = state["sft_sampler_path"]
    if state.get("final_stage_checkpoints") not in (None, comparisons):
        raise ValueError("final comparison checkpoints changed after test was unsealed")
    state["final_stage_checkpoints"] = comparisons
    save_state(output_dir, state, rng)
    for stage, checkpoint in comparisons.items():
        marker = f"{stage}-test"
        if marker in state["evaluations"]:
            continue
        adapter.create_sampling_client(checkpoint=checkpoint)
        evaluate(bridge, adapter, rows, config, output_dir, stage, "test", resume=True, checkpoint=checkpoint)
        state["evaluations"].append(marker)
        save_state(output_dir, state, rng)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("check", "export", "evaluate", "rollout", "sft", "rl", "report", "run"))
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output-dir")
    parser.add_argument("--dataset")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--refresh-export", action="store_true", help="Regenerate a frozen corpus before any checkpoint exists")
    parser.add_argument("--checkpoint", help="Sampler checkpoint for evaluate/rollout; training state for sft/rl")
    parser.add_argument("--split", choices=("train", "validation", "test"))
    parser.add_argument("--stage", default="baseline")
    parser.add_argument("--rollout-concurrency", type=int, help="Concurrent rollout threads for eval and RL")
    parser.add_argument("--live", action="store_true", help="For check: query service capabilities without model compute")
    parser.add_argument("--skip-sdk", action="store_true", help="For check: validate CPU fixtures without installing the SDK")
    args = parser.parse_args(argv)
    try:
        repo = args.repo.resolve()
        config_path = args.config
        if config_path is not None and not config_path.is_absolute():
            config_path = repo / config_path
        config = load_config(config_path, {
            "output_dir": args.output_dir,
            "dataset": args.dataset,
            "rollout_concurrency": args.rollout_concurrency,
        })
        if isinstance(config["evaluation_manifest"], str):
            selection_path = Path(config["evaluation_manifest"])
            if not selection_path.is_absolute():
                config["evaluation_manifest"] = str(repo / selection_path)
        output_dir = Path(config["output_dir"])
        if not output_dir.is_absolute():
            output_dir = repo / output_dir
        if args.command == "report":
            print(json_text(make_report(output_dir, config if args.config else None)))
            return 0
        with Bridge(repo, config["bridge_timeout_seconds"]) as bridge:
            rows, manifest = export_dataset(repo, config, output_dir, bridge, refresh=args.refresh_export)
            if args.command == "export":
                atomic_json(output_dir / "config.json", config)
                print(json_text(manifest))
                return 0
            if args.command == "check":
                result = {"api_key_present": bool(os.environ.get("TINKER_API_KEY")),
                          "dataset": manifest, "fixtures": validate_fixtures(bridge, rows)}
                if not args.skip_sdk:
                    try:
                        checked_adapter = _backend(config)
                        result["sdk"] = checked_adapter.check(remote=args.live)
                        result["token_budgets"] = validate_token_budgets(bridge, checked_adapter, rows, config)
                    except Exception as error:
                        result["sdk"] = {"error": str(error), "ready": False}
                sdk_ready = not args.skip_sdk and "error" not in result["sdk"]
                result["local_setup_ready"] = sdk_ready and not result["fixtures"]["failures"]
                result["credentials_status"] = "verified" if sdk_ready and args.live else "unverified"
                result["ready_for_live_training"] = result["local_setup_ready"] and args.live
                atomic_json(output_dir / "check.json", result)
                print(json_text(result))
                return 1 if result["fixtures"]["failures"] or (not args.skip_sdk and "error" in result["sdk"]) else 0
            adapter = _backend(config)
            if args.command in ("evaluate", "rollout"):
                if args.command == "evaluate" and args.checkpoint and args.stage == "baseline":
                    raise ValueError("a trained checkpoint cannot be labeled baseline; pass --stage sft, rl, or a distinct name")
                adapter.create_sampling_client(checkpoint=args.checkpoint)
                split = args.split or ("train" if args.command == "rollout" else "validation")
                stage = "rollout" if args.command == "rollout" else args.stage
                print(json_text(evaluate(bridge, adapter, rows, config, output_dir, stage, split,
                                        resume=args.resume, checkpoint=args.checkpoint)))
                atomic_json(output_dir / "config.json", config)
                return 0
            state, rng = load_state(output_dir, config, manifest, args.resume)
            token_check = validate_token_budgets(bridge, adapter, rows, config)
            atomic_json(output_dir / "token-budgets.json", token_check)
            if args.checkpoint:
                if state.get("training_path") and state["training_path"] != args.checkpoint:
                    raise ValueError("explicit checkpoint disagrees with resumed optimizer state")
                if not state.get("training_path"):
                    state["optimizer_lineage"] = _optimizer_lineage({"training_path": args.checkpoint})
                state["training_path"] = args.checkpoint
            atomic_json(output_dir / "config.json", config)
            if args.command == "run":
                resume_validation(bridge, adapter, rows, config, output_dir, state, rng)
                if not config.get("skip_baseline_eval") and "baseline-validation" not in state["evaluations"]:
                    record_validation(bridge, adapter, rows, config, output_dir, state, rng, "baseline", None, None)
                    state["evaluations"].append("baseline-validation")
                    save_state(output_dir, state, rng)
                training_ready = False
                if config["sft_epochs"] > 0 and state["phase"] not in ("rl", "rl_done"):
                    train_sft(bridge, adapter, rows, config, output_dir, state, rng)
                if state["phase"] != "rl_done":
                    train_rl(bridge, adapter, rows, config, output_dir, state, rng, training_ready)
                if config["final_test"]:
                    final_test(bridge, adapter, rows, config, output_dir, state, rng)
                print(json_text(make_report(output_dir, config)))
            elif args.command == "sft":
                train_sft(bridge, adapter, rows, config, output_dir, state, rng)
                print(json_text({"training_path": state["training_path"], "sampler_path": state["sampler_path"]}))
            elif args.command == "rl":
                train_rl(bridge, adapter, rows, config, output_dir, state, rng)
                print(json_text({"training_path": state["training_path"], "sampler_path": state["sampler_path"]}))
        return 0
    except Exception as error:
        print(f"tinker-js: {type(error).__name__}: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

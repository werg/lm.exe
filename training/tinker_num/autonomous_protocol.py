"""Autonomous Mixed Text + Continuous-Float Protocol (`<|num_readout ...|>`).

Enables `lm.exe` to autonomously interleave standard text/code/tool reasoning with exact
continuous float vectors emitted via our Log-Odds Cancellation Head (`log_odds_head.py`):

  1. During normal autoregressive generation, when the model wants to emit a continuous
     vector (e.g., 3D pose, 32-Gaussian 3D scene, QP solution, residual refinement Δx,
     ML weights, or LoRA weight-space patch), it outputs a self-describing trigger tag:
         <|num_readout kind="3d_pose" dim="16" slots="1"|>
  2. The runtime (`AutonomousNumController`) halts on `NUM_READOUT_STOP = "|>"` (or detects
     the completed trigger), appends `slots` deterministic `<|unused_*|>` marker tokens
     (`spec.slot_marker_ids()`), and runs ONE `readout_single_prefill()` call to extract
     the exact `dim` continuous floats via log-odds cancellation (`<= 5e-6` parity).
  3. The controller dispatches the continuous float vector to the registered native handler
     (solver / renderer / verifier / weight-space patcher) and appends the structured
     observation (plus optional rendered `PIL.Image`!) back to the conversation for the
     next reasoning turn (e.g. iterative residual refinement or visual-feedback refinement).

Also provides `build_autonomous_sft_example()` so Stage 17 unified SFT trains the model
to emit the trigger tag AND aligns the continuous readout slots on the exact same trajectory!
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
import re
from typing import Any, Callable

from PIL import Image
import torch

from .log_odds_head import (
    DEFAULT_FLOATS_PER_SLOT,
    LogOddsReadoutSpec,
    readout_single_prefill,
)


NUM_READOUT_TAG_RE = re.compile(
    r'<\|num_readout\s+kind="(?P<kind>[a-zA-Z0-9_\-\.]+)"\s+dim="(?P<dim>\d+)"(?:\s+slots="(?P<slots>\d+)")?\s*\|>'
)


@dataclass(frozen=True)
class NumReadoutTrigger:
    kind: str
    dim: int
    slots: int
    raw_tag: str
    prefix_text: str

    def to_readout_spec(
        self,
        *,
        candidate_pool: tuple[int, ...] | None = None,
        shared_candidate_ids: bool = False,
        logit_scale: float = 1.0,
    ) -> LogOddsReadoutSpec:
        return LogOddsReadoutSpec(
            num_slots=self.slots,
            floats_per_slot=DEFAULT_FLOATS_PER_SLOT,
            output_dim=self.dim,
            candidate_pool=candidate_pool,
            shared_candidate_ids=bool(shared_candidate_ids),
            logit_scale=float(logit_scale),
        )


def format_num_readout_trigger(kind: str, dim: int, slots: int | None = None) -> str:
    """Format the canonical autonomous trigger tag emitted by the model."""
    n_slots = slots if slots is not None else max(1, math.ceil(dim / DEFAULT_FLOATS_PER_SLOT))
    return f'<|num_readout kind="{kind}" dim="{dim}" slots="{n_slots}"|>'


def parse_num_readout_trigger(text: str) -> NumReadoutTrigger | None:
    """Detect and parse an autonomous `<|num_readout ...|>` trigger in generated text."""
    m = NUM_READOUT_TAG_RE.search(text)
    if not m:
        return None
    kind = m.group("kind")
    dim = int(m.group("dim"))
    slots_s = m.group("slots")
    slots = int(slots_s) if slots_s else max(1, math.ceil(dim / DEFAULT_FLOATS_PER_SLOT))
    if dim < 1 or slots < 1 or dim > slots * DEFAULT_FLOATS_PER_SLOT:
        return None
    return NumReadoutTrigger(
        kind=kind,
        dim=dim,
        slots=slots,
        raw_tag=m.group(0),
        prefix_text=text[: m.end()],
    )


@dataclass
class NumToolObservation:
    """Result returned by a continuous-vector handler after reading out `z_vec`."""

    ok: bool
    summary: dict[str, Any]
    image: Image.Image | None = None

    def to_user_message(self) -> dict[str, Any]:
        txt = f"[num_readout_result]\n{json.dumps(self.summary, sort_keys=True)}"
        if self.image is not None:
            return {
                "role": "user",
                "content": [
                    {"type": "image", "image": self.image},
                    {"type": "text", "text": txt},
                ],
            }
        return {"role": "user", "content": txt}


HandlerFn = Callable[[torch.Tensor, NumReadoutTrigger], NumToolObservation]


@dataclass
class AutonomousNumController:
    """Runtime controller executing autonomous text <-> continuous-float turns on Tinker."""

    handlers: dict[str, HandlerFn] = field(default_factory=dict)
    candidate_pool: tuple[int, ...] | None = None
    shared_candidate_ids: bool = False
    logit_scale: float = 1.0
    max_readout_turns: int = 4

    def register(self, kind: str, fn: HandlerFn) -> None:
        self.handlers[kind] = fn

    def step_from_generated_text(
        self,
        *,
        messages: list[dict[str, Any]],
        generated_text: str,
        renderer: Any | None = None,
        sampling_client: Any | None = None,
        mock_vector_fn: Callable[[NumReadoutTrigger], torch.Tensor] | None = None,
        effort: float = 0.0,
    ) -> tuple[bool, NumReadoutTrigger | None, torch.Tensor | None, NumToolObservation | None]:
        """Inspect generated assistant text; if it emitted `<|num_readout ...|>`, read out the
        continuous float vector (via live `readout_single_prefill` or `mock_vector_fn`) and
        execute the registered handler.
        """
        trig = parse_num_readout_trigger(generated_text)
        if trig is None:
            return False, None, None, None
        spec = trig.to_readout_spec(
            candidate_pool=self.candidate_pool,
            shared_candidate_ids=self.shared_candidate_ids,
            logit_scale=self.logit_scale,
        )

        if mock_vector_fn is not None:
            z_vec = mock_vector_fn(trig).to(dtype=torch.float32)[: spec.effective_dim]
        else:
            if renderer is None or sampling_client is None:
                raise ValueError("Live readout requires both `renderer` and `sampling_client`")
            from tinker import types

            # Render conversation including assistant's prefix up to the trigger tag, then append M markers!
            convo = list(messages) + [{"role": "assistant", "content": trig.prefix_text}]
            # Build ModelInput from prompt + assistant prefix tokens without closing the assistant turn
            base_mi = renderer.build_generation_prompt(messages, effort=effort)
            pref_toks = renderer.tokenizer.encode(trig.prefix_text, add_special_tokens=False)
            marker_ids = spec.slot_marker_ids()
            chunks = list(base_mi.chunks)
            chunks.append(types.EncodedTextChunk(tokens=list(pref_toks) + list(marker_ids)))
            full_mi = types.ModelInput(chunks=chunks)
            start_pos = int(base_mi.length) + len(pref_toks)
            positions = [start_pos + i for i in range(spec.num_slots)]
            z_vec = readout_single_prefill(sampling_client, full_mi, positions, spec)

        handler = self.handlers.get(trig.kind)
        if handler is None:
            obs = NumToolObservation(ok=False, summary={"error": f"unregistered_kind:{trig.kind}"})
        else:
            obs = handler(z_vec, trig)
        return True, trig, z_vec, obs


def build_autonomous_sft_messages(
    *,
    user_prompt: str,
    thinking_trace: str,
    kind: str,
    dim: int,
    slots: int | None = None,
    system_prompt: str | None = None,
    images: list[Image.Image] | None = None,
) -> list[dict[str, Any]]:
    """Build an SFT conversation teaching the model to reason and emit `<|num_readout ...|>`."""
    trig_tag = format_num_readout_trigger(kind, dim, slots)
    msgs: list[dict[str, Any]] = []
    if system_prompt:
        msgs.append({"role": "system", "content": system_prompt})
    if images:
        u_content: Any = [{"type": "image", "image": im} for im in images] + [
            {"type": "text", "text": user_prompt}
        ]
    else:
        u_content = user_prompt
    msgs.append({"role": "user", "content": u_content})
    msgs.append({
        "role": "assistant",
        "content": [
            {"type": "thinking", "thinking": thinking_trace},
            {"type": "text", "text": trig_tag},
        ],
    })
    return msgs

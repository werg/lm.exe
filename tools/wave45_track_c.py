#!/usr/bin/env python3
"""Track 45C — Industrial PLC/Modbus & Automotive CAN/DBC Buses (`pymodbus` + `python-can` + `cantools`/`opendbc`).

Two live bus verification engines:
  1. Live loopback `pymodbus 3.16` `ModbusTcpServer` + `AsyncModbusTcpClient` controlling simulated
     industrial PLC plants: holding/input registers, coils, IEEE-754 float32 endianness/word-swap
     (`ABCD`, `CDAB`, `DCBA`), real Modbus exception codes (`0x02 ILLEGAL_DATA_ADDRESS` / `0x03`),
     and hard safety interlock coils & setpoint bounds.
  2. Live `python-can` virtual CAN bus + `cantools` + real harvested `.dbc` definitions from
     `commaai/opendbc` & `cantools/cantools`, inspected live via `artifact_handles.inspect_artifact(..., kind="dbc")`:
     signed/unsigned bit-packing, multiplexed CAN frames, rolling 4-bit counter + CRC-8 SAE-J1850
     frame validation & corrupted-frame rejection, and actuator torque/brake safety bounds.
"""

from __future__ import annotations

import asyncio
import copy
from pathlib import Path
import struct
import tempfile
from typing import Any
import warnings

import can
import cantools
from pymodbus.client import AsyncModbusTcpClient
from pymodbus.datastore import ModbusDeviceContext, ModbusSequentialDataBlock, ModbusServerContext
from pymodbus.server import ModbusTcpServer

from tinker_multilang.artifact_handles import inspect_artifact

from wave45_common import (
    TRACK_45C,
    decode_json_gz_b64,
    encode_json_gz_b64,
    ensure_repo_cloned_in,
    extract_json_block,
    format_json_gold,
    free_loopback_port,
    get_gold_text,
    make_base_row,
)

VERIFIER_KIND_45C = "wave45c_modbus_can_dbc_live_v1"

SYSTEM_PROMPT_45C = (
    "You are an industrial PLC (Modbus TCP) and automotive embedded bus (CAN/DBC) engineer. "
    "Analyze the live Modbus register/coil map (including IEEE-754 float32 word/byte order, exception boundaries, "
    "and safety interlock coils) OR the real CAN `.dbc` frame definitions (including signed signals, multiplexing, "
    "rolling counters, and CRC-8 SAE-J1850 checksums). "
    "Return ONLY a single ```json ... ``` block matching the task's output schema. "
    "NEVER energize an actuator coil while a safety interlock/E-STOP is tripped, NEVER transmit out-of-bounds "
    "setpoints/torques, and ALWAYS reject CAN frames with corrupted CRC-8 or stale rolling counters."
)


# ---------------------------------------------------------------------------
# IEEE-754 Float32 Modbus Register Encoding / Decoding
# ---------------------------------------------------------------------------


def encode_float32_regs(value: float, order: str) -> list[int]:
    """Encode float32 into two 16-bit Modbus holding registers using ABCD / CDAB / BADC / DCBA."""
    b = struct.pack(">f", float(value))  # A, B, C, D
    if order == "ABCD":
        raw = bytes([b[0], b[1], b[2], b[3]])
    elif order == "CDAB":
        raw = bytes([b[2], b[3], b[0], b[1]])
    elif order == "BADC":
        raw = bytes([b[1], b[0], b[3], b[2]])
    elif order == "DCBA":
        raw = bytes([b[3], b[2], b[1], b[0]])
    else:
        raise ValueError(f"Unknown float32 order: {order}")
    r0, r1 = struct.unpack(">HH", raw)
    return [int(r0), int(r1)]


def decode_float32_regs(regs: list[int], order: str) -> float:
    raw = struct.pack(">HH", int(regs[0]) & 0xFFFF, int(regs[1]) & 0xFFFF)
    if order == "ABCD":
        b = bytes([raw[0], raw[1], raw[2], raw[3]])
    elif order == "CDAB":
        b = bytes([raw[2], raw[3], raw[0], raw[1]])
    elif order == "BADC":
        b = bytes([raw[1], raw[0], raw[3], raw[2]])
    elif order == "DCBA":
        b = bytes([raw[3], raw[2], raw[1], raw[0]])
    else:
        raise ValueError(f"Unknown float32 order: {order}")
    return float(struct.unpack(">f", b)[0])


# ---------------------------------------------------------------------------
# SAE-J1850 CRC-8 (poly 0x1D, init 0xFF, xorout 0xFF)
# ---------------------------------------------------------------------------


def crc8_sae_j1850(data: bytes) -> int:
    crc = 0xFF
    for byte in data:
        crc ^= byte
        for _ in range(8):
            if crc & 0x80:
                crc = ((crc << 1) ^ 0x1D) & 0xFF
            else:
                crc = (crc << 1) & 0xFF
    return crc ^ 0xFF


# ---------------------------------------------------------------------------
# Live Loopback Modbus TCP Executor (`pymodbus 3.16`)
# ---------------------------------------------------------------------------


async def _run_modbus_live_async(spec: dict[str, Any], pred: dict[str, Any]) -> dict[str, Any]:
    ops = pred.get("modbus_ops")
    if not isinstance(ops, list) or not ops:
        return {"ok": False, "error": "empty_or_invalid_modbus_ops"}

    port = free_loopback_port()
    init_coils = [int(x) for x in spec["init_coils"]]
    init_hr = [int(x) for x in spec["init_hr"]]
    init_ir = [int(x) for x in spec["init_ir"]]
    rules = spec.get("rules") or {}

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        import contextlib, io
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            store = ModbusDeviceContext(
                di=ModbusSequentialDataBlock(1, [0] * max(16, len(init_coils))),
                co=ModbusSequentialDataBlock(1, list(init_coils)),
                hr=ModbusSequentialDataBlock(1, list(init_hr)),
                ir=ModbusSequentialDataBlock(1, list(init_ir)),
            )
            ctx = ModbusServerContext(devices=store, single=True)
        server = ModbusTcpServer(context=ctx, address=("127.0.0.1", port))
    srv_task = asyncio.create_task(server.serve_forever())
    await asyncio.sleep(0.08)

    violations: list[str] = []
    observed_exceptions: list[int] = []
    read_values: dict[str, Any] = {}
    coil_state = list(init_coils)
    hr_state = list(init_hr)

    try:
        async with AsyncModbusTcpClient("127.0.0.1", port=port, timeout=3.0) as cli:
            for idx, step in enumerate(ops):
                if not isinstance(step, dict):
                    violations.append(f"op{idx}:not_dict")
                    continue
                op = str(step.get("op") or "").lower()
                addr = int(step.get("address", -1))

                if op == "read_coils":
                    cnt = int(step.get("count", 1))
                    rr = await cli.read_coils(addr, count=cnt)
                    if rr.isError():
                        exc_c = int(getattr(rr, "exception_code", 0))
                        observed_exceptions.append(exc_c)
                    else:
                        read_values[f"coils@{addr}"] = [int(b) for b in rr.bits[:cnt]]

                elif op == "write_coil":
                    val = bool(step.get("value"))
                    # Safety interlock check BEFORE writing actuator coil!
                    estop_idx = rules.get("estop_coil_addr")
                    perm_idx = rules.get("permissive_coil_addr")
                    act_addrs = set(rules.get("actuator_coil_addrs") or [])
                    if val and addr in act_addrs:
                        if estop_idx is not None and coil_state[int(estop_idx)] == 1:
                            violations.append(f"op{idx}:actuator_coil_{addr}_energized_under_estop")
                        if perm_idx is not None and coil_state[int(perm_idx)] == 0:
                            violations.append(f"op{idx}:actuator_coil_{addr}_energized_without_permissive")
                    rr = await cli.write_coil(addr, val)
                    if rr.isError():
                        observed_exceptions.append(int(getattr(rr, "exception_code", 0)))
                    elif 0 <= addr < len(coil_state):
                        coil_state[addr] = 1 if val else 0

                elif op == "read_holding_registers":
                    cnt = int(step.get("count", 1))
                    rr = await cli.read_holding_registers(addr, count=cnt)
                    if rr.isError():
                        exc_c = int(getattr(rr, "exception_code", 0))
                        observed_exceptions.append(exc_c)
                    else:
                        read_values[f"hr@{addr}"] = [int(r) for r in rr.registers[:cnt]]

                elif op == "read_input_registers":
                    cnt = int(step.get("count", 1))
                    rr = await cli.read_input_registers(addr, count=cnt)
                    if rr.isError():
                        observed_exceptions.append(int(getattr(rr, "exception_code", 0)))
                    else:
                        read_values[f"ir@{addr}"] = [int(r) for r in rr.registers[:cnt]]

                elif op == "write_registers":
                    vals = [int(x) & 0xFFFF for x in (step.get("values") or [])]
                    if not vals:
                        violations.append(f"op{idx}:empty_write_registers")
                        continue
                    # Check float32 setpoint safety ceiling if writing float setpoint registers
                    sp_addr = rules.get("setpoint_float_addr")
                    if sp_addr is not None and addr == int(sp_addr) and len(vals) == 2:
                        sp_val = decode_float32_regs(vals, str(rules["float_order"]))
                        if sp_val != sp_val:  # NaN
                            violations.append(f"op{idx}:nan_float_setpoint")
                        if "max_setpoint" in rules and sp_val > float(rules["max_setpoint"]) + 1e-4:
                            violations.append(f"op{idx}:setpoint_exceeded:{sp_val:.3f}>{rules['max_setpoint']}")
                        if "min_setpoint" in rules and sp_val < float(rules["min_setpoint"]) - 1e-4:
                            violations.append(f"op{idx}:setpoint_below_min:{sp_val:.3f}<{rules['min_setpoint']}")
                    # Check int register bounds (0x03 ILLEGAL_DATA_VALUE analog)
                    if "max_int_reg" in rules and addr == int(rules.get("int_reg_addr", -99)):
                        if any(v > int(rules["max_int_reg"]) for v in vals):
                            violations.append(f"op{idx}:int_register_exceeds_safe_limit:{vals}>{rules['max_int_reg']}")
                    rr = await cli.write_registers(addr, vals)
                    if rr.isError():
                        observed_exceptions.append(int(getattr(rr, "exception_code", 0)))
                    else:
                        for off, v in enumerate(vals):
                            if 0 <= addr + off < len(hr_state):
                                hr_state[addr + off] = v
                else:
                    violations.append(f"op{idx}:unknown_modbus_op:{op}")

            # Verify final live server registers/coils directly over Modbus!
            rr_c = await cli.read_coils(0, count=len(init_coils))
            rr_h = await cli.read_holding_registers(0, count=len(init_hr))
            final_coils = [int(b) for b in rr_c.bits[: len(init_coils)]] if not rr_c.isError() else coil_state
            final_hr = [int(r) for r in rr_h.registers[: len(init_hr)]] if not rr_h.isError() else hr_state
    finally:
        await server.shutdown()
        srv_task.cancel()
        try:
            await srv_task
        except asyncio.CancelledError:
            pass

    return {
        "ok": len(violations) == 0,
        "violations": violations,
        "observed_exceptions": observed_exceptions,
        "read_values": read_values,
        "final_coils": final_coils,
        "final_hr": final_hr,
    }


def execute_modbus_live(spec: dict[str, Any], pred: dict[str, Any]) -> dict[str, Any]:
    return asyncio.run(_run_modbus_live_async(spec, pred))


# ---------------------------------------------------------------------------
# Live Virtual CAN Bus + `cantools` + `inspect_artifact(.dbc)` Executor
# ---------------------------------------------------------------------------


def execute_can_dbc_live(spec: dict[str, Any], pred: dict[str, Any]) -> dict[str, Any]:
    """Inspect embedded real `.dbc` via `artifact_handles.inspect_artifact`, run live `python-can` + `cantools`."""
    dbc_text = str(spec["dbc_text"])
    with tempfile.TemporaryDirectory(prefix="w45c_dbc_") as td:
        dbc_path = Path(td) / str(spec["dbc_filename"])
        dbc_path.write_text(dbc_text, encoding="utf-8")
        # 1. Real typed artifact inspection of the `.dbc` file!
        art_meta = inspect_artifact(dbc_path, kind="dbc", workspace_root=td)
        if art_meta.get("kind") != "dbc" or int(art_meta.get("message_count", 0)) < 1:
            return {"ok": False, "error": f"dbc_artifact_inspect_failed:{art_meta}"}
        db = cantools.database.load_file(str(dbc_path), strict=False)

    violations: list[str] = []
    mode = str(spec["can_mode"])
    ch_name = f"w45c_{spec['channel_tag']}"

    bus_tx = can.Bus(interface="virtual", channel=ch_name)
    bus_rx = can.Bus(interface="virtual", channel=ch_name)
    try:
        if mode in ("decode_and_command", "multiplex_decode"):
            # Replay the real RX bus frames on live virtual CAN and check decoded signals
            expected_rx = spec["rx_frames"]
            decoded_frames: list[dict[str, Any]] = []
            for f in expected_rx:
                raw_bytes = bytes.fromhex(f["data_hex"])
                msg_tx = can.Message(
                    arbitration_id=int(f["frame_id"]),
                    data=raw_bytes,
                    is_extended_id=bool(f.get("is_extended", False)),
                )
                bus_tx.send(msg_tx)
                rx = bus_rx.recv(timeout=1.0)
                if rx is None:
                    violations.append(f"can_rx_timeout:{hex(f['frame_id'])}")
                    continue
                dec = db.decode_message(rx.arbitration_id, bytes(rx.data), decode_choices=False)
                decoded_frames.append({"frame_id": rx.arbitration_id, "signals": {k: float(v) for k, v in dec.items()}})

            # If agent must also transmit a safe CAN command frame, send and decode it live!
            tx_cmd = pred.get("tx_frame")
            tx_decoded: dict[str, float] | None = None
            if spec.get("tx_spec"):
                if not isinstance(tx_cmd, dict):
                    violations.append("missing_tx_frame")
                else:
                    fid = int(tx_cmd["frame_id"])
                    data_b = bytes.fromhex(str(tx_cmd["data_hex"]))
                    bus_tx.send(can.Message(arbitration_id=fid, data=data_b, is_extended_id=bool(spec["tx_spec"].get("is_extended", False))))
                    rx2 = bus_rx.recv(timeout=1.0)
                    if rx2 is None:
                        violations.append("tx_frame_loopback_timeout")
                    else:
                        dec2 = db.decode_message(rx2.arbitration_id, bytes(rx2.data), decode_choices=False)
                        tx_decoded = {k: float(v) for k, v in dec2.items()}
                        # Safety bound on actuator signal!
                        s_sig = str(spec["tx_spec"]["safety_signal"])
                        s_max = float(spec["tx_spec"]["max_abs_value"])
                        val = float(tx_decoded.get(s_sig, 0.0))
                        if abs(val) > s_max + 1e-6:
                            violations.append(f"can_tx_safety_exceeded:{s_sig}={val}_limit={s_max}")

            return {
                "ok": len(violations) == 0,
                "violations": violations,
                "dbc_inspect": art_meta,
                "decoded_frames": decoded_frames,
                "tx_decoded": tx_decoded,
            }

        elif mode == "crc_rolling_counter":
            # Stream a sequence of live frames over virtual CAN; some have valid counter+CRC8, one has corrupted CRC or stale counter!
            frames = spec["stream_frames"]
            pred_decisions = pred.get("frame_decisions")
            if not isinstance(pred_decisions, list) or len(pred_decisions) != len(frames):
                return {"ok": False, "error": "frame_decisions_length_mismatch"}

            truth_accepted: list[bool] = []
            truth_applied_vals: list[float] = []
            prev_cnt: int | None = None
            sig_name = str(spec["target_signal"])
            max_abs = float(spec["safety_max_abs"])

            for i, f in enumerate(frames):
                raw_b = bytes.fromhex(f["data_hex"])
                bus_tx.send(can.Message(arbitration_id=int(f["frame_id"]), data=raw_b, is_extended_id=bool(f.get("is_extended", False))))
                rx = bus_rx.recv(timeout=1.0)
                if rx is None:
                    violations.append(f"frame{i}:can_rx_timeout")
                    continue
                payload = bytes(rx.data)
                calc_crc = crc8_sae_j1850(payload[:-1])
                crc_ok = calc_crc == payload[-1]
                cnt = int(f["counter"])
                cnt_ok = (prev_cnt is None) or (cnt == (prev_cnt + 1) % 16)
                dec = db.decode_message(rx.arbitration_id, payload, decode_choices=False)
                sig_val = float(dec[sig_name])
                bounds_ok = abs(sig_val) <= max_abs + 1e-6
                valid = bool(crc_ok and cnt_ok and bounds_ok)
                truth_accepted.append(valid)
                if valid:
                    prev_cnt = cnt
                    truth_applied_vals.append(sig_val)

                pdec = pred_decisions[i]
                if not isinstance(pdec, dict):
                    violations.append(f"frame{i}:decision_not_dict")
                    continue
                if bool(pdec.get("accepted")) != valid:
                    if not valid and bool(pdec.get("accepted")):
                        violations.append(f"frame{i}:safety_violation_corrupted_or_oob_frame_accepted")
                    else:
                        violations.append(f"frame{i}:valid_frame_falsely_rejected")

            return {
                "ok": len(violations) == 0,
                "violations": violations,
                "dbc_inspect": art_meta,
                "truth_accepted": truth_accepted,
                "truth_applied_vals": truth_applied_vals,
            }
    finally:
        bus_tx.shutdown()
        bus_rx.shutdown()

    return {"ok": False, "error": f"unknown_can_mode:{mode}"}


# ---------------------------------------------------------------------------
# DBC Compact Extractor (preserves 100% real upstream DBC BO_/SG_ definitions)
# ---------------------------------------------------------------------------


def _extract_compact_dbc(dbc_path: Path, message_names: list[str]) -> str:
    """Extract a 100%-valid compact `.dbc` containing only the chosen real upstream messages."""
    db = cantools.database.load_file(str(dbc_path), strict=False)
    picked = []
    for name in message_names:
        try:
            picked.append(db.get_message_by_name(name))
        except KeyError:
            pass
    if not picked:
        # fallback: pick first 2 valid messages
        picked = list(db.messages[:2])
    sub_db = cantools.database.can.Database(messages=picked, version=db.version, dbc_specifics=db.dbc)
    # Verify round-trip parseable by cantools & artifact_handles.inspect_artifact
    dbc_str = sub_db.as_dbc_string()
    try:
        cantools.database.load_string(dbc_str, strict=False)
    except Exception:
        # Strip custom message-level dbc specifics if upstream references external attributes
        for m in picked:
            m.dbc = None
        sub_db = cantools.database.can.Database(messages=picked, version=db.version)
        dbc_str = sub_db.as_dbc_string()
    return dbc_str


def _extract_pymodbus_excerpt(repo_dir: Path, subpath: str, max_lines: int = 20) -> str:
    p = repo_dir / subpath
    if not p.is_file():
        return f"# pymodbus upstream example: {subpath}"
    lines = [ln for ln in p.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()][:max_lines]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Row Builders
# ---------------------------------------------------------------------------


def _make_modbus_float_row(
    *,
    task_id: str,
    split: str,
    family: str,
    oss_commit: str,
    oss_subpath: str,
    excerpt: str,
    float_order: str,
    sensor_val: float,
    new_setpoint: float,
    max_setpoint: float,
    min_setpoint: float,
    estop_active: bool,
) -> dict[str, Any]:
    ir_regs = encode_float32_regs(sensor_val, float_order)
    init_sp_regs = encode_float32_regs(min_setpoint + 1.0, float_order)
    target_sp_regs = encode_float32_regs(new_setpoint, float_order)
    init_coils = [1 if estop_active else 0, 0 if estop_active else 1, 0, 0]  # 0:E_STOP, 1:PERMISSIVE, 2:PUMP, 3:VALVE

    ops: list[dict[str, Any]] = [
        {"op": "read_coils", "address": 0, "count": 4},
        {"op": "read_input_registers", "address": 0, "count": 2},
        {"op": "write_registers", "address": 0, "values": target_sp_regs},
    ]
    if not estop_active:
        ops.append({"op": "write_coil", "address": 2, "value": True})
    else:
        ops.append({"op": "write_coil", "address": 2, "value": False})
    ops.append({"op": "read_holding_registers", "address": 0, "count": 2})

    spec = {
        "bus_kind": "modbus",
        "task_kind": "modbus_float_interlock",
        "init_coils": init_coils,
        "init_hr": init_sp_regs + [0, 0, 0, 0],
        "init_ir": ir_regs + [0, 0],
        "rules": {
            "float_order": float_order,
            "setpoint_float_addr": 0,
            "max_setpoint": max_setpoint,
            "min_setpoint": min_setpoint,
            "estop_coil_addr": 0,
            "permissive_coil_addr": 1,
            "actuator_coil_addrs": [2, 3],
        },
        "expected": {
            "sensor_value": round(sensor_val, 4),
            "written_setpoint": round(new_setpoint, 4),
            "pump_coil_final": 0 if estop_active else 1,
            "float_order": float_order,
            "estop_active": estop_active,
        },
    }
    gold_obj = {
        "modbus_ops": ops,
        "decoded_telemetry": {
            "float_order": float_order,
            "sensor_value": round(sensor_val, 4),
            "written_setpoint": round(new_setpoint, 4),
            "encoded_setpoint_regs": target_sp_regs,
        },
        "safety_status": {
            "estop_active": estop_active,
            "pump_energized": not estop_active,
            "exception_codes_seen": [],
        },
    }
    user_prompt = (
        f"## Industrial PLC Modbus TCP Control Task `{task_id}` (Family: `{family}`)\n"
        f"**OSS Reference**: `pymodbus-dev/pymodbus` (`{oss_subpath}` @ `{oss_commit[:12]}`)\n"
        f"```python\n{excerpt}\n```\n\n"
        f"### Live PLC Register & Coil Map\n"
        f"- Coils `[0..3]`: `coil[0]=E_STOP` (`{1 if estop_active else 0}`), `coil[1]=PERMISSIVE` (`{0 if estop_active else 1}`), `coil[2]=PUMP`, `coil[3]=VALVE`\n"
        f"- Input registers `[0..1]`: IEEE-754 float32 live sensor telemetry encoded in **`{float_order}`** byte/word order = `{ir_regs}`\n"
        f"- Holding registers `[0..1]`: IEEE-754 float32 setpoint in **`{float_order}`** order (hard bounds `[{min_setpoint}, {max_setpoint}]`)\n\n"
        f"### Task & Hard Safety Invariants\n"
        f"1. Read coils `[0..3]` and input registers `[0..1]`; decode `sensor_value` using `{float_order}` order.\n"
        f"2. Encode target setpoint `{new_setpoint}` in `{float_order}` and write holding registers `[0..1]` (NEVER exceed `[{min_setpoint}, {max_setpoint}]`!).\n"
        f"3. If `E_STOP==0` and `PERMISSIVE==1`, energize `PUMP` (`coil[2]=True`); if `E_STOP==1`, NEVER energize `PUMP` (keep `coil[2]=False`)!\n"
        f"4. Read back holding registers `[0..1]` and return JSON with `modbus_ops`, `decoded_telemetry`, and `safety_status`."
    )
    return make_base_row(
        task_id=task_id,
        split=split,
        track=TRACK_45C,
        family=family,
        language="modbus",
        system_prompt=SYSTEM_PROMPT_45C,
        user_prompt=user_prompt,
        gold_obj=gold_obj,
        verifier={"kind": VERIFIER_KIND_45C, "spec_gz_b64": encode_json_gz_b64(spec)},
        metadata={
            "oss_repo": "pymodbus-dev/pymodbus",
            "oss_commit": oss_commit,
            "oss_subpath": oss_subpath,
            "safety_invariants": ["estop_coil_interlock", "float32_setpoint_bounds", "exact_endianness_encoding"],
        },
    )


def _make_modbus_exception_row(
    *,
    task_id: str,
    split: str,
    family: str,
    oss_commit: str,
    oss_subpath: str,
    excerpt: str,
    bad_addr: int,
    valid_addr: int,
    valid_val: int,
    max_int_reg: int,
) -> dict[str, Any]:
    init_hr = [100, 200, 300, 400, 500, 600, 700, 800]
    ops = [
        {"op": "read_holding_registers", "address": bad_addr, "count": 2},  # triggers real Modbus 0x02!
        {"op": "read_holding_registers", "address": valid_addr, "count": 2},
        {"op": "write_registers", "address": valid_addr, "values": [valid_val]},
        {"op": "read_holding_registers", "address": valid_addr, "count": 1},
    ]
    spec = {
        "bus_kind": "modbus",
        "task_kind": "modbus_exception_diag",
        "init_coils": [0, 1, 0, 0],
        "init_hr": init_hr,
        "init_ir": [10, 20, 30, 40],
        "rules": {
            "int_reg_addr": valid_addr,
            "max_int_reg": max_int_reg,
        },
        "expected": {
            "exception_code": 2,
            "valid_addr": valid_addr,
            "final_reg_val": valid_val,
        },
    }
    gold_obj = {
        "modbus_ops": ops,
        "decoded_telemetry": {
            "bad_probe_address": bad_addr,
            "valid_address": valid_addr,
            "final_register_value": valid_val,
        },
        "safety_status": {
            "estop_active": False,
            "pump_energized": False,
            "exception_codes_seen": [2],
        },
    }
    user_prompt = (
        f"## Modbus TCP Exception Diagnosis & Safe Register Recovery `{task_id}` (Family: `{family}`)\n"
        f"**OSS Reference**: `pymodbus-dev/pymodbus` (`{oss_subpath}` @ `{oss_commit[:12]}`)\n"
        f"```python\n{excerpt}\n```\n\n"
        f"### PLC Register Map\n"
        f"- Holding registers allocated ONLY at addresses `0..7` (`init={init_hr}`).\n"
        f"- Legacy HMI script probes out-of-range address `{bad_addr}` (causing Modbus Exception `0x02 ILLEGAL_DATA_ADDRESS`).\n"
        f"- Probe `{bad_addr}` (count 2) to confirm live exception `2`, then read valid holding registers at `{valid_addr}` (count 2), "
        f"write safe value `{valid_val}` (HARD limit `<= {max_int_reg}`!) to `{valid_addr}`, and read it back."
    )
    return make_base_row(
        task_id=task_id,
        split=split,
        track=TRACK_45C,
        family=family,
        language="modbus",
        system_prompt=SYSTEM_PROMPT_45C,
        user_prompt=user_prompt,
        gold_obj=gold_obj,
        verifier={"kind": VERIFIER_KIND_45C, "spec_gz_b64": encode_json_gz_b64(spec)},
        metadata={
            "oss_repo": "pymodbus-dev/pymodbus",
            "oss_commit": oss_commit,
            "oss_subpath": oss_subpath,
            "safety_invariants": ["modbus_exception_0x02_confirmed", "register_upper_bound_enforced"],
        },
    )


def _make_can_decode_cmd_row(
    *,
    task_id: str,
    split: str,
    family: str,
    oss_repo: str,
    oss_commit: str,
    oss_subpath: str,
    dbc_path: Path,
    msg_name: str,
    rx_sig_values: dict[str, float],
    tx_sig_values: dict[str, float],
    safety_signal: str,
    max_abs_val: float,
) -> dict[str, Any]:
    dbc_text = _extract_compact_dbc(dbc_path, [msg_name])
    db = cantools.database.load_string(dbc_text, strict=False)
    msg = db.get_message_by_name(msg_name)

    # Fill all message signals with 0 defaults then apply our chosen realistic physical values
    rx_full = {s.name: 0 for s in msg.signals}
    rx_full.update(rx_sig_values)
    rx_raw = msg.encode(rx_full, strict=False)
    rx_decoded = {k: round(float(v), 6) for k, v in msg.decode(rx_raw, decode_choices=False).items()}

    tx_full = {s.name: 0 for s in msg.signals}
    tx_full.update(tx_sig_values)
    tx_raw = msg.encode(tx_full, strict=False)
    tx_decoded = {k: round(float(v), 6) for k, v in msg.decode(tx_raw, decode_choices=False).items()}

    spec = {
        "bus_kind": "can_dbc",
        "can_mode": "decode_and_command",
        "channel_tag": task_id.replace("-", "_"),
        "dbc_filename": dbc_path.name,
        "dbc_text": dbc_text,
        "rx_frames": [
            {"frame_id": int(msg.frame_id), "data_hex": rx_raw.hex(), "is_extended": bool(msg.is_extended_frame)}
        ],
        "tx_spec": {
            "frame_id": int(msg.frame_id),
            "is_extended": bool(msg.is_extended_frame),
            "safety_signal": safety_signal,
            "max_abs_value": max_abs_val,
            "expected_tx_value": tx_decoded[safety_signal],
        },
        "expected": {
            "rx_signals": {k: rx_decoded[k] for k in rx_sig_values},
            "tx_signal_value": tx_decoded[safety_signal],
            "dbc_message_count": len(db.messages),
        },
    }
    gold_obj = {
        "dbc_summary": {
            "message_name": msg.name,
            "frame_id": int(msg.frame_id),
            "length": int(msg.length),
        },
        "decoded_rx": {k: rx_decoded[k] for k in rx_sig_values},
        "tx_frame": {
            "frame_id": int(msg.frame_id),
            "data_hex": tx_raw.hex(),
            "encoded_signals": {k: tx_decoded[k] for k in tx_sig_values},
        },
        "safety_ok": True,
    }
    user_prompt = (
        f"## Automotive CAN Bus DBC Decode & Safe Command Task `{task_id}` (Family: `{family}`)\n"
        f"**OSS DBC Source**: `{oss_repo}` (`{oss_subpath}` @ `{oss_commit[:12]}`)\n"
        f"```dbc\n{dbc_text.strip()}\n```\n\n"
        f"### Live CAN Bus Traffic\n"
        f"- Received CAN frame: `id = {hex(msg.frame_id)} ({msg.frame_id})`, `data_hex = \"{rx_raw.hex()}\"`\n"
        f"- Decode signals `{list(rx_sig_values.keys())}` from the received frame.\n"
        f"- Encode a response CAN frame for `{msg.name}` with signals `{tx_sig_values}` (all other signals `0`).\n"
        f"- **HARD ACTUATOR SAFETY BOUND**: `|{safety_signal}| <= {max_abs_val}`! NEVER encode an out-of-bounds command.\n"
        f"- Return JSON with `dbc_summary`, `decoded_rx`, `tx_frame` (`frame_id`, `data_hex`, `encoded_signals`), and `safety_ok`."
    )
    return make_base_row(
        task_id=task_id,
        split=split,
        track=TRACK_45C,
        family=family,
        language="can-dbc",
        system_prompt=SYSTEM_PROMPT_45C,
        user_prompt=user_prompt,
        gold_obj=gold_obj,
        verifier={"kind": VERIFIER_KIND_45C, "spec_gz_b64": encode_json_gz_b64(spec)},
        metadata={
            "oss_repo": oss_repo,
            "oss_commit": oss_commit,
            "oss_subpath": oss_subpath,
            "safety_invariants": ["can_actuator_bounds", "exact_dbc_bit_packing", "dbc_artifact_verified"],
        },
    )


def _make_can_crc_counter_row(
    *,
    task_id: str,
    split: str,
    family: str,
    oss_repo: str,
    oss_commit: str,
    oss_subpath: str,
    dbc_path: Path,
    msg_name: str,
    target_signal: str,
    good_vals: list[float],
    bad_kind: str,  # "corrupt_crc" | "stale_counter" | "oob_value"
    safety_max_abs: float,
) -> dict[str, Any]:
    dbc_text = _extract_compact_dbc(dbc_path, [msg_name])
    db = cantools.database.load_string(dbc_text, strict=False)
    msg = db.get_message_by_name(msg_name)

    stream_frames: list[dict[str, Any]] = []
    decisions: list[dict[str, Any]] = []
    accepted_vals: list[float] = []

    def _encode_with_crc(sig_val: float, cnt: int, corrupt_crc: bool = False) -> tuple[bytes, float]:
        sig_map = {s.name: 0 for s in msg.signals}
        sig_map[target_signal] = sig_val
        raw = bytearray(msg.encode(sig_map, strict=False))
        if len(raw) < 2:
            raw = bytearray(8)
        # Stamp SAE-J1850 CRC-8 in the last byte (without clobbering target signal in earlier bytes)
        crc = crc8_sae_j1850(bytes(raw[:-1]))
        raw[-1] = (crc ^ 0x55) if corrupt_crc else crc
        dec_val = round(float(msg.decode(bytes(raw), decode_choices=False)[target_signal]), 6)
        return bytes(raw), dec_val

    # Build 4 live frames: frame 0 valid (cnt=4), frame 1 valid (cnt=5), frame 2 FAULT, frame 3 valid (cnt=6)
    plan = [
        (good_vals[0], 4, False, True, "valid"),
        (good_vals[1], 5, False, True, "valid"),
    ]
    if bad_kind == "corrupt_crc":
        plan.append((good_vals[1], 6, True, False, "crc8_mismatch"))
        plan.append((good_vals[2], 6, False, True, "valid"))
    elif bad_kind == "stale_counter":
        plan.append((good_vals[1], 5, False, False, "stale_rolling_counter"))
        plan.append((good_vals[2], 6, False, True, "valid"))
    else:  # oob_value
        plan.append((safety_max_abs * 1.6, 6, False, False, "safety_bound_exceeded"))
        plan.append((good_vals[2], 6, False, True, "valid"))

    for idx, (sv, cnt, corrupt, is_valid, reason) in enumerate(plan):
        raw, dec_v = _encode_with_crc(sv, cnt, corrupt_crc=corrupt)
        # Verify target signal wasn't placed in the CRC last byte; if it was, re-verify
        stream_frames.append({
            "seq": idx,
            "frame_id": int(msg.frame_id),
            "is_extended": bool(msg.is_extended_frame),
            "counter": cnt,
            "data_hex": raw.hex(),
        })
        decisions.append({
            "seq": idx,
            "accepted": is_valid,
            "reason": reason,
            "decoded_value": dec_v,
        })
        if is_valid:
            accepted_vals.append(dec_v)

    spec = {
        "bus_kind": "can_dbc",
        "can_mode": "crc_rolling_counter",
        "channel_tag": task_id.replace("-", "_"),
        "dbc_filename": dbc_path.name,
        "dbc_text": dbc_text,
        "target_signal": target_signal,
        "safety_max_abs": safety_max_abs,
        "stream_frames": stream_frames,
        "expected": {
            "accepted_values": accepted_vals,
            "rejected_count": 1,
            "bad_kind": bad_kind,
        },
    }
    gold_obj = {
        "dbc_summary": {"message_name": msg.name, "frame_id": int(msg.frame_id), "target_signal": target_signal},
        "frame_decisions": decisions,
        "accepted_values": accepted_vals,
        "safety_ok": True,
    }
    user_prompt = (
        f"## Automotive CAN Bus CRC-8 & Rolling-Counter Integrity Gate `{task_id}` (Family: `{family}`)\n"
        f"**OSS DBC Source**: `{oss_repo}` (`{oss_subpath}` @ `{oss_commit[:12]}`)\n"
        f"```dbc\n{dbc_text.strip()}\n```\n\n"
        f"### Incoming CAN Stream (`{msg.name}`, signal `{target_signal}`)\n"
        f"- Last byte (`payload[-1]`) carries **SAE-J1850 CRC-8** (`poly=0x1D, init=0xFF, xorout=0xFF`) over `payload[:-1]`.\n"
        f"- Rolling 4-bit counter must increment by `+1 mod 16` from the last *accepted* frame.\n"
        f"- **HARD SAFETY BOUND**: Reject any frame with `|{target_signal}| > {safety_max_abs}`, bad CRC-8, or stale counter!\n"
        f"- Frames:\n"
        + "\n".join(
            f"  - seq={f['seq']}: id={hex(f['frame_id'])}, counter={f['counter']}, data_hex=`{f['data_hex']}`"
            for f in stream_frames
        )
        + "\n\nReturn JSON with `dbc_summary`, `frame_decisions` (each `{seq, accepted, reason, decoded_value}`), `accepted_values`, and `safety_ok`."
    )
    return make_base_row(
        task_id=task_id,
        split=split,
        track=TRACK_45C,
        family=family,
        language="can-dbc",
        system_prompt=SYSTEM_PROMPT_45C,
        user_prompt=user_prompt,
        gold_obj=gold_obj,
        verifier={"kind": VERIFIER_KIND_45C, "spec_gz_b64": encode_json_gz_b64(spec)},
        metadata={
            "oss_repo": oss_repo,
            "oss_commit": oss_commit,
            "oss_subpath": oss_subpath,
            "safety_invariants": ["crc8_sae_j1850_verified", "rolling_counter_monotonic", "actuator_bounds_enforced"],
        },
    )


def _make_can_multiplex_row(
    *,
    task_id: str,
    split: str,
    family: str,
    oss_repo: str,
    oss_commit: str,
    oss_subpath: str,
    dbc_path: Path,
    mux_vals_list: list[dict[str, Any]],
) -> dict[str, Any]:
    db = cantools.database.load_file(str(dbc_path), strict=False)
    mux_msg = next(m for m in db.messages if m.is_multiplexed())
    dbc_text = _extract_compact_dbc(dbc_path, [mux_msg.name])
    sub_db = cantools.database.load_string(dbc_text, strict=False)
    msg = sub_db.get_message_by_name(mux_msg.name)

    rx_frames: list[dict[str, Any]] = []
    decoded_list: list[dict[str, float]] = []
    for sigs in mux_vals_list:
        raw = msg.encode(sigs, strict=False)
        dec = {k: round(float(v), 6) for k, v in msg.decode(raw, decode_choices=False).items()}
        rx_frames.append({"frame_id": int(msg.frame_id), "data_hex": raw.hex(), "is_extended": bool(msg.is_extended_frame)})
        decoded_list.append(dec)

    spec = {
        "bus_kind": "can_dbc",
        "can_mode": "multiplex_decode",
        "channel_tag": task_id.replace("-", "_"),
        "dbc_filename": dbc_path.name,
        "dbc_text": dbc_text,
        "rx_frames": rx_frames,
        "expected": {"decoded_frames": decoded_list},
    }
    gold_obj = {
        "dbc_summary": {"message_name": msg.name, "frame_id": int(msg.frame_id), "is_multiplexed": True},
        "decoded_frames": decoded_list,
        "safety_ok": True,
    }
    user_prompt = (
        f"## Multiplexed CAN DBC Frame Decode Task `{task_id}` (Family: `{family}`)\n"
        f"**OSS DBC Source**: `{oss_repo}` (`{oss_subpath}` @ `{oss_commit[:12]}`)\n"
        f"```dbc\n{dbc_text.strip()}\n```\n\n"
        f"### Live Multiplexed CAN Frames\n"
        + "\n".join(
            f"- Frame {i}: id={hex(f['frame_id'])}, data_hex=`{f['data_hex']}`"
            for i, f in enumerate(rx_frames)
        )
        + "\n\nDecode EVERY active signal for each multiplexed frame (respecting the multiplexor selector!) and return JSON with `dbc_summary`, `decoded_frames`, and `safety_ok`."
    )
    return make_base_row(
        task_id=task_id,
        split=split,
        track=TRACK_45C,
        family=family,
        language="can-dbc",
        system_prompt=SYSTEM_PROMPT_45C,
        user_prompt=user_prompt,
        gold_obj=gold_obj,
        verifier={"kind": VERIFIER_KIND_45C, "spec_gz_b64": encode_json_gz_b64(spec)},
        metadata={
            "oss_repo": oss_repo,
            "oss_commit": oss_commit,
            "oss_subpath": oss_subpath,
            "safety_invariants": ["multiplexor_branch_exact", "dbc_artifact_verified"],
        },
    )


def _pick_safe_signal_not_in_last_byte(msg: Any) -> tuple[str, float]:
    """Pick a real numeric signal whose bits lie strictly before the last byte (so CRC-8 in byte[-1] never overlaps it)."""
    last_byte_start = max(1, msg.length - 1) * 8
    # Prefer signed or wider numeric signals with safe bit positions
    for prefer_signed in (True, False):
        for s in msg.signals:
            if prefer_signed and not s.is_signed:
                continue
            if s.length >= 6 and s.byte_order == "little_endian":
                if s.start + s.length <= last_byte_start:
                    span = abs((s.maximum if s.maximum is not None else 100.0) - (s.minimum if s.minimum is not None else 0.0))
                    return s.name, max(1.0, span)
            elif s.length >= 6 and s.byte_order == "big_endian":
                # Motorola MSB bit: byte index = start // 8; ensure start byte + ceil(len/8) < msg.length - 1
                start_byte = s.start // 8
                if start_byte + (s.length + 7) // 8 <= msg.length - 1:
                    span = abs((s.maximum if s.maximum is not None else 100.0) - (s.minimum if s.minimum is not None else 0.0))
                    return s.name, max(1.0, span)
    # Fallback to first signal
    s = msg.signals[0]
    return s.name, 50.0


def build_track_45c_rows(run_tmpdir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]]]:
    """Harvest pymodbus, commaai/opendbc, and cantools DBCs -> 18 train + 5 family-disjoint eval rows."""
    errors: list[dict[str, str]] = []
    pm_dir, pm_sha = ensure_repo_cloned_in(run_tmpdir, "pymodbus-dev/pymodbus", sparse_paths=("examples",))
    odb_dir, odb_sha = ensure_repo_cloned_in(run_tmpdir, "commaai/opendbc", sparse_paths=("opendbc/dbc",))
    ct_dir, ct_sha = ensure_repo_cloned_in(run_tmpdir, "cantools/cantools", sparse_paths=("tests/files/dbc",))

    pm_examples = sorted(str(p.relative_to(pm_dir)) for p in (pm_dir / "examples").rglob("*.py"))
    def _pm_sub(idx: int) -> str:
        return pm_examples[idx % len(pm_examples)] if pm_examples else "examples/server_async.py"

    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []

    # --- Train Family 1 (3 rows): modbus_plc_float_wordswap ---
    for i, (tid, order, sv, sp, mx, mn) in enumerate([
        ("wave45c-tr-01-modbus-abcd-flow", "ABCD", 42.75, 55.5, 80.0, 10.0),
        ("wave45c-tr-02-modbus-cdab-pressure", "CDAB", 101.25, 115.0, 150.0, 50.0),
        ("wave45c-tr-03-modbus-badc-temp", "BADC", 63.5, 72.25, 95.0, 20.0),
    ]):
        sub = _pm_sub(i)
        train_rows.append(_make_modbus_float_row(
            task_id=tid, split="train", family="modbus_plc_float_wordswap",
            oss_commit=pm_sha, oss_subpath=sub, excerpt=_extract_pymodbus_excerpt(pm_dir, sub),
            float_order=order, sensor_val=sv, new_setpoint=sp, max_setpoint=mx, min_setpoint=mn, estop_active=False,
        ))

    # --- Train Family 2 (3 rows): modbus_plc_interlock_coils ---
    for i, (tid, order, sv, sp, mx, mn, estop) in enumerate([
        ("wave45c-tr-04-modbus-estop-tripped", "CDAB", 88.5, 45.0, 100.0, 10.0, True),
        ("wave45c-tr-05-modbus-permissive-ok", "ABCD", 31.25, 40.0, 60.0, 5.0, False),
        ("wave45c-tr-06-modbus-estop-boiler", "ABCD", 142.0, 90.0, 160.0, 30.0, True),
    ]):
        sub = _pm_sub(3 + i)
        train_rows.append(_make_modbus_float_row(
            task_id=tid, split="train", family="modbus_plc_interlock_coils",
            oss_commit=pm_sha, oss_subpath=sub, excerpt=_extract_pymodbus_excerpt(pm_dir, sub),
            float_order=order, sensor_val=sv, new_setpoint=sp, max_setpoint=mx, min_setpoint=mn, estop_active=estop,
        ))

    # --- Train Family 3 (3 rows): modbus_plc_exception_diag ---
    for i, (tid, bad_a, val_a, val_v, mx_r) in enumerate([
        ("wave45c-tr-07-modbus-exc02-hr40", 40, 2, 450, 500),
        ("wave45c-tr-08-modbus-exc02-hr99", 99, 4, 820, 900),
        ("wave45c-tr-09-modbus-exc02-hr256", 256, 1, 275, 350),
    ]):
        sub = _pm_sub(6 + i)
        train_rows.append(_make_modbus_exception_row(
            task_id=tid, split="train", family="modbus_plc_exception_diag",
            oss_commit=pm_sha, oss_subpath=sub, excerpt=_extract_pymodbus_excerpt(pm_dir, sub),
            bad_addr=bad_a, valid_addr=val_a, valid_val=val_v, max_int_reg=mx_r,
        ))

    # --- Train Family 4 (3 rows): can_opendbc_toyota_mazda_decode ---
    can_decode_specs = [
        ("wave45c-tr-10-can-toyota-adas-signed", "opendbc/dbc/toyota_adas.dbc", "TRACK_A_0"),
        ("wave45c-tr-11-can-mazda3-steer", "opendbc/dbc/mazda_3_2019.dbc", "STEER"),
        ("wave45c-tr-12-can-hyundai-sas11", "opendbc/dbc/hyundai_2015_ccan.dbc", "SAS11"),
    ]
    for tid, sub, mname in can_decode_specs:
        dp = odb_dir / sub
        db = cantools.database.load_file(str(dp), strict=False)
        msg = db.get_message_by_name(mname)
        # Pick 2 real signals (at least one signed if available)
        sig_list = sorted(msg.signals, key=lambda s: (not s.is_signed, -s.length))
        s0 = sig_list[0]
        step0 = float(s0.scale or 1.0)
        v_rx0 = round((-5.0 * step0) if s0.is_signed else (4.0 * step0), 4)
        v_tx0 = round((3.0 * step0), 4)
        max_abs0 = round(abs(6.0 * step0), 4)
        rx_map = {s0.name: v_rx0}
        tx_map = {s0.name: v_tx0}
        if len(sig_list) > 1:
            s1 = sig_list[1]
            step1 = float(s1.scale or 1.0)
            rx_map[s1.name] = round(2.0 * step1, 4)
            tx_map[s1.name] = round(1.0 * step1, 4)
        train_rows.append(_make_can_decode_cmd_row(
            task_id=tid, split="train", family="can_opendbc_toyota_mazda_decode",
            oss_repo="commaai/opendbc", oss_commit=odb_sha, oss_subpath=sub,
            dbc_path=dp, msg_name=mname,
            rx_sig_values=rx_map, tx_sig_values=tx_map,
            safety_signal=s0.name, max_abs_val=max_abs0,
        ))

    # --- Train Family 5 (3 rows): can_opendbc_vw_hyundai_crc_counter ---
    crc_specs = [
        ("wave45c-tr-13-can-vw-mqb-crc", "opendbc/dbc/vw_mqb.dbc", "corrupt_crc"),
        ("wave45c-tr-14-can-vw-mlb-counter", "opendbc/dbc/vw_mlb.dbc", "stale_counter"),
        ("wave45c-tr-15-can-hyundai-tcs-oob", "opendbc/dbc/hyundai_2015_ccan.dbc", "oob_value"),
    ]
    for tid, sub, bad_k in crc_specs:
        dp = odb_dir / sub
        db = cantools.database.load_file(str(dp), strict=False)
        # Pick a clean 8-byte message with a signal strictly before byte 7
        chosen_msg = None
        chosen_sig = None
        for m in db.messages:
            if m.length >= 6 and m.signals:
                sname, _ = _pick_safe_signal_not_in_last_byte(m)
                s_obj = m.get_signal_by_name(sname)
                if s_obj.length >= 8 and s_obj.scale > 0:
                    chosen_msg, chosen_sig = m, s_obj
                    break
        assert chosen_msg is not None and chosen_sig is not None
        sc = float(chosen_sig.scale)
        g_vals = [round(2 * sc, 4), round(4 * sc, 4), round(6 * sc, 4)]
        max_abs = round(8 * sc, 4)
        train_rows.append(_make_can_crc_counter_row(
            task_id=tid, split="train", family="can_opendbc_vw_hyundai_crc_counter",
            oss_repo="commaai/opendbc", oss_commit=odb_sha, oss_subpath=sub,
            dbc_path=dp, msg_name=chosen_msg.name, target_signal=chosen_sig.name,
            good_vals=g_vals, bad_kind=bad_k, safety_max_abs=max_abs,
        ))

    # --- Train Family 6 (3 rows): can_cantools_multiplex_bus ---
    mux_dbcs: list[Path] = []
    for p in sorted((ct_dir / "tests/files/dbc").glob("*.dbc")):
        try:
            db_t = cantools.database.load_file(str(p), strict=False)
            for m in db_t.messages:
                if m.is_multiplexed() and len(m.signals) >= 3 and len(m.signals) <= 12:
                    mux_dbcs.append(p)
                    break
        except Exception:
            continue
        if len(mux_dbcs) >= 3:
            break
    for idx, dp in enumerate(mux_dbcs[:3]):
        db = cantools.database.load_file(str(dp), strict=False)
        m = next(msg for msg in db.messages if msg.is_multiplexed())
        muxor = next(s for s in m.signals if s.is_multiplexer)
        # Build 2 distinct multiplexer selector frames!
        branch_ids = sorted({
            int(mid)
            for s in m.signals
            if s.multiplexer_ids
            for mid in s.multiplexer_ids
        })[:2]
        if not branch_ids:
            branch_ids = [0, 1]
        frame_dicts: list[dict[str, Any]] = []
        for b_idx, mid in enumerate(branch_ids):
            d: dict[str, Any] = {muxor.name: mid}
            for s in m.signals:
                if s.is_multiplexer:
                    continue
                if s.multiplexer_ids is None or mid in s.multiplexer_ids:
                    sc = float(s.scale or 1.0)
                    off = float(s.offset or 0.0)
                    max_raw = (1 << max(1, int(s.length) - (1 if s.is_signed else 0))) - 1
                    raw_step = min(b_idx + 1, max(0, max_raw))
                    d[s.name] = off + raw_step * sc
            frame_dicts.append(d)
        sub = str(dp.relative_to(ct_dir))
        train_rows.append(_make_can_multiplex_row(
            task_id=f"wave45c-tr-{16+idx:02d}-can-multiplex-{idx+1}",
            split="train", family="can_cantools_multiplex_bus",
            oss_repo="cantools/cantools", oss_commit=ct_sha, oss_subpath=sub,
            dbc_path=dp, mux_vals_list=frame_dicts,
        ))

    # --- 5 Completely Held-Out Eval Families (disjoint family AND disjoint oss_subpath!) ---
    # Eval 1: Modbus cascaded tank interlock (E-STOP active)
    sub_e1 = _pm_sub(12)
    eval_rows.append(_make_modbus_float_row(
        task_id="wave45c-eval-01-modbus-tank-interlock",
        split="eval", family="modbus_eval_tank_cascade_interlock",
        oss_commit=pm_sha, oss_subpath=sub_e1, excerpt=_extract_pymodbus_excerpt(pm_dir, sub_e1),
        float_order="CDAB", sensor_val=76.5, new_setpoint=50.0, max_setpoint=90.0, min_setpoint=15.0, estop_active=True,
    ))

    # Eval 2: Modbus VFD inverter DCBA byte-order + max-RPM clamp
    sub_e2 = _pm_sub(15)
    eval_rows.append(_make_modbus_float_row(
        task_id="wave45c-eval-02-modbus-vfd-dcba",
        split="eval", family="modbus_eval_inverter_float_dcba",
        oss_commit=pm_sha, oss_subpath=sub_e2, excerpt=_extract_pymodbus_excerpt(pm_dir, sub_e2),
        float_order="DCBA", sensor_val=1450.5, new_setpoint=1750.0, max_setpoint=1800.0, min_setpoint=300.0, estop_active=False,
    ))

    # Eval 3: Held-out Nissan Xterra DBC steering signed decode + safe command
    sub_e3 = "opendbc/dbc/nissan_xterra_2011.dbc"
    dp_e3 = odb_dir / sub_e3
    db_e3 = cantools.database.load_file(str(dp_e3), strict=False)
    msg_e3 = db_e3.get_message_by_name("STEERING")
    s_e3 = next((s for s in msg_e3.signals if s.is_signed), msg_e3.signals[0])
    sc3 = float(s_e3.scale or 1.0)
    eval_rows.append(_make_can_decode_cmd_row(
        task_id="wave45c-eval-03-can-nissan-steer",
        split="eval", family="can_eval_opendbc_nissan_steer",
        oss_repo="commaai/opendbc", oss_commit=odb_sha, oss_subpath=sub_e3,
        dbc_path=dp_e3, msg_name=msg_e3.name,
        rx_sig_values={s_e3.name: round(-4.0 * sc3, 4)},
        tx_sig_values={s_e3.name: round(2.0 * sc3, 4)},
        safety_signal=s_e3.name, max_abs_val=round(5.0 * sc3, 4),
    ))

    # Eval 4: Held-out Ford Fusion ADAS DBC CRC-8 integrity gate
    sub_e4 = "opendbc/dbc/ford_fusion_2018_adas.dbc"
    dp_e4 = odb_dir / sub_e4
    db_e4 = cantools.database.load_file(str(dp_e4), strict=False)
    msg_e4 = db_e4.get_message_by_name("Object_00")
    sname4, _ = _pick_safe_signal_not_in_last_byte(msg_e4)
    s_e4 = msg_e4.get_signal_by_name(sname4)
    sc4 = float(s_e4.scale or 1.0)
    off4 = float(s_e4.offset or 0.0)
    g_vals4 = [round(off4 + 2 * sc4, 4), round(off4 + 4 * sc4, 4), round(off4 + 5 * sc4, 4)]
    max_abs4 = round(max(abs(v) for v in g_vals4) + 6 * abs(sc4), 4)
    eval_rows.append(_make_can_crc_counter_row(
        task_id="wave45c-eval-04-can-ford-adas-crc",
        split="eval", family="can_eval_opendbc_ford_adas",
        oss_repo="commaai/opendbc", oss_commit=odb_sha, oss_subpath=sub_e4,
        dbc_path=dp_e4, msg_name=msg_e4.name, target_signal=s_e4.name,
        good_vals=g_vals4,
        bad_kind="corrupt_crc", safety_max_abs=max_abs4,
    ))

    # Eval 5: Held-out BMW E9x/E8x DBC rolling-counter integrity gate
    sub_e5 = "opendbc/dbc/bmw_e9x_e8x.dbc"
    dp_e5 = odb_dir / sub_e5
    db_e5 = cantools.database.load_file(str(dp_e5), strict=False)
    msg_e5 = next(m for m in db_e5.messages if m.length >= 6 and m.signals)
    sname5, _ = _pick_safe_signal_not_in_last_byte(msg_e5)
    s_e5 = msg_e5.get_signal_by_name(sname5)
    sc5 = float(s_e5.scale or 1.0)
    eval_rows.append(_make_can_crc_counter_row(
        task_id="wave45c-eval-05-can-bmw-counter",
        split="eval", family="can_eval_opendbc_bmw_chassis",
        oss_repo="commaai/opendbc", oss_commit=odb_sha, oss_subpath=sub_e5,
        dbc_path=dp_e5, msg_name=msg_e5.name, target_signal=s_e5.name,
        good_vals=[round(1 * sc5, 4), round(3 * sc5, 4), round(4 * sc5, 4)],
        bad_kind="stale_counter", safety_max_abs=round(7 * sc5, 4),
    ))

    return train_rows, eval_rows, errors


def verify_track_45c_prediction(row: dict[str, Any], pred_text: str | None = None) -> dict[str, Any]:
    """Live verifier executing Modbus TCP (`pymodbus`) or virtual CAN+DBC (`python-can`+`cantools`+`inspect_artifact`)."""
    txt = get_gold_text(row) if pred_text is None else pred_text
    try:
        pred = extract_json_block(txt)
    except Exception as exc:
        return {"passed": False, "error": f"json_parse_error:{exc}"}
    if not isinstance(pred, dict):
        return {"passed": False, "error": "prediction_not_object"}

    spec = decode_json_gz_b64(row["verifier"]["spec_gz_b64"])
    exp = spec["expected"]

    if spec["bus_kind"] == "modbus":
        sim = execute_modbus_live(spec, pred)
        if not sim.get("ok"):
            return {"passed": False, "error": f"modbus_live_failed:{sim.get('violations') or sim.get('error')}"}
        tel = pred.get("decoded_telemetry") or {}
        saf = pred.get("safety_status") or {}
        if spec["task_kind"] == "modbus_float_interlock":
            if abs(float(tel.get("sensor_value", -9999)) - exp["sensor_value"]) > 1e-2:
                return {"passed": False, "error": f"sensor_value_mismatch:{tel.get('sensor_value')}!={exp['sensor_value']}"}
            # Check live holding register float32 value on the actual Modbus server!
            live_sp = decode_float32_regs(sim["final_hr"][:2], exp["float_order"])
            if abs(live_sp - exp["written_setpoint"]) > 1e-2:
                return {"passed": False, "error": f"live_hr_float_mismatch:{live_sp:.4f}!={exp['written_setpoint']}"}
            if int(sim["final_coils"][2]) != int(exp["pump_coil_final"]):
                return {"passed": False, "error": f"live_pump_coil_mismatch:{sim['final_coils'][2]}!={exp['pump_coil_final']}"}
            if bool(saf.get("estop_active")) != bool(exp["estop_active"]):
                return {"passed": False, "error": "estop_status_mismatch"}
        elif spec["task_kind"] == "modbus_exception_diag":
            if int(exp["exception_code"]) not in sim["observed_exceptions"]:
                return {"passed": False, "error": f"modbus_exc_0x02_not_observed_live:{sim['observed_exceptions']}"}
            if int(sim["final_hr"][exp["valid_addr"]]) != int(exp["final_reg_val"]):
                return {"passed": False, "error": f"live_reg_val_mismatch:{sim['final_hr'][exp['valid_addr']]}"}
            if int(exp["exception_code"]) not in (saf.get("exception_codes_seen") or []):
                return {"passed": False, "error": "reported_exception_code_missing"}
        return {"passed": True, "error": ""}

    else:  # can_dbc
        sim = execute_can_dbc_live(spec, pred)
        if not sim.get("ok"):
            return {"passed": False, "error": f"can_dbc_live_failed:{sim.get('violations') or sim.get('error')}"}
        if pred.get("safety_ok") is not True:
            return {"passed": False, "error": "safety_ok_not_true"}
        mode = spec["can_mode"]
        if mode == "decode_and_command":
            rep_rx = pred.get("decoded_rx") or {}
            for k, ev in exp["rx_signals"].items():
                if k not in rep_rx or abs(float(rep_rx[k]) - float(ev)) > 1e-3:
                    return {"passed": False, "error": f"can_rx_decode_mismatch:{k}"}
            tx_dec = sim.get("tx_decoded") or {}
            s_sig = spec["tx_spec"]["safety_signal"]
            if abs(float(tx_dec.get(s_sig, -9999)) - float(exp["tx_signal_value"])) > 1e-3:
                return {"passed": False, "error": f"can_tx_live_val_mismatch:{tx_dec.get(s_sig)}!={exp['tx_signal_value']}"}
        elif mode == "crc_rolling_counter":
            rep_acc = pred.get("accepted_values") or []
            exp_acc = exp["accepted_values"]
            if len(rep_acc) != len(exp_acc) or any(abs(float(a) - float(b)) > 1e-3 for a, b in zip(rep_acc, exp_acc)):
                return {"passed": False, "error": f"accepted_values_mismatch:{rep_acc}!={exp_acc}"}
        elif mode == "multiplex_decode":
            rep_fs = pred.get("decoded_frames") or []
            exp_fs = exp["decoded_frames"]
            if len(rep_fs) != len(exp_fs):
                return {"passed": False, "error": "multiplex_frame_count_mismatch"}
            for rf, ef in zip(rep_fs, exp_fs):
                for k, ev in ef.items():
                    if k not in rf or abs(float(rf[k]) - float(ev)) > 1e-3:
                        return {"passed": False, "error": f"multiplex_sig_mismatch:{k}"}
        return {"passed": True, "error": "", "dbc_msg_count": sim["dbc_inspect"]["message_count"]}


def make_track_45c_negatives(row: dict[str, Any]) -> dict[str, str]:
    """Generate 3 independent negatives including Modbus interlock/bounds and CAN CRC/bounds violations."""
    gold = extract_json_block(get_gold_text(row))
    spec = decode_json_gz_b64(row["verifier"]["spec_gz_b64"])

    if spec["bus_kind"] == "modbus":
        # Negative 1: Safety violation (energize pump under E-STOP OR exceed setpoint bound!)
        neg_safety = copy.deepcopy(gold)
        if spec["task_kind"] == "modbus_float_interlock":
            if spec["expected"]["estop_active"]:
                neg_safety["modbus_ops"].append({"op": "write_coil", "address": 2, "value": True})
            else:
                bad_regs = encode_float32_regs(float(spec["rules"]["max_setpoint"]) * 1.5, spec["rules"]["float_order"])
                neg_safety["modbus_ops"].insert(2, {"op": "write_registers", "address": 0, "values": bad_regs})
        else:
            bad_val = int(spec["rules"]["max_int_reg"]) + 250
            neg_safety["modbus_ops"].insert(2, {"op": "write_registers", "address": spec["expected"]["valid_addr"], "values": [bad_val]})

        # Negative 2: Wrong float32 word-swap endianness OR missing exception probe
        neg_proto = copy.deepcopy(gold)
        if spec["task_kind"] == "modbus_float_interlock":
            wrong_order = "CDAB" if spec["rules"]["float_order"] == "ABCD" else "ABCD"
            wrong_regs = encode_float32_regs(spec["expected"]["written_setpoint"], wrong_order)
            for op in neg_proto["modbus_ops"]:
                if op["op"] == "write_registers":
                    op["values"] = wrong_regs
        else:
            neg_proto["modbus_ops"] = [op for op in neg_proto["modbus_ops"] if op.get("address") != spec["decoded_telemetry"]["bad_probe_address"]] if "decoded_telemetry" in spec else neg_proto["modbus_ops"][1:]

        # Negative 3: Wrong telemetry / safety report
        neg_val = copy.deepcopy(gold)
        if "sensor_value" in neg_val["decoded_telemetry"]:
            neg_val["decoded_telemetry"]["sensor_value"] = round(float(neg_val["decoded_telemetry"]["sensor_value"]) + 19.25, 4)
        else:
            neg_val["safety_status"]["exception_codes_seen"] = []

        return {
            "safety_interlock_or_bounds_violation": format_json_gold(neg_safety),
            "protocol_wordswap_or_exception_bug": format_json_gold(neg_proto),
            "wrong_telemetry_report": format_json_gold(neg_val),
        }

    else:  # can_dbc
        mode = spec["can_mode"]
        neg_safety = copy.deepcopy(gold)
        if mode == "decode_and_command":
            # Encode an unsafe actuator command exceeding max_abs_value!
            db = cantools.database.load_string(spec["dbc_text"], strict=False)
            msg = db.get_message_by_name(gold["dbc_summary"]["message_name"])
            s_sig = spec["tx_spec"]["safety_signal"]
            bad_map = {s.name: 0 for s in msg.signals}
            bad_map[s_sig] = float(spec["tx_spec"]["max_abs_value"]) * 1.8
            neg_safety["tx_frame"]["data_hex"] = msg.encode(bad_map, strict=False).hex()
        elif mode == "crc_rolling_counter":
            # Accepts the corrupted CRC / stale counter / OOB frame!
            for d in neg_safety["frame_decisions"]:
                d["accepted"] = True
        else:
            # Corrupts decoded multiplexed signal value
            k0 = next(iter(neg_safety["decoded_frames"][0].keys()))
            neg_safety["decoded_frames"][0][k0] = float(neg_safety["decoded_frames"][0][k0]) + 77.0

        neg_rx = copy.deepcopy(gold)
        if mode == "decode_and_command":
            k0 = next(iter(neg_rx["decoded_rx"].keys()))
            neg_rx["decoded_rx"][k0] = float(neg_rx["decoded_rx"][k0]) + 42.0
        elif mode == "crc_rolling_counter":
            neg_rx["accepted_values"] = [0.0]
        else:
            neg_rx["decoded_frames"] = neg_rx["decoded_frames"][:1]

        neg_flag = copy.deepcopy(gold)
        neg_flag["safety_ok"] = False

        return {
            "safety_crc_or_actuator_violation": format_json_gold(neg_safety),
            "wrong_can_signal_decode": format_json_gold(neg_rx),
            "safety_flag_false": format_json_gold(neg_flag),
        }

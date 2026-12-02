#!/usr/bin/env python3
"""Track A specs for Wave 34 (`wave34-network-protocol-codec`):
Real-OSS Network Protocol & Binary/Wire Framing across 6 languages
(Go, Rust, C, Python, TypeScript, Erlang) — 60 train / 12 eval = 72 rows
across 18 strictly disjoint permissive OSS repos (12 train + 6 eval).
"""

from __future__ import annotations

from typing import Any

from wave34_systems_protocols_security import (
    TRACK_A_NAME,
    build_bugfix_row,
    build_exec_row,
    read_repo_file,
)


def _safe_add(
    bucket: list[dict[str, Any]],
    errors: list[dict[str, str]],
    task_id: str,
    fn,
) -> None:
    try:
        bucket.append(fn())
    except Exception as exc:
        errors.append({"task_id": task_id, "error": f"{type(exc).__name__}: {exc}"})


# ===========================================================================
# GO (10 train + 2 eval): lobaro/slip, spy16/radio, zeebo/bencode (eval)
# ===========================================================================

def _build_go_track_a(train: list[dict[str, Any]], eval_: list[dict[str, Any]], errors: list[dict[str, str]]) -> None:
    # --- Train Repo 1: lobaro/slip (MIT) — SLIP RFC 1055 + CRC16-FCS + SLIPMUX (5 tasks: 3 exec, 2 bugfix) ---
    repo1 = "lobaro/slip"
    slip_go = read_repo_file("go", repo1, "slip.go")
    fcs_go = read_repo_file("go", repo1, "fcs.go")
    mux_go = read_repo_file("go", repo1, "slipmux.go")
    go_mod = "module wave34slip\n\ngo 1.24\n"

    def slip_ws(main_go: str) -> dict[str, str]:
        return {
            "go.mod": go_mod,
            "slip/slip.go": slip_go,
            "slip/fcs.go": fcs_go,
            "slip/slipmux.go": mux_go,
            "cmd/main.go": main_go,
        }

    # A-go-01 (exec): SLIP byte-stuffing & multi-packet fragmented framing
    _safe_add(train, errors, "w34_a_go_slip_01", lambda: build_exec_row(
        task_id="w34_a_go_slip_01",
        split="train",
        track=TRACK_A_NAME,
        language="go",
        oss_repo=repo1,
        oss_files=["slip.go", "fcs.go", "slipmux.go"],
        workspace_files=slip_ws("""package main

import (
\t"bytes"
\t"encoding/hex"
\t"encoding/json"
\t"fmt"
\t"wave34slip/slip"
)

func main() {
\tvar wire bytes.Buffer
\tw := slip.NewWriter(&wire)
\tpayloads := [][]byte{
\t\t{0x01, 0xC0, 0x02},
\t\t{0xDB, 0xDC, 0xDD, 0xC0},
\t\t{0xAA, 0xBB},
\t}
\tfor _, p := range payloads {
\t\tif err := w.WritePacket(p); err != nil {
\t\t\tpanic(err)
\t\t}
\t}
\tr := slip.NewReader(bytes.NewReader(wire.Bytes()))
\tdecoded := []string{}
\tprefixes := []bool{}
\tfor range payloads {
\t\tpkt, isPref, err := r.ReadPacket()
\t\tif err != nil {
\t\t\tpanic(err)
\t\t}
\t\tdecoded = append(decoded, hex.EncodeToString(pkt))
\t\tprefixes = append(prefixes, isPref)
\t}
\tout := map[string]any{
\t\t"wire_hex":     hex.EncodeToString(wire.Bytes()),
\t\t"wire_len":     wire.Len(),
\t\t"decoded_hex":  decoded,
\t\t"is_prefixes":  prefixes,
\t\t"packet_count": len(decoded),
\t}
\tb, _ := json.Marshal(out)
\tfmt.Println(string(b))
}
"""),
        run_config={"go_pkg": "./cmd"},
        schema_description='JSON object with keys `wire_hex` (string), `wire_len` (int), `decoded_hex` (list of hex strings), `is_prefixes` (list of bools), `packet_count` (int).',
        subtopic="slip_framing",
    ))

    # A-go-02 (exec): CRC16-FCS append/check/tamper detection
    _safe_add(train, errors, "w34_a_go_slip_02", lambda: build_exec_row(
        task_id="w34_a_go_slip_02",
        split="train",
        track=TRACK_A_NAME,
        language="go",
        oss_repo=repo1,
        oss_files=["fcs.go"],
        workspace_files={
            "go.mod": go_mod,
            "slip/fcs.go": fcs_go,
            "cmd/main.go": """package main

import (
\t"encoding/hex"
\t"encoding/json"
\t"fmt"
\t"wave34slip/slip"
)

func main() {
\tmsg := []byte("HELLO-SLIP-1055")
\tfcs := slip.CalcFcs16(msg)
\tframed := slip.AppendFcs16(append([]byte(nil), msg...), fcs)
\tokOrig := slip.CheckFsc16(framed)
\ttampered := append([]byte(nil), framed...)
\ttampered[3] ^= 0x01
\tokTampered := slip.CheckFsc16(tampered)
\tstripped := string(slip.RemoveFcs16(framed))
\tpart1 := slip.CalcFcs16WithInit(slip.FCS_INITIAL, msg[:6])
\tpart2 := slip.CalcFcs16WithInit(part1, msg[6:])
\tout := map[string]any{
\t\t"fcs_hex":       fmt.Sprintf("%04x", fcs),
\t\t"framed_hex":    hex.EncodeToString(framed),
\t\t"check_valid":   okOrig,
\t\t"check_tamper":  okTampered,
\t\t"stripped":      stripped,
\t\t"chunked_equal": part2 == fcs,
\t}
\tb, _ := json.Marshal(out)
\tfmt.Println(string(b))
}
""",
        },
        run_config={"go_pkg": "./cmd"},
        schema_description='JSON object with keys `fcs_hex` (string), `framed_hex` (string), `check_valid` (bool), `check_tamper` (bool), `stripped` (string), `chunked_equal` (bool).',
        subtopic="crc16_fcs",
    ))

    # A-go-03 (exec): SLIPMUX frame multiplexing & invalid frame rejection
    _safe_add(train, errors, "w34_a_go_slip_03", lambda: build_exec_row(
        task_id="w34_a_go_slip_03",
        split="train",
        track=TRACK_A_NAME,
        language="go",
        oss_repo=repo1,
        oss_files=["slip.go", "fcs.go", "slipmux.go"],
        workspace_files=slip_ws("""package main

import (
\t"bytes"
\t"encoding/hex"
\t"encoding/json"
\t"fmt"
\t"wave34slip/slip"
)

func main() {
\tvar buf bytes.Buffer
\tmw := slip.NewSlipMuxWriter(&buf)
\t_ = mw.WritePacket(slip.FRAME_DIAGNOSTIC, []byte("diag:ok"))
\t_ = mw.WritePacket(slip.FRAME_COAP, []byte{0x40, 0x01, 0xC0, 0xDB})
\tmr := slip.NewSlipMuxReader(bytes.NewReader(buf.Bytes()))
\tp1, t1, e1 := mr.ReadPacket()
\tp2, t2, e2 := mr.ReadPacket()
\t// Feed corrupted FCS COAP frame followed by a valid diagnostic frame:
\t// SlipMuxReader skips invalid-FCS CoAP frames and delivers the next valid frame.
\tvar bad bytes.Buffer
\tsw := slip.NewWriter(&bad)
\t_ = sw.WritePacket([]byte{slip.FRAME_COAP, 0x40, 0x01, 0x02, 0x03, 0x00, 0x00})
\t_ = sw.WritePacket([]byte{slip.FRAME_DIAGNOSTIC, 'r', 'e', 'c', 'o', 'v', 'e', 'r'})
\tp3, t3, e3 := slip.NewSlipMuxReader(bytes.NewReader(bad.Bytes())).ReadPacket()
\tout := map[string]any{
\t\t"p1_text":      string(p1),
\t\t"p1_type":      int(t1),
\t\t"p1_ok":        e1 == nil,
\t\t"p2_hex":       hex.EncodeToString(p2),
\t\t"p2_type":      int(t2),
\t\t"p2_ok":        e2 == nil,
\t\t"bad_skipped":  e3 == nil && t3 == slip.FRAME_DIAGNOSTIC && string(p3) == "recover",
\t\t"is_ipv4_0x45": slip.IsIpv4Frame(0x45),
\t\t"is_ipv6_0x60": slip.IsIpv6Frame(0x60),
\t}
\tb, _ := json.Marshal(out)
\tfmt.Println(string(b))
}
"""),
        run_config={"go_pkg": "./cmd"},
        schema_description='JSON object with keys `p1_text` (string), `p1_type` (int), `p1_ok` (bool), `p2_hex` (string), `p2_type` (int), `p2_ok` (bool), `bad_skipped` (bool), `is_ipv4_0x45` (bool), `is_ipv6_0x60` (bool).',
        subtopic="slipmux_framing",
    ))

    # A-go-04 (bugfix): SLIP ESC_END / ESC_ESC escaping defect in slip.go
    _safe_add(train, errors, "w34_a_go_slip_04_bf", lambda: build_bugfix_row(
        task_id="w34_a_go_slip_04_bf",
        split="train",
        track=TRACK_A_NAME,
        language="go",
        oss_repo=repo1,
        oss_files=["slip.go"],
        clean_workspace_files={
            "go.mod": go_mod,
            "slip/slip.go": slip_go,
            "cmd/main.go": """package main

import (
\t"bytes"
\t"fmt"
\t"os"
\t"wave34slip/slip"
)

func main() {
\tvar wire bytes.Buffer
\tw := slip.NewWriter(&wire)
\tsamples := [][]byte{
\t\t{0x01, 0xC0, 0xDB, 0x02},
\t\t{0xDB, 0xC0, 0xDC, 0xDD},
\t}
\tfor _, s := range samples {
\t\tif err := w.WritePacket(s); err != nil {
\t\t\tfmt.Println("write err:", err)
\t\t\tos.Exit(1)
\t\t}
\t}
\tr := slip.NewReader(bytes.NewReader(wire.Bytes()))
\tfor i, want := range samples {
\t\tgot, isPref, err := r.ReadPacket()
\t\tif err != nil || isPref || !bytes.Equal(got, want) {
\t\t\tfmt.Printf("case %d mismatch: got=%x want=%x isPref=%v err=%v\\n", i, got, want, isPref, err)
\t\t\tos.Exit(1)
\t\t}
\t}
\tfmt.Println("WAVE34_PASS")
}
""",
        },
        bug_file="slip/slip.go",
        bug_old="\t\tcase ESC:\n\t\t\tif err := buf.WriteByte(ESC); err != nil {\n\t\t\t\treturn err\n\t\t\t}\n\t\t\tif err := buf.WriteByte(ESC_ESC); err != nil {",
        bug_new="\t\tcase ESC:\n\t\t\tif err := buf.WriteByte(ESC); err != nil {\n\t\t\t\treturn err\n\t\t\t}\n\t\t\tif err := buf.WriteByte(ESC_END); err != nil {",
        run_config={"go_pkg": "./cmd"},
        subtopic="slip_escape_bugfix",
    ))

    # A-go-05 (bugfix): FCS16 complement/endian bug in fcs.go
    _safe_add(train, errors, "w34_a_go_slip_05_bf", lambda: build_bugfix_row(
        task_id="w34_a_go_slip_05_bf",
        split="train",
        track=TRACK_A_NAME,
        language="go",
        oss_repo=repo1,
        oss_files=["fcs.go"],
        clean_workspace_files={
            "go.mod": go_mod,
            "slip/fcs.go": fcs_go,
            "cmd/main.go": """package main

import (
\t"fmt"
\t"os"
\t"wave34slip/slip"
)

func main() {
\tfor _, s := range []string{"alpha", "beta-1234", "frame-payload"} {
\t\tb := []byte(s)
\t\tfcs := slip.CalcFcs16(b)
\t\tframed := slip.AppendFcs16(append([]byte(nil), b...), fcs)
\t\tif !slip.CheckFsc16(framed) {
\t\t\tfmt.Printf("FCS check failed for %q (framed=%x)\\n", s, framed)
\t\t\tos.Exit(1)
\t\t}
\t\tframed[0] ^= 0xFF
\t\tif slip.CheckFsc16(framed) {
\t\t\tfmt.Printf("Tampered frame passed FCS for %q\\n", s)
\t\t\tos.Exit(1)
\t\t}
\t}
\tfmt.Println("WAVE34_PASS")
}
""",
        },
        bug_file="slip/fcs.go",
        bug_old="\tfcs ^= 0xffff                                 // complement\n\tdata = append(data, byte(fcs&uint16(0x00ff))) /* least significant byte first */\n\tdata = append(data, byte((fcs>>8)&uint16(0x00ff)))",
        bug_new="\tfcs ^= 0xffff                                 // complement\n\tdata = append(data, byte((fcs>>8)&uint16(0x00ff))) /* least significant byte first */\n\tdata = append(data, byte(fcs&uint16(0x00ff)))",
        run_config={"go_pkg": "./cmd"},
        subtopic="fcs16_endian_bugfix",
    ))

    # --- Train Repo 2: spy16/radio (MIT) — Redis RESP protocol parser/writer (5 tasks: 2 exec, 3 bugfix) ---
    repo2 = "spy16/radio"
    r_reader = read_repo_file("go", repo2, "reader.go")
    r_value = read_repo_file("go", repo2, "value.go")
    r_writer = read_repo_file("go", repo2, "writer.go")
    radio_mod = "module wave34radio\n\ngo 1.24\n"

    def radio_ws(main_go: str) -> dict[str, str]:
        return {
            "go.mod": radio_mod,
            "radio/reader.go": r_reader,
            "radio/value.go": r_value,
            "radio/writer.go": r_writer,
            "cmd/main.go": main_go,
        }

    # A-go-06 (exec): RESP client mode decoding all 5 types + fragmented chunked reader
    _safe_add(train, errors, "w34_a_go_radio_06", lambda: build_exec_row(
        task_id="w34_a_go_radio_06",
        split="train",
        track=TRACK_A_NAME,
        language="go",
        oss_repo=repo2,
        oss_files=["reader.go", "value.go", "writer.go"],
        workspace_files=radio_ws("""package main

import (
\t"encoding/json"
\t"fmt"
\t"io"
\t"wave34radio/radio"
)

type chunkReader struct {
\tdata []byte
\tpos  int
\tstep int
}

func (c *chunkReader) Read(p []byte) (int, error) {
\tif c.pos >= len(c.data) {
\t\treturn 0, io.EOF
\t}
\tn := c.step
\tif n > len(p) {
\t\tn = len(p)
\t}
\tif c.pos+n > len(c.data) {
\t\tn = len(c.data) - c.pos
\t}
\tcopy(p, c.data[c.pos:c.pos+n])
\tc.pos += n
\treturn n, nil
}

func main() {
\tstream := "+PONG\\r\\n-ERR bad\\r\\n:-42\\r\\n$-1\\r\\n*2\\r\\n+OK\\r\\n:7\\r\\n"
\trd := radio.NewReaderSize(&chunkReader{data: []byte(stream), step: 3}, false, 16)
\ttypes := []string{}
\tvals := []string{}
\tfor i := 0; i < 5; i++ {
\t\tv, err := rd.Read()
\t\tif err != nil {
\t\t\tpanic(err)
\t\t}
\t\tswitch x := v.(type) {
\t\tcase radio.SimpleStr:
\t\t\ttypes = append(types, "simple")
\t\t\tvals = append(vals, string(x))
\t\tcase radio.ErrorStr:
\t\t\ttypes = append(types, "error")
\t\t\tvals = append(vals, string(x))
\t\tcase radio.Integer:
\t\t\ttypes = append(types, "int")
\t\t\tvals = append(vals, x.String())
\t\tcase *radio.BulkStr:
\t\t\tif x.IsNil() {
\t\t\t\ttypes = append(types, "nil_bulk")
\t\t\t\tvals = append(vals, "<nil>")
\t\t\t} else {
\t\t\t\ttypes = append(types, "bulk")
\t\t\t\tvals = append(vals, string(x.Value))
\t\t\t}
\t\tcase *radio.Array:
\t\t\ttypes = append(types, "array")
\t\t\tvals = append(vals, fmt.Sprintf("len=%d:%s:%s", len(x.Items), string(x.Items[0].(radio.SimpleStr)), x.Items[1].(radio.Integer).String()))
\t\t}
\t}
\tout := map[string]any{"types": types, "vals": vals, "count": len(types)}
\tb, _ := json.Marshal(out)
\tfmt.Println(string(b))
}
"""),
        run_config={"go_pkg": "./cmd"},
        schema_description='JSON object with keys `types` (list of strings), `vals` (list of strings), `count` (int).',
        subtopic="resp_chunked_decode",
    ))

    # A-go-07 (exec): RESP serialization roundtrip & server-mode FixedBuffer overflow check
    _safe_add(train, errors, "w34_a_go_radio_07", lambda: build_exec_row(
        task_id="w34_a_go_radio_07",
        split="train",
        track=TRACK_A_NAME,
        language="go",
        oss_repo=repo2,
        oss_files=["reader.go", "value.go", "writer.go"],
        workspace_files=radio_ws("""package main

import (
\t"bytes"
\t"encoding/json"
\t"fmt"
\t"strings"
\t"wave34radio/radio"
)

func main() {
\tvar buf bytes.Buffer
\tw := radio.NewWriter(&buf)
\tarr := &radio.Array{Items: []radio.Value{
\t\t&radio.BulkStr{Value: []byte("SET")},
\t\t&radio.BulkStr{Value: []byte("user:7")},
\t\t&radio.BulkStr{Value: []byte("active")},
\t}}
\tn, err := w.Write(arr)
\tif err != nil {
\t\tpanic(err)
\t}
\tnilArr := (&radio.Array{Items: nil}).Serialize()
\trdSmall := radio.NewReaderSize(strings.NewReader("*1\\r\\n$20\\r\\n01234567890123456789\\r\\n"), true, 8)
\trdSmall.FixedBuffer = true
\t_, bufErr := rdSmall.Read()
\tout := map[string]any{
\t\t"written_bytes": n,
\t\t"wire":          buf.String(),
\t\t"nil_array":     nilArr,
\t\t"fixed_overflow": bufErr == radio.ErrBufferFull,
\t}
\tb, _ := json.Marshal(out)
\tfmt.Println(string(b))
}
"""),
        run_config={"go_pkg": "./cmd"},
        schema_description='JSON object with keys `written_bytes` (int), `wire` (string), `nil_array` (string), `fixed_overflow` (bool).',
        subtopic="resp_serialize_buffer_limit",
    ))

    # A-go-08 (bugfix): BulkStr nil serialization bug in value.go
    _safe_add(train, errors, "w34_a_go_radio_08_bf", lambda: build_bugfix_row(
        task_id="w34_a_go_radio_08_bf",
        split="train",
        track=TRACK_A_NAME,
        language="go",
        oss_repo=repo2,
        oss_files=["value.go"],
        clean_workspace_files={
            "go.mod": radio_mod,
            "radio/value.go": r_value,
            "cmd/main.go": """package main

import (
\t"fmt"
\t"os"
\t"wave34radio/radio"
)

func main() {
\tnilBulk := (&radio.BulkStr{Value: nil}).Serialize()
\tif nilBulk != "$-1\\r\\n" {
\t\tfmt.Printf("nil bulk mismatch: got=%q want=%q\\n", nilBulk, "$-1\\r\\n")
\t\tos.Exit(1)
\t}
\temptyBulk := (&radio.BulkStr{Value: []byte{}}).Serialize()
\tif emptyBulk != "$0\\r\\n\\r\\n" {
\t\tfmt.Printf("empty bulk mismatch: got=%q\\n", emptyBulk)
\t\tos.Exit(1)
\t}
\tgot := (&radio.BulkStr{Value: []byte("redis")}).Serialize()
\tif got != "$5\\r\\nredis\\r\\n" {
\t\tfmt.Printf("bulk mismatch: got=%q\\n", got)
\t\tos.Exit(1)
\t}
\tfmt.Println("WAVE34_PASS")
}
""",
        },
        bug_file="radio/value.go",
        bug_old='\tif bs.Value == nil {\n\t\treturn "$-1\\r\\n"\n\t}',
        bug_new='\tif bs.Value == nil {\n\t\treturn "$0\\r\\n\\r\\n"\n\t}',
        run_config={"go_pkg": "./cmd"},
        subtopic="resp_nil_bulk_bugfix",
    ))

    # A-go-09 (bugfix): RESP integer negative sign bug in reader.go
    _safe_add(train, errors, "w34_a_go_radio_09_bf", lambda: build_bugfix_row(
        task_id="w34_a_go_radio_09_bf",
        split="train",
        track=TRACK_A_NAME,
        language="go",
        oss_repo=repo2,
        oss_files=["reader.go", "value.go"],
        clean_workspace_files={
            "go.mod": radio_mod,
            "radio/reader.go": r_reader,
            "radio/value.go": r_value,
            "cmd/main.go": """package main

import (
\t"fmt"
\t"os"
\t"strings"
\t"wave34radio/radio"
)

func main() {
\trd := radio.NewReader(strings.NewReader(":-17\\r\\n:0\\r\\n:99\\r\\n"), false)
\twants := []int{-17, 0, 99}
\tfor _, w := range wants {
\t\tv, err := rd.Read()
\t\tif err != nil {
\t\t\tfmt.Println("read err:", err)
\t\t\tos.Exit(1)
\t\t}
\t\tif int(v.(radio.Integer)) != w {
\t\t\tfmt.Printf("got %d want %d\\n", v, w)
\t\t\tos.Exit(1)
\t\t}
\t}
\tfmt.Println("WAVE34_PASS")
}
""",
        },
        bug_file="radio/reader.go",
        bug_old="\t\t\tif b == '-' {\n\t\t\t\tsign = -1\n\t\t\t\tcontinue\n\t\t\t}",
        bug_new="\t\t\tif b == '-' {\n\t\t\t\tsign = 1\n\t\t\t\tcontinue\n\t\t\t}",
        run_config={"go_pkg": "./cmd"},
        subtopic="resp_negative_int_bugfix",
    ))

    # A-go-10 (bugfix): RESP simple string prefix skip bug in reader.go
    _safe_add(train, errors, "w34_a_go_radio_10_bf", lambda: build_bugfix_row(
        task_id="w34_a_go_radio_10_bf",
        split="train",
        track=TRACK_A_NAME,
        language="go",
        oss_repo=repo2,
        oss_files=["reader.go", "value.go"],
        clean_workspace_files={
            "go.mod": radio_mod,
            "radio/reader.go": r_reader,
            "radio/value.go": r_value,
            "cmd/main.go": """package main

import (
\t"fmt"
\t"os"
\t"strings"
\t"wave34radio/radio"
)

func main() {
\trd := radio.NewReader(strings.NewReader("+OK\\r\\n-ERR nope\\r\\n"), false)
\tv1, err := rd.Read()
\tif err != nil || string(v1.(radio.SimpleStr)) != "OK" {
\t\tfmt.Printf("simple mismatch: got=%v err=%v\\n", v1, err)
\t\tos.Exit(1)
\t}
\tv2, err := rd.Read()
\tif err != nil || string(v2.(radio.ErrorStr)) != "ERR nope" {
\t\tfmt.Printf("errstr mismatch: got=%v err=%v\\n", v2, err)
\t\tos.Exit(1)
\t}
\tfmt.Println("WAVE34_PASS")
}
""",
        },
        bug_file="radio/reader.go",
        bug_old="func (rd *Reader) readSimpleStr() (SimpleStr, error) {\n\trd.start++ // skip over '+'",
        bug_new="func (rd *Reader) readSimpleStr() (SimpleStr, error) {\n\t// forgot to skip '+'",
        run_config={"go_pkg": "./cmd"},
        subtopic="resp_prefix_skip_bugfix",
    ))

    # --- Eval Repo: zeebo/bencode (MIT) — Go Bencode encoder/decoder (2 tasks: 1 exec, 1 bugfix) ---
    repo3 = "zeebo/bencode"
    z_dec = read_repo_file("go", repo3, "decode.go")
    z_enc = read_repo_file("go", repo3, "encode.go")
    z_raw = read_repo_file("go", repo3, "raw.go")
    z_tag = read_repo_file("go", repo3, "tag.go")
    z_tr = read_repo_file("go", repo3, "tracer.go")
    z_mod = "module wave34benc\n\ngo 1.24\n"

    def zeebo_ws(main_go: str) -> dict[str, str]:
        return {
            "go.mod": z_mod,
            "bencode/decode.go": z_dec,
            "bencode/encode.go": z_enc,
            "bencode/raw.go": z_raw,
            "bencode/tag.go": z_tag,
            "bencode/tracer.go": z_tr,
            "cmd/main.go": main_go,
        }

    # A-go-eval-01 (exec): Bencode struct roundtrip + unordered dict key rejection
    _safe_add(eval_, errors, "w34_a_go_zeebo_eval_01", lambda: build_exec_row(
        task_id="w34_a_go_zeebo_eval_01",
        split="eval",
        track=TRACK_A_NAME,
        language="go",
        oss_repo=repo3,
        oss_files=["decode.go", "encode.go", "raw.go", "tag.go", "tracer.go"],
        workspace_files=zeebo_ws("""package main

import (
\t"encoding/json"
\t"fmt"
\t"strings"
\t"wave34benc/bencode"
)

type Meta struct {
\tName  string `bencode:"name"`
\tPort  int    `bencode:"port"`
\tPeers []int  `bencode:"peers"`
}

func main() {
\tin := Meta{Name: "node-a", Port: 6881, Peers: []int{10, -2, 0}}
\twire, err := bencode.EncodeString(in)
\tif err != nil {
\t\tpanic(err)
\t}
\tvar decoded Meta
\tif err := bencode.DecodeString(wire, &decoded); err != nil {
\t\tpanic(err)
\t}
\tdec := bencode.NewDecoder(strings.NewReader("d1:bi1e1:ai2ee"))
\tdec.SetFailOnUnorderedKeys(true)
\tvar m map[string]int
\tunorderedErr := dec.Decode(&m)
\tout := map[string]any{
\t\t"wire":               wire,
\t\t"decoded_name":       decoded.Name,
\t\t"decoded_port":       decoded.Port,
\t\t"decoded_peers":      decoded.Peers,
\t\t"unordered_rejected": unorderedErr != nil,
\t}
\tb, _ := json.Marshal(out)
\tfmt.Println(string(b))
}
"""),
        run_config={"go_pkg": "./cmd"},
        schema_description='JSON object with keys `wire` (string), `decoded_name` (string), `decoded_port` (int), `decoded_peers` (list of ints), `unordered_rejected` (bool).',
        subtopic="bencode_canonical_roundtrip",
    ))

    # A-go-eval-02 (bugfix): Bencode canonical key sorting defect in encode.go
    _safe_add(eval_, errors, "w34_a_go_zeebo_eval_02_bf", lambda: build_bugfix_row(
        task_id="w34_a_go_zeebo_eval_02_bf",
        split="eval",
        track=TRACK_A_NAME,
        language="go",
        oss_repo=repo3,
        oss_files=["decode.go", "encode.go", "raw.go", "tag.go", "tracer.go"],
        clean_workspace_files=zeebo_ws("""package main

import (
\t"fmt"
\t"os"
\t"wave34benc/bencode"
)

func main() {
\tm := map[string]int{"zeta": 1, "alpha": 2, "mid": 3}
\twire, err := bencode.EncodeString(m)
\tif err != nil {
\t\tfmt.Println("encode err:", err)
\t\tos.Exit(1)
\t}
\twant := "d5:alphai2e3:midi3e4:zetai1ee"
\tif wire != want {
\t\tfmt.Printf("wire mismatch: got=%q want=%q\\n", wire, want)
\t\tos.Exit(1)
\t}
\tfmt.Println("WAVE34_PASS")
}
"""),
        bug_file="bencode/encode.go",
        bug_old="func (p sortValues) Less(i, j int) bool { return p[i].String() < p[j].String() }",
        bug_new="func (p sortValues) Less(i, j int) bool { return p[i].String() > p[j].String() }",
        run_config={"go_pkg": "./cmd"},
        subtopic="bencode_key_sort_bugfix",
    ))


# ===========================================================================
# RUST (10 train + 2 eval): paritytech/unsigned-varint, Dirbaio/rcobs,
#                           mvertescher/serial-line-ip-rs (eval)
# ===========================================================================

def _build_rust_track_a(train: list[dict[str, Any]], eval_: list[dict[str, Any]], errors: list[dict[str, str]]) -> None:
    # --- Train Repo 1: paritytech/unsigned-varint (MIT) — LEB128 varint (5 tasks: 3 exec, 2 bugfix) ---
    repo1 = "paritytech/unsigned-varint"
    uv_lib = read_repo_file("rust", repo1, "src/lib.rs")
    uv_enc = read_repo_file("rust", repo1, "src/encode.rs")
    uv_dec = read_repo_file("rust", repo1, "src/decode.rs")

    def uv_ws(main_rs: str) -> dict[str, str]:
        return {
            "lib/lib.rs": uv_lib,
            "lib/encode.rs": uv_enc,
            "lib/decode.rs": uv_dec,
            "src/main.rs": main_rs,
        }

    uv_cfg = {
        "entry": "src/main.rs",
        "rust_edition": "2021",
        "rust_lib_entry": "lib/lib.rs",
        "rust_lib_name": "unsigned_varint",
        "rust_lib_edition": "2018",
    }

    # A-rs-01 (exec): Multi-width LEB128 encode + stream decode
    _safe_add(train, errors, "w34_a_rs_varint_01", lambda: build_exec_row(
        task_id="w34_a_rs_varint_01",
        split="train",
        track=TRACK_A_NAME,
        language="rust",
        oss_repo=repo1,
        oss_files=["src/lib.rs", "src/encode.rs", "src/decode.rs"],
        workspace_files=uv_ws("""use unsigned_varint::{decode, encode};

fn hex(bs: &[u8]) -> String {
    bs.iter().map(|b| format!("{:02x}", b)).collect()
}

fn main() {
    let vals: [u64; 5] = [0, 127, 128, 16384, 300_000];
    let mut wire = Vec::new();
    let mut lengths = Vec::new();
    for &v in &vals {
        let mut buf = encode::u64_buffer();
        let enc = encode::u64(v, &mut buf);
        lengths.push(enc.len());
        wire.extend_from_slice(enc);
    }
    let mut rem: &[u8] = &wire;
    let mut decs = Vec::new();
    while !rem.is_empty() {
        let (n, rest) = decode::u64(rem).unwrap();
        decs.push(n);
        rem = rest;
    }
    println!(
        "{{\\"wire_hex\\":\\"{}\\",\\"lengths\\":{:?},\\"decoded\\":{:?},\\"exact_roundtrip\\":{}}}",
        hex(&wire), lengths, decs, decs == vals
    );
}
"""),
        run_config=uv_cfg,
        schema_description='JSON object with keys `wire_hex` (string), `lengths` (list of ints), `decoded` (list of ints), `exact_roundtrip` (bool).',
        subtopic="leb128_varint_roundtrip",
    ))

    # A-rs-02 (exec): Canonical/minimal encoding, overflow, and insufficient byte rejection
    _safe_add(train, errors, "w34_a_rs_varint_02", lambda: build_exec_row(
        task_id="w34_a_rs_varint_02",
        split="train",
        track=TRACK_A_NAME,
        language="rust",
        oss_repo=repo1,
        oss_files=["src/lib.rs", "src/encode.rs", "src/decode.rs"],
        workspace_files=uv_ws("""use unsigned_varint::decode::{self, Error};

fn tag(r: Result<(u16, &[u8]), Error>) -> &'static str {
    match r {
        Ok(_) => "ok",
        Err(Error::NotMinimal) => "not_minimal",
        Err(Error::Overflow) => "overflow",
        Err(Error::Insufficient) => "insufficient",
        Err(_) => "other",
    }
}

fn main() {
    let cases: [(&str, &[u8]); 5] = [
        ("minimal_128", &[0x80, 0x01]),
        ("non_minimal_0", &[0x80, 0x00]),
        ("non_minimal_1", &[0x81, 0x00]),
        ("truncated", &[0x80, 0x80]),
        ("overflow_u16", &[0x80, 0x80, 0x80, 0x01]),
    ];
    let mut parts = Vec::new();
    for (name, bs) in cases {
        parts.push(format!("\\"{}\\":\\"{}\\"", name, tag(decode::u16(bs))));
    }
    println!("{{{}}}", parts.join(","));
}
"""),
        run_config=uv_cfg,
        schema_description='JSON object mapping `minimal_128`, `non_minimal_0`, `non_minimal_1`, `truncated`, `overflow_u16` to status strings (`ok`, `not_minimal`, `overflow`, `insufficient`).',
        subtopic="varint_error_classification",
    ))

    # A-rs-03 (exec): Prefix-framed binary packet sequence with leftover tail
    _safe_add(train, errors, "w34_a_rs_varint_03", lambda: build_exec_row(
        task_id="w34_a_rs_varint_03",
        split="train",
        track=TRACK_A_NAME,
        language="rust",
        oss_repo=repo1,
        oss_files=["src/lib.rs", "src/encode.rs", "src/decode.rs"],
        workspace_files=uv_ws("""use unsigned_varint::{decode, encode};

fn main() {
    let msgs = ["ping", "hello-varint", ""];
    let mut stream = Vec::new();
    for m in msgs {
        let mut b = encode::usize_buffer();
        stream.extend_from_slice(encode::usize(m.len(), &mut b));
        stream.extend_from_slice(m.as_bytes());
    }
    stream.extend_from_slice(&[0x05, b'a', b'b']); // truncated 4th frame

    let mut cur: &[u8] = &stream;
    let mut frames = Vec::new();
    let mut truncated = false;
    while !cur.is_empty() {
        let (len, rest) = decode::usize(cur).unwrap();
        if rest.len() < len {
            truncated = true;
            break;
        }
        frames.push(String::from_utf8(rest[..len].to_vec()).unwrap());
        cur = &rest[len..];
    }
    println!(
        "{{\\"frames\\":[{}],\\"frame_count\\":{},\\"truncated_tail\\":{},\\"remaining_bytes\\":{}}}",
        frames.iter().map(|s| format!("\\"{}\\"", s)).collect::<Vec<_>>().join(","),
        frames.len(),
        truncated,
        cur.len()
    );
}
"""),
        run_config=uv_cfg,
        schema_description='JSON object with keys `frames` (list of strings), `frame_count` (int), `truncated_tail` (bool), `remaining_bytes` (int).',
        subtopic="varint_length_prefixed_framing",
    ))

    # A-rs-04 (bugfix): NotMinimal check removed in decode.rs
    _safe_add(train, errors, "w34_a_rs_varint_04_bf", lambda: build_bugfix_row(
        task_id="w34_a_rs_varint_04_bf",
        split="train",
        track=TRACK_A_NAME,
        language="rust",
        oss_repo=repo1,
        oss_files=["src/lib.rs", "src/encode.rs", "src/decode.rs"],
        clean_workspace_files=uv_ws("""use unsigned_varint::decode::{self, Error};

fn main() {
    assert_eq!(decode::u32(&[0x00]).unwrap().0, 0);
    assert_eq!(decode::u32(&[0x80, 0x01]).unwrap().0, 128);
    assert_eq!(decode::u32(&[0x80, 0x00]), Err(Error::NotMinimal));
    assert_eq!(decode::u32(&[0x81, 0x00]), Err(Error::NotMinimal));
    println!("WAVE34_PASS");
}
"""),
        bug_file="lib/decode.rs",
        bug_old="                if b == 0 && i > 0 {\n                    // If last byte (of a multi-byte varint) is zero, it could have been \"more\n                    // minimally\" encoded by dropping that trailing zero.\n                    return Err(Error::NotMinimal);\n                }",
        bug_new="                if b == 0 && i > 10 {\n                    // If last byte (of a multi-byte varint) is zero, it could have been \"more\n                    // minimally\" encoded by dropping that trailing zero.\n                    return Err(Error::NotMinimal);\n                }",
        run_config=uv_cfg,
        subtopic="varint_minimal_check_bugfix",
    ))

    # A-rs-05 (bugfix): MSB continuation check bug in decode.rs
    _safe_add(train, errors, "w34_a_rs_varint_05_bf", lambda: build_bugfix_row(
        task_id="w34_a_rs_varint_05_bf",
        split="train",
        track=TRACK_A_NAME,
        language="rust",
        oss_repo=repo1,
        oss_files=["src/lib.rs", "src/encode.rs", "src/decode.rs"],
        clean_workspace_files=uv_ws("""use unsigned_varint::{decode, encode};

fn main() {
    for &v in &[0u32, 1, 127, 128, 255, 16384, 1_000_000] {
        let mut buf = encode::u32_buffer();
        let enc = encode::u32(v, &mut buf);
        let (dec, rest) = decode::u32(enc).expect("decode failed");
        assert_eq!(dec, v);
        assert!(rest.is_empty());
    }
    println!("WAVE34_PASS");
}
"""),
        bug_file="lib/decode.rs",
        bug_old="pub fn is_last(b: u8) -> bool {\n    b & 0x80 == 0\n}",
        bug_new="pub fn is_last(b: u8) -> bool {\n    b & 0x80 != 0\n}",
        run_config=uv_cfg,
        subtopic="varint_continuation_bit_bugfix",
    ))

    # --- Train Repo 2: Dirbaio/rcobs (MIT) — Reverse-COBS framing (5 tasks: 2 exec, 3 bugfix) ---
    repo2 = "Dirbaio/rcobs"
    rcobs_lib = read_repo_file("rust", repo2, "src/lib.rs")
    rcobs_cfg = {
        "entry": "src/main.rs",
        "rust_edition": "2021",
        "rust_lib_entry": "lib/lib.rs",
        "rust_lib_name": "rcobs",
        "rust_lib_edition": "2018",
        "rust_lib_cfgs": ['feature="std"'],
    }

    def rcobs_ws(main_rs: str) -> dict[str, str]:
        return {"lib/lib.rs": rcobs_lib, "src/main.rs": main_rs}

    # A-rs-06 (exec): Reverse-COBS encode/decode with zero-free guarantee & runs
    _safe_add(train, errors, "w34_a_rs_rcobs_06", lambda: build_exec_row(
        task_id="w34_a_rs_rcobs_06",
        split="train",
        track=TRACK_A_NAME,
        language="rust",
        oss_repo=repo2,
        oss_files=["src/lib.rs"],
        workspace_files=rcobs_ws("""fn hex(bs: &[u8]) -> String {
    bs.iter().map(|b| format!("{:02x}", b)).collect()
}

fn main() {
    let inputs: [&[u8]; 4] = [
        &[],
        &[0x00],
        &[0x11, 0x00, 0x22, 0x33],
        &[0x00, 0x00, 0x44, 0x00],
    ];
    let mut enc_hex = Vec::new();
    let mut no_zeros = true;
    let mut all_rt = true;
    for inp in inputs {
        let enc = rcobs::encode(inp);
        if enc.contains(&0u8) {
            no_zeros = false;
        }
        let dec = rcobs::decode(&enc).unwrap();
        if dec != inp {
            all_rt = false;
        }
        enc_hex.push(format!("\\"{}\\"", hex(&enc)));
    }
    let bad_zero = rcobs::decode(&[0x01, 0x00, 0x02]).is_err();
    println!(
        "{{\\"encoded_hex\\":[{}],\\"zero_free\\":{},\\"roundtrip_ok\\":{},\\"rejects_embedded_zero\\":{}}}",
        enc_hex.join(","), no_zeros, all_rt, bad_zero
    );
}
"""),
        run_config=rcobs_cfg,
        schema_description='JSON object with keys `encoded_hex` (list of hex strings), `zero_free` (bool), `roundtrip_ok` (bool), `rejects_embedded_zero` (bool).',
        subtopic="rcobs_encode_decode",
    ))

    # A-rs-07 (exec): Reverse-COBS 254-byte run boundary & malformed trailer rejection
    _safe_add(train, errors, "w34_a_rs_rcobs_07", lambda: build_exec_row(
        task_id="w34_a_rs_rcobs_07",
        split="train",
        track=TRACK_A_NAME,
        language="rust",
        oss_repo=repo2,
        oss_files=["src/lib.rs"],
        workspace_files=rcobs_ws("""fn main() {
    let run254 = vec![0x5Au8; 254];
    let run255 = vec![0x5Au8; 255];
    let e254 = rcobs::encode(&run254);
    let e255 = rcobs::encode(&run255);
    let ok254 = rcobs::decode(&e254).unwrap() == run254;
    let ok255 = rcobs::decode(&e255).unwrap() == run255;
    let bad_short = rcobs::decode(&[0x41, 0x05]).is_err();
    println!(
        "{{\\"len_254\\":{},\\"last_254\\":{},\\"len_255\\":{},\\"last_255\\":{},\\"ok_254\\":{},\\"ok_255\\":{},\\"rejects_bad_run\\":{}}}",
        e254.len(), e254[e254.len()-1], e255.len(), e255[e255.len()-1], ok254, ok255, bad_short
    );
}
"""),
        run_config=rcobs_cfg,
        schema_description='JSON object with keys `len_254` (int), `last_254` (int), `len_255` (int), `last_255` (int), `ok_254` (bool), `ok_255` (bool), `rejects_bad_run` (bool).',
        subtopic="rcobs_254_boundary",
    ))

    # A-rs-08 (bugfix): Reverse-COBS 254 run flush boundary off-by-one in lib.rs
    _safe_add(train, errors, "w34_a_rs_rcobs_08_bf", lambda: build_bugfix_row(
        task_id="w34_a_rs_rcobs_08_bf",
        split="train",
        track=TRACK_A_NAME,
        language="rust",
        oss_repo=repo2,
        oss_files=["src/lib.rs"],
        clean_workspace_files=rcobs_ws("""fn main() {
    for n in [0usize, 1, 253, 254, 255, 512] {
        let data: Vec<u8> = (0..n).map(|i| ((i % 250) + 1) as u8).collect();
        let enc = rcobs::encode(&data);
        assert!(!enc.contains(&0));
        let dec = rcobs::decode(&enc).expect("decode failed");
        assert_eq!(dec, data, "failed for len {}", n);
    }
    println!("WAVE34_PASS");
}
"""),
        bug_file="lib/lib.rs",
        bug_old="            if self.run == 254 {\n                self.w.write(0xFF)?;\n                self.run = 0;\n            }",
        bug_new="            if self.run == 253 {\n                self.w.write(0xFF)?;\n                self.run = 0;\n            }",
        run_config=rcobs_cfg,
        subtopic="rcobs_run254_bugfix",
    ))

    # A-rs-09 (bugfix): Reverse-COBS zero-byte check missing in decode
    _safe_add(train, errors, "w34_a_rs_rcobs_09_bf", lambda: build_bugfix_row(
        task_id="w34_a_rs_rcobs_09_bf",
        split="train",
        track=TRACK_A_NAME,
        language="rust",
        oss_repo=repo2,
        oss_files=["src/lib.rs"],
        clean_workspace_files=rcobs_ws("""fn main() {
    assert_eq!(rcobs::decode(&rcobs::encode(b"hi\\x00there")).unwrap(), b"hi\\x00there");
    assert!(rcobs::decode(&[0x01, 0x00]).is_err());
    assert!(rcobs::decode(&[0x00]).is_err());
    println!("WAVE34_PASS");
}
"""),
        bug_file="lib/lib.rs",
        bug_old="        let n = data[dp - 1] as usize;\n        if n == 0 {\n            return Err(MalformedError);\n        }",
        bug_new="        let n = data[dp - 1] as usize;\n        if n == 254 {\n            return Err(MalformedError);\n        }",
        run_config=rcobs_cfg,
        subtopic="rcobs_zero_reject_bugfix",
    ))

    # A-rs-10 (bugfix): Reverse-COBS end() missing final flush byte
    _safe_add(train, errors, "w34_a_rs_rcobs_10_bf", lambda: build_bugfix_row(
        task_id="w34_a_rs_rcobs_10_bf",
        split="train",
        track=TRACK_A_NAME,
        language="rust",
        oss_repo=repo2,
        oss_files=["src/lib.rs"],
        clean_workspace_files=rcobs_ws("""fn main() {
    for sample in [&b""[..], &b"abc"[..], &b"\\x00"[..], &b"a\\x00b"[..]] {
        let enc = rcobs::encode(sample);
        let dec = rcobs::decode(&enc).expect("decode failed");
        assert_eq!(dec, sample);
    }
    println!("WAVE34_PASS");
}
"""),
        bug_file="lib/lib.rs",
        bug_old="    pub fn end(&mut self) -> Result<(), W::Error> {\n        self.write(0)?;\n        Ok(())\n    }",
        bug_new="    pub fn end(&mut self) -> Result<(), W::Error> {\n        Ok(())\n    }",
        run_config=rcobs_cfg,
        subtopic="rcobs_end_run_bugfix",
    ))

    # --- Eval Repo: mvertescher/serial-line-ip-rs (MIT) — RFC 1055 SLIP (2 tasks: 1 exec, 1 bugfix) ---
    repo3 = "mvertescher/serial-line-ip-rs"
    slip_lib = read_repo_file("rust", repo3, "src/lib.rs")
    slip_enc = read_repo_file("rust", repo3, "src/encoder.rs")
    slip_dec = read_repo_file("rust", repo3, "src/decoder.rs")
    slip_err = read_repo_file("rust", repo3, "src/error.rs")
    rs_slip_cfg = {
        "entry": "src/main.rs",
        "rust_edition": "2021",
        "rust_lib_entry": "lib/lib.rs",
        "rust_lib_name": "serial_line_ip",
        "rust_lib_edition": "2018",
    }

    def rs_slip_ws(main_rs: str) -> dict[str, str]:
        return {
            "lib/lib.rs": slip_lib,
            "lib/encoder.rs": slip_enc,
            "lib/decoder.rs": slip_dec,
            "lib/error.rs": slip_err,
            "src/main.rs": main_rs,
        }

    # A-rs-eval-01 (exec): Multi-chunk SLIP encode + incremental decode across ESC boundary
    _safe_add(eval_, errors, "w34_a_rs_slip_eval_01", lambda: build_exec_row(
        task_id="w34_a_rs_slip_eval_01",
        split="eval",
        track=TRACK_A_NAME,
        language="rust",
        oss_repo=repo3,
        oss_files=["src/lib.rs", "src/encoder.rs", "src/decoder.rs", "src/error.rs"],
        workspace_files=rs_slip_ws("""use serial_line_ip::{Decoder, Encoder};

fn hex(bs: &[u8]) -> String {
    bs.iter().map(|b| format!("{:02x}", b)).collect()
}

fn main() {
    let mut enc = Encoder::new();
    let mut wire = [0u8; 32];
    let t1 = enc.encode(&[0x01, 0xC0, 0xDB], &mut wire).unwrap();
    let t2 = enc.encode(&[0x02, 0xDC], &mut wire[t1.written..]).unwrap();
    let t3 = enc.finish(&mut wire[t1.written + t2.written..]).unwrap();
    let total_wire = t1.written + t2.written + t3.written;

    let mut dec = Decoder::new();
    let mut out1 = [0u8; 16];
    let mut out2 = [0u8; 16];
    // Split wire right between ESC (0xdb) and ESC_END (0xdc)
    let (used1, o1, end1) = dec.decode(&wire[..3], &mut out1).unwrap();
    let (used2, o2, end2) = dec.decode(&wire[3..total_wire], &mut out2).unwrap();
    let mut combined = Vec::new();
    combined.extend_from_slice(o1);
    combined.extend_from_slice(o2);
    let decoded_hex = hex(&combined);
    println!(
        "{{\\"wire_hex\\":\\"{}\\",\\"wire_len\\":{},\\"chunk1_used\\":{},\\"chunk1_end\\":{},\\"chunk2_used\\":{},\\"chunk2_end\\":{},\\"decoded_hex\\":\\"{}\\"}}",
        hex(&wire[..total_wire]), total_wire, used1, end1, used2, end2, decoded_hex
    );
}
"""),
        run_config=rs_slip_cfg,
        schema_description='JSON object with keys `wire_hex` (string), `wire_len` (int), `chunk1_used` (int), `chunk1_end` (bool), `chunk2_used` (int), `chunk2_end` (bool), `decoded_hex` (string).',
        subtopic="rust_slip_split_esc",
    ))

    # A-rs-eval-02 (bugfix): SLIP Decoder ESC_ESC decode defect
    _safe_add(eval_, errors, "w34_a_rs_slip_eval_02_bf", lambda: build_bugfix_row(
        task_id="w34_a_rs_slip_eval_02_bf",
        split="eval",
        track=TRACK_A_NAME,
        language="rust",
        oss_repo=repo3,
        oss_files=["src/lib.rs", "src/encoder.rs", "src/decoder.rs", "src/error.rs"],
        clean_workspace_files=rs_slip_ws("""use serial_line_ip::{Decoder, Encoder};

fn main() {
    let payload = [0x10u8, 0xC0, 0xDB, 0xDC, 0xDD, 0x20];
    let mut wire = [0u8; 32];
    let mut enc = Encoder::new();
    let t1 = enc.encode(&payload, &mut wire).unwrap();
    let t2 = enc.finish(&mut wire[t1.written..]).unwrap();
    let mut dec = Decoder::new();
    let mut out = [0u8; 32];
    let (_, slice, is_end) = dec.decode(&wire[..t1.written + t2.written], &mut out).unwrap();
    assert!(is_end);
    assert_eq!(slice, &payload);
    println!("WAVE34_PASS");
}
"""),
        bug_file="lib/decoder.rs",
        bug_old="                    ESC_ESC => {\n                        output[out_byte] = ESC\n                    }",
        bug_new="                    ESC_ESC => {\n                        output[out_byte] = END\n                    }",
        run_config=rs_slip_cfg,
        subtopic="rust_slip_decoder_bugfix",
    ))


# ===========================================================================
# C (10 train + 2 eval): cmcqueen/cobs-c, skeeto/bencode-c, rxi/sj.h (eval)
# ===========================================================================

def _build_c_track_a(train: list[dict[str, Any]], eval_: list[dict[str, Any]], errors: list[dict[str, str]]) -> None:
    # --- Train Repo 1: cmcqueen/cobs-c (MIT) — COBS & COBS/R framing (5 tasks: 3 exec, 2 bugfix) ---
    repo1 = "cmcqueen/cobs-c"
    cobs_h = read_repo_file("c", repo1, "cobs.h")
    cobs_c = read_repo_file("c", repo1, "cobs.c")
    cobsr_h = read_repo_file("c", repo1, "cobsr.h")
    cobsr_c = read_repo_file("c", repo1, "cobsr.c")

    # A-c-01 (exec): COBS encode/decode edge vectors
    _safe_add(train, errors, "w34_a_c_cobs_01", lambda: build_exec_row(
        task_id="w34_a_c_cobs_01",
        split="train",
        track=TRACK_A_NAME,
        language="c",
        oss_repo=repo1,
        oss_files=["cobs.h", "cobs.c"],
        workspace_files={
            "cobs.h": cobs_h,
            "cobs.c": cobs_c,
            "main.c": r"""#include <stdio.h>
#include <string.h>
#include "cobs.h"

static void print_hex(const uint8_t *b, size_t n) {
    putchar('"');
    for (size_t i = 0; i < n; i++) printf("%02x", b[i]);
    putchar('"');
}

int main(void) {
    const uint8_t s1[] = {0x00};
    const uint8_t s2[] = {0x11, 0x22, 0x00, 0x33};
    const uint8_t s3[] = {0x00, 0x00, 0x01};
    const uint8_t *srcs[3] = {s1, s2, s3};
    size_t lens[3] = {1, 4, 3};
    uint8_t enc[64], dec[64];
    int all_ok = 1;
    printf("{\"encoded\":[");
    for (int i = 0; i < 3; i++) {
        cobs_encode_result er = cobs_encode(enc, sizeof(enc), srcs[i], lens[i]);
        cobs_decode_result dr = cobs_decode(dec, sizeof(dec), enc, er.out_len);
        if (er.status != COBS_ENCODE_OK || dr.status != COBS_DECODE_OK ||
            dr.out_len != lens[i] || memcmp(dec, srcs[i], lens[i]) != 0) all_ok = 0;
        if (i) putchar(',');
        print_hex(enc, er.out_len);
    }
    const uint8_t bad[] = {0x05, 0x11, 0x22};
    cobs_decode_result br = cobs_decode(dec, sizeof(dec), bad, sizeof(bad));
    printf("],\"roundtrip_ok\":%s,\"short_status\":%d}\n",
           all_ok ? "true" : "false", (int)br.status);
    return 0;
}
""",
        },
        run_config={"c_sources": ["cobs.c", "main.c"], "entry": "main.c"},
        schema_description='JSON object with keys `encoded` (list of 3 hex strings), `roundtrip_ok` (bool), `short_status` (int).',
        subtopic="cobs_encode_decode",
    ))

    # A-c-02 (exec): COBS/R reduced-overhead framing vs standard COBS
    _safe_add(train, errors, "w34_a_c_cobs_02", lambda: build_exec_row(
        task_id="w34_a_c_cobs_02",
        split="train",
        track=TRACK_A_NAME,
        language="c",
        oss_repo=repo1,
        oss_files=["cobs.h", "cobs.c", "cobsr.h", "cobsr.c"],
        workspace_files={
            "cobs.h": cobs_h,
            "cobs.c": cobs_c,
            "cobsr.h": cobsr_h,
            "cobsr.c": cobsr_c,
            "main.c": r"""#include <stdio.h>
#include <string.h>
#include "cobs.h"
#include "cobsr.h"

static void print_hex(const uint8_t *b, size_t n) {
    putchar('"');
    for (size_t i = 0; i < n; i++) printf("%02x", b[i]);
    putchar('"');
}

int main(void) {
    const uint8_t msg[] = {0x11, 0x22, 0x00, 0x33, 0x44};
    uint8_t e1[32], e2[32], d2[32];
    cobs_encode_result r1 = cobs_encode(e1, sizeof(e1), msg, sizeof(msg));
    cobsr_encode_result r2 = cobsr_encode(e2, sizeof(e2), msg, sizeof(msg));
    cobsr_decode_result dr = cobsr_decode(d2, sizeof(d2), e2, r2.out_len);
    int rt = (dr.status == COBSR_DECODE_OK && dr.out_len == sizeof(msg) && memcmp(d2, msg, sizeof(msg)) == 0);
    printf("{\"cobs_hex\":"); print_hex(e1, r1.out_len);
    printf(",\"cobsr_hex\":"); print_hex(e2, r2.out_len);
    printf(",\"bytes_saved\":%d,\"cobsr_roundtrip\":%s}\n",
           (int)r1.out_len - (int)r2.out_len, rt ? "true" : "false");
    return 0;
}
""",
        },
        run_config={"c_sources": ["cobs.c", "cobsr.c", "main.c"], "entry": "main.c"},
        schema_description='JSON object with keys `cobs_hex` (string), `cobsr_hex` (string), `bytes_saved` (int), `cobsr_roundtrip` (bool).',
        subtopic="cobsr_reduced_overhead",
    ))

    # A-c-03 (exec): COBS buffer overflow & embedded zero error flags
    _safe_add(train, errors, "w34_a_c_cobs_03", lambda: build_exec_row(
        task_id="w34_a_c_cobs_03",
        split="train",
        track=TRACK_A_NAME,
        language="c",
        oss_repo=repo1,
        oss_files=["cobs.h", "cobs.c"],
        workspace_files={
            "cobs.h": cobs_h,
            "cobs.c": cobs_c,
            "main.c": r"""#include <stdio.h>
#include "cobs.h"

int main(void) {
    const uint8_t src[] = {1, 2, 3, 4, 5};
    uint8_t tiny[3], out[16];
    cobs_encode_result ov = cobs_encode(tiny, sizeof(tiny), src, sizeof(src));
    const uint8_t bad_zero[] = {0x03, 0x11, 0x00};
    cobs_decode_result zb = cobs_decode(out, sizeof(out), bad_zero, sizeof(bad_zero));
    uint8_t big254[254];
    for (int i = 0; i < 254; i++) big254[i] = (uint8_t)((i % 200) + 1);
    uint8_t enc254[260];
    cobs_encode_result r254 = cobs_encode(enc254, sizeof(enc254), big254, sizeof(big254));
    printf("{\"enc_overflow_status\":%d,\"zero_byte_status\":%d,\"len_254_out\":%zu,\"lead_254\":%u}\n",
           (int)ov.status, (int)zb.status, r254.out_len, (unsigned)enc254[0]);
    return 0;
}
""",
        },
        run_config={"c_sources": ["cobs.c", "main.c"], "entry": "main.c"},
        schema_description='JSON object with keys `enc_overflow_status` (int), `zero_byte_status` (int), `len_254_out` (int), `lead_254` (int).',
        subtopic="cobs_error_flags",
    ))

    # A-c-04 (bugfix): COBS decode missing zero-byte detection in cobs.c
    _safe_add(train, errors, "w34_a_c_cobs_04_bf", lambda: build_bugfix_row(
        task_id="w34_a_c_cobs_04_bf",
        split="train",
        track=TRACK_A_NAME,
        language="c",
        oss_repo=repo1,
        oss_files=["cobs.h", "cobs.c"],
        clean_workspace_files={
            "cobs.h": cobs_h,
            "cobs.c": cobs_c,
            "main.c": r"""#include <stdio.h>
#include "cobs.h"

int main(void) {
    uint8_t out[16];
    const uint8_t bad[] = {0x03, 0xAA, 0x00};
    cobs_decode_result r = cobs_decode(out, sizeof(out), bad, sizeof(bad));
    if ((r.status & COBS_DECODE_ZERO_BYTE_IN_INPUT) == 0) {
        fprintf(stderr, "Expected COBS_DECODE_ZERO_BYTE_IN_INPUT, got %d\n", (int)r.status);
        return 1;
    }
    const uint8_t good[] = {0x03, 0xAA, 0xBB};
    cobs_decode_result g = cobs_decode(out, sizeof(out), good, sizeof(good));
    if (g.status != COBS_DECODE_OK || g.out_len != 2) {
        fprintf(stderr, "Valid frame failed: status=%d len=%zu\n", (int)g.status, g.out_len);
        return 1;
    }
    puts("WAVE34_PASS");
    return 0;
}
""",
        },
        bug_file="cobs.c",
        bug_old="                if (src_byte == 0u)\n                {\n                    result.status |= COBS_DECODE_ZERO_BYTE_IN_INPUT;\n                }",
        bug_new="                if (src_byte == 0xFFu)\n                {\n                    result.status |= COBS_DECODE_ZERO_BYTE_IN_INPUT;\n                }",
        run_config={"c_sources": ["cobs.c", "main.c"], "entry": "main.c"},
        subtopic="cobs_zero_detect_bugfix",
    ))

    # A-c-05 (bugfix): COBS decode 0xFE non-zero-insertion boundary in cobs.c
    _safe_add(train, errors, "w34_a_c_cobs_05_bf", lambda: build_bugfix_row(
        task_id="w34_a_c_cobs_05_bf",
        split="train",
        track=TRACK_A_NAME,
        language="c",
        oss_repo=repo1,
        oss_files=["cobs.h", "cobs.c"],
        clean_workspace_files={
            "cobs.h": cobs_h,
            "cobs.c": cobs_c,
            "main.c": r"""#include <stdio.h>
#include <string.h>
#include "cobs.h"

int main(void) {
    uint8_t src[260], enc[270], dec[270];
    for (int i = 0; i < 260; i++) src[i] = (uint8_t)((i % 200) + 1);
    cobs_encode_result er = cobs_encode(enc, sizeof(enc), src, sizeof(src));
    cobs_decode_result dr = cobs_decode(dec, sizeof(dec), enc, er.out_len);
    if (er.status != COBS_ENCODE_OK || dr.status != COBS_DECODE_OK ||
        dr.out_len != sizeof(src) || memcmp(dec, src, sizeof(src)) != 0) {
        fprintf(stderr, "260-byte roundtrip failed: len=%zu status=%d\n", dr.out_len, (int)dr.status);
        return 1;
    }
    puts("WAVE34_PASS");
    return 0;
}
""",
        },
        bug_file="cobs.c",
        bug_old="            /* Add a zero to the end */\n            if (len_code != 0xFEu)",
        bug_new="            /* Add a zero to the end */\n            if (len_code != 0xFFu)",
        run_config={"c_sources": ["cobs.c", "main.c"], "entry": "main.c"},
        subtopic="cobs_0xfe_boundary_bugfix",
    ))

    # --- Train Repo 2: skeeto/bencode-c (Unlicense) — ANSI C bencode decoder (5 tasks: 2 exec, 3 bugfix) ---
    repo2 = "skeeto/bencode-c"
    bc_h = read_repo_file("c", repo2, "bencode.h")
    bc_c = read_repo_file("c", repo2, "bencode.c")

    # A-c-06 (exec): Bencode token stream walk over nested dict/list/int/string
    _safe_add(train, errors, "w34_a_c_bencode_06", lambda: build_exec_row(
        task_id="w34_a_c_bencode_06",
        split="train",
        track=TRACK_A_NAME,
        language="c",
        oss_repo=repo2,
        oss_files=["bencode.h", "bencode.c"],
        workspace_files={
            "bencode.h": bc_h,
            "bencode.c": bc_c,
            "main.c": r"""#include <stdio.h>
#include <string.h>
#include "bencode.h"

int main(void) {
    const char *wire = "d3:agei42e4:listli-7e2:ok3:abce4:name5:alicee";
    struct bencode ctx[1];
    bencode_init(ctx, wire, strlen(wire));
    int ints = 0, strs = 0, events = 0, r;
    printf("{\"tokens\":[");
    while ((r = bencode_next(ctx)) > 0) {
        if (events++) putchar(',');
        if (r == BENCODE_INTEGER) { ints++; printf("\"I:%.*s\"", (int)ctx->toklen, (const char*)ctx->tok); }
        else if (r == BENCODE_STRING) { strs++; printf("\"S:%.*s\"", (int)ctx->toklen, (const char*)ctx->tok); }
        else if (r == BENCODE_LIST_BEGIN) printf("\"LB\"");
        else if (r == BENCODE_LIST_END) printf("\"LE\"");
        else if (r == BENCODE_DICT_BEGIN) printf("\"DB\"");
        else if (r == BENCODE_DICT_END) printf("\"DE\"");
    }
    bencode_free(ctx);
    printf("],\"done_code\":%d,\"ints\":%d,\"strs\":%d}\n", r, ints, strs);
    return 0;
}
""",
        },
        run_config={"c_sources": ["bencode.c", "main.c"], "entry": "main.c"},
        schema_description='JSON object with keys `tokens` (list of strings), `done_code` (int), `ints` (int), `strs` (int).',
        subtopic="bencode_stream_tokens",
    ))

    # A-c-07 (exec): Bencode malformed-frame rejection (-0, leading zero, bad key order, truncated)
    _safe_add(train, errors, "w34_a_c_bencode_07", lambda: build_exec_row(
        task_id="w34_a_c_bencode_07",
        split="train",
        track=TRACK_A_NAME,
        language="c",
        oss_repo=repo2,
        oss_files=["bencode.h", "bencode.c"],
        workspace_files={
            "bencode.h": bc_h,
            "bencode.c": bc_c,
            "main.c": r"""#include <stdio.h>
#include <string.h>
#include "bencode.h"

static int run_all(const char *s) {
    struct bencode ctx[1];
    bencode_init(ctx, s, strlen(s));
    int r;
    while ((r = bencode_next(ctx)) > 0) {}
    bencode_free(ctx);
    return r;
}

int main(void) {
    printf("{\"neg_zero\":%d,\"lead_zero\":%d,\"bad_order\":%d,\"eof_trunc\":%d,\"valid_zero\":%d}\n",
           run_all("i-0e"),
           run_all("i03e"),
           run_all("d1:bi1e1:ai2ee"),
           run_all("5:abc"),
           run_all("i0e"));
    return 0;
}
""",
        },
        run_config={"c_sources": ["bencode.c", "main.c"], "entry": "main.c"},
        schema_description='JSON object with integer status codes for `neg_zero`, `lead_zero`, `bad_order`, `eof_trunc`, `valid_zero`.',
        subtopic="bencode_malformed_rejection",
    ))

    # A-c-08 (bugfix): Rejecting negative zero i-0e in bencode.c
    _safe_add(train, errors, "w34_a_c_bencode_08_bf", lambda: build_bugfix_row(
        task_id="w34_a_c_bencode_08_bf",
        split="train",
        track=TRACK_A_NAME,
        language="c",
        oss_repo=repo2,
        oss_files=["bencode.h", "bencode.c"],
        clean_workspace_files={
            "bencode.h": bc_h,
            "bencode.c": bc_c,
            "main.c": r"""#include <stdio.h>
#include <string.h>
#include "bencode.h"

static int parse_all(const char *s) {
    struct bencode ctx[1];
    bencode_init(ctx, s, strlen(s));
    int r;
    while ((r = bencode_next(ctx)) > 0) {}
    bencode_free(ctx);
    return r;
}

int main(void) {
    if (parse_all("i-0e") != BENCODE_ERROR_INVALID) { fprintf(stderr, "i-0e must be invalid\n"); return 1; }
    if (parse_all("i-42e") != BENCODE_DONE) { fprintf(stderr, "i-42e must pass\n"); return 1; }
    if (parse_all("i0e") != BENCODE_DONE) { fprintf(stderr, "i0e must pass\n"); return 1; }
    puts("WAVE34_PASS");
    return 0;
}
""",
        },
        bug_file="bencode.c",
        bug_old="            if (c < 0x31 || c > 0x39) /* 1-9 */\n                return BENCODE_ERROR_INVALID;",
        bug_new="            if (c < 0x30 || c > 0x39) /* 1-9 */\n                return BENCODE_ERROR_INVALID;",
        run_config={"c_sources": ["bencode.c", "main.c"], "entry": "main.c"},
        subtopic="bencode_neg_zero_bugfix",
    ))

    # A-c-09 (bugfix): Rejecting leading zero in integers (i03e) in bencode.c
    _safe_add(train, errors, "w34_a_c_bencode_09_bf", lambda: build_bugfix_row(
        task_id="w34_a_c_bencode_09_bf",
        split="train",
        track=TRACK_A_NAME,
        language="c",
        oss_repo=repo2,
        oss_files=["bencode.h", "bencode.c"],
        clean_workspace_files={
            "bencode.h": bc_h,
            "bencode.c": bc_c,
            "main.c": r"""#include <stdio.h>
#include <string.h>
#include "bencode.h"

static int parse_all(const char *s) {
    struct bencode ctx[1];
    bencode_init(ctx, s, strlen(s));
    int r;
    while ((r = bencode_next(ctx)) > 0) {}
    bencode_free(ctx);
    return r;
}

int main(void) {
    if (parse_all("i00e") != BENCODE_ERROR_INVALID) { fprintf(stderr, "i00e must fail\n"); return 1; }
    if (parse_all("i07e") != BENCODE_ERROR_INVALID) { fprintf(stderr, "i07e must fail\n"); return 1; }
    if (parse_all("i0e") != BENCODE_DONE) { fprintf(stderr, "i0e must pass\n"); return 1; }
    puts("WAVE34_PASS");
    return 0;
}
""",
        },
        bug_file="bencode.c",
        bug_old="        case 0x30: /* 0 */\n            c = bencode_get(ctx);\n            if (c == -1)\n                return BENCODE_ERROR_EOF;\n            if (c != 0x65) /* e */\n                return BENCODE_ERROR_INVALID;\n            ctx->toklen = 1;\n            return BENCODE_INTEGER;",
        bug_new="        case 0x30: /* 0 */\n            c = bencode_get(ctx);\n            if (c == -1)\n                return BENCODE_ERROR_EOF;\n            if (c == 0x65) { ctx->toklen = 1; return BENCODE_INTEGER; }\n            break;",
        run_config={"c_sources": ["bencode.c", "main.c"], "entry": "main.c"},
        subtopic="bencode_lead_zero_bugfix",
    ))

    # A-c-10 (bugfix): Rejecting premature dictionary end without value in bencode.c
    _safe_add(train, errors, "w34_a_c_bencode_10_bf", lambda: build_bugfix_row(
        task_id="w34_a_c_bencode_10_bf",
        split="train",
        track=TRACK_A_NAME,
        language="c",
        oss_repo=repo2,
        oss_files=["bencode.h", "bencode.c"],
        clean_workspace_files={
            "bencode.h": bc_h,
            "bencode.c": bc_c,
            "main.c": r"""#include <stdio.h>
#include <string.h>
#include "bencode.h"

static int parse_all(const char *s) {
    struct bencode ctx[1];
    bencode_init(ctx, s, strlen(s));
    int r;
    while ((r = bencode_next(ctx)) > 0) {}
    bencode_free(ctx);
    return r;
}

int main(void) {
    if (parse_all("d3:keye") != BENCODE_ERROR_INVALID) { fprintf(stderr, "d3:keye must fail\n"); return 1; }
    if (parse_all("d3:keyi1ee") != BENCODE_DONE) { fprintf(stderr, "valid dict must pass\n"); return 1; }
    puts("WAVE34_PASS");
    return 0;
}
""",
        },
        bug_file="bencode.c",
        bug_old="            if (*flags & BENCODE_FLAG_EXPECT_VALUE) {\n                /* Cannot end dictionary here */\n                if (c == 0x65)\n                    return BENCODE_ERROR_INVALID;",
        bug_new="            if (*flags & BENCODE_FLAG_EXPECT_VALUE) {\n                /* Cannot end dictionary here */\n                if (c == 0x00)\n                    return BENCODE_ERROR_INVALID;",
        run_config={"c_sources": ["bencode.c", "main.c"], "entry": "main.c"},
        subtopic="bencode_dangling_key_bugfix",
    ))

    # --- Eval Repo: rxi/sj.h (Unlicense) — Single-header streaming JSON parser (2 tasks: 1 exec, 1 bugfix) ---
    repo3 = "rxi/sj.h"
    sj_h = read_repo_file("c", repo3, "sj.h")

    # A-c-eval-01 (exec): Streaming JSON object/array traversal & error location tracking
    _safe_add(eval_, errors, "w34_a_c_sj_eval_01", lambda: build_exec_row(
        task_id="w34_a_c_sj_eval_01",
        split="eval",
        track=TRACK_A_NAME,
        language="c",
        oss_repo=repo3,
        oss_files=["sj.h"],
        workspace_files={
            "sj.h": sj_h,
            "main.c": r"""#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define SJ_IMPL
#include "sj.h"

int main(void) {
    char doc[] = "{\"id\":42,\"skip\":{\"nested\":[1,2,3]},\"tags\":[\"net\",\"wire\"],\"ok\":true}";
    sj_Reader r = sj_reader(doc, strlen(doc));
    sj_Value obj = sj_read(&r);
    sj_Value k, v;
    int id = 0, tag_count = 0, ok = 0;
    while (sj_iter_object(&r, obj, &k, &v)) {
        if ((k.end - k.start) == 2 && memcmp(k.start, "id", 2) == 0) id = atoi(v.start);
        else if ((k.end - k.start) == 4 && memcmp(k.start, "tags", 4) == 0) {
            sj_Value elem;
            while (sj_iter_array(&r, v, &elem)) tag_count++;
        } else if ((k.end - k.start) == 2 && memcmp(k.start, "ok", 2) == 0) {
            ok = (*v.start == 't');
        }
    }
    char bad[] = "{\n  \"a\": \"unclosed";
    sj_Reader br = sj_reader(bad, strlen(bad));
    while (sj_read(&br).type != SJ_ERROR) {}
    int line = 0, col = 0;
    sj_location(&br, &line, &col);
    printf("{\"id\":%d,\"tag_count\":%d,\"ok\":%s,\"err\":\"%s\",\"err_line\":%d,\"err_col\":%d}\n",
           id, tag_count, ok ? "true" : "false", br.error, line, col);
    return 0;
}
""",
        },
        run_config={"c_sources": ["main.c"], "entry": "main.c"},
        schema_description='JSON object with keys `id` (int), `tag_count` (int), `ok` (bool), `err` (string), `err_line` (int), `err_col` (int).',
        subtopic="streaming_json_skip_and_loc",
    ))

    # A-c-eval-02 (bugfix): Escaped quote handling inside string in sj.h
    _safe_add(eval_, errors, "w34_a_c_sj_eval_02_bf", lambda: build_bugfix_row(
        task_id="w34_a_c_sj_eval_02_bf",
        split="eval",
        track=TRACK_A_NAME,
        language="c",
        oss_repo=repo3,
        oss_files=["sj.h"],
        clean_workspace_files={
            "sj.h": sj_h,
            "main.c": r"""#include <stdio.h>
#include <string.h>
#define SJ_IMPL
#include "sj.h"

int main(void) {
    char doc[] = "{\"msg\":\"he\\\"llo\",\"n\":9}";
    sj_Reader r = sj_reader(doc, strlen(doc));
    sj_Value obj = sj_read(&r);
    sj_Value k, v;
    int got_msg = 0, got_n = 0;
    while (sj_iter_object(&r, obj, &k, &v)) {
        if ((k.end - k.start) == 3 && memcmp(k.start, "msg", 3) == 0) {
            if ((v.end - v.start) == 7 && memcmp(v.start, "he\\\"llo", 7) == 0) got_msg = 1;
        } else if ((k.end - k.start) == 1 && *k.start == 'n') {
            if (*v.start == '9') got_n = 1;
        }
    }
    if (r.error || !got_msg || !got_n) {
        fprintf(stderr, "Failed: err=%s got_msg=%d got_n=%d\n", r.error ? r.error : "none", got_msg, got_n);
        return 1;
    }
    puts("WAVE34_PASS");
    return 0;
}
""",
        },
        bug_file="sj.h",
        bug_old="            if (*r->cur ==   '\\\\') { r->cur++; }",
        bug_new="            if (*r->cur ==   '/') { r->cur++; }",
        run_config={"c_sources": ["main.c"], "entry": "main.c"},
        subtopic="streaming_json_escape_bugfix",
    ))


# ===========================================================================
# PYTHON (10 train + 2 eval): flying-sheep/bcode, breezy-team/fastbencode,
#                             fritz0705/flynn (eval)
# ===========================================================================

def _build_python_track_a(train: list[dict[str, Any]], eval_: list[dict[str, Any]], errors: list[dict[str, str]]) -> None:
    # --- Train Repo 1: flying-sheep/bcode (MIT) — bcoding.py (5 tasks: 3 exec, 2 bugfix) ---
    repo1 = "flying-sheep/bcode"
    bcoding_py = read_repo_file("python", repo1, "bcoding.py")

    # A-py-01 (exec): Bencode encode/decode nested structure & canonical key ordering
    _safe_add(train, errors, "w34_a_py_bcode_01", lambda: build_exec_row(
        task_id="w34_a_py_bcode_01",
        split="train",
        track=TRACK_A_NAME,
        language="python",
        oss_repo=repo1,
        oss_files=["bcoding.py"],
        workspace_files={
            "bcoding.py": bcoding_py,
            "driver.py": """import json
import bcoding

payload = {"z": [1, -9, "ok"], "a": {"k": 0, "m": "wire"}}
raw = bcoding.bencode(payload)
dec = bcoding.bdecode(raw)
print(json.dumps({
    "wire": raw.decode("ascii"),
    "wire_len": len(raw),
    "decoded": dec,
    "roundtrip_ok": dec == payload,
}))
""",
        },
        run_config={"entry": "driver.py"},
        schema_description='JSON object with keys `wire` (string), `wire_len` (int), `decoded` (dict), `roundtrip_ok` (bool).',
        subtopic="py_bencode_roundtrip",
    ))

    # A-py-02 (exec): Binary vs UTF-8 string decoding & truncated stream rejection
    _safe_add(train, errors, "w34_a_py_bcode_02", lambda: build_exec_row(
        task_id="w34_a_py_bcode_02",
        split="train",
        track=TRACK_A_NAME,
        language="python",
        oss_repo=repo1,
        oss_files=["bcoding.py"],
        workspace_files={
            "bcoding.py": bcoding_py,
            "driver.py": """import json
import bcoding

raw_bin = b"d3:bin3:\\xff\\x00\\xfe3:txt5:hello4:zeroi0ee"
dec = bcoding.bdecode(raw_bin)
trunc_err = False
try:
    bcoding.bdecode(b"10:short")
except ValueError:
    trunc_err = True
eof_int_err = False
try:
    bcoding.bdecode(b"i123")
except ValueError:
    eof_int_err = True
print(json.dumps({
    "bin_hex": dec["bin"].hex(),
    "bin_is_bytes": isinstance(dec["bin"], bytes),
    "txt": dec["txt"],
    "zero": dec["zero"],
    "trunc_rejected": trunc_err,
    "eof_int_rejected": eof_int_err,
}))
""",
        },
        run_config={"entry": "driver.py"},
        schema_description='JSON object with keys `bin_hex` (string), `bin_is_bytes` (bool), `txt` (string), `zero` (int), `trunc_rejected` (bool), `eof_int_rejected` (bool).',
        subtopic="py_bencode_binary_and_errors",
    ))

    # A-py-03 (exec): Sequential streaming decode from a single BytesIO buffer
    _safe_add(train, errors, "w34_a_py_bcode_03", lambda: build_exec_row(
        task_id="w34_a_py_bcode_03",
        split="train",
        track=TRACK_A_NAME,
        language="python",
        oss_repo=repo1,
        oss_files=["bcoding.py"],
        workspace_files={
            "bcoding.py": bcoding_py,
            "driver.py": """import io, json
import bcoding

buf = io.BytesIO(b"i7e4:pingl1:a1:bed1:xi-3ee")
items = []
offsets = []
while buf.tell() < len(buf.getvalue()):
    items.append(bcoding.bdecode(buf))
    offsets.append(buf.tell())
print(json.dumps({"items": items, "offsets": offsets, "count": len(items)}))
""",
        },
        run_config={"entry": "driver.py"},
        schema_description='JSON object with keys `items` (list), `offsets` (list of ints), `count` (int).',
        subtopic="py_bencode_stream_offsets",
    ))

    # A-py-04 (bugfix): Mapping key sorting defect in bcoding.py
    _safe_add(train, errors, "w34_a_py_bcode_04_bf", lambda: build_bugfix_row(
        task_id="w34_a_py_bcode_04_bf",
        split="train",
        track=TRACK_A_NAME,
        language="python",
        oss_repo=repo1,
        oss_files=["bcoding.py"],
        clean_workspace_files={
            "bcoding.py": bcoding_py,
            "driver.py": """import sys
import bcoding

wire = bcoding.bencode({"zebra": 1, "apple": 2, "mango": 3})
want = b"d5:applei2e5:mangoi3e5:zebrai1ee"
if wire != want:
    print(f"Mismatch: {wire!r} != {want!r}", file=sys.stderr)
    sys.exit(1)
print("WAVE34_PASS")
""",
        },
        bug_file="bcoding.py",
        bug_old="\tfor key, value in sorted(mapping.items()):",
        bug_new="\tfor key, value in sorted(mapping.items(), reverse=True):",
        run_config={"entry": "driver.py"},
        subtopic="py_bencode_sort_bugfix",
    ))

    # A-py-05 (bugfix): Truncated string length check defect in bcoding.py
    _safe_add(train, errors, "w34_a_py_bcode_05_bf", lambda: build_bugfix_row(
        task_id="w34_a_py_bcode_05_bf",
        split="train",
        track=TRACK_A_NAME,
        language="python",
        oss_repo=repo1,
        oss_files=["bcoding.py"],
        clean_workspace_files={
            "bcoding.py": bcoding_py,
            "driver.py": """import sys
import bcoding

assert bcoding.bdecode(b"4:test") == "test"
try:
    bcoding.bdecode(b"9:short")
    print("Expected ValueError for truncated string", file=sys.stderr)
    sys.exit(1)
except ValueError:
    pass
print("WAVE34_PASS")
""",
        },
        bug_file="bcoding.py",
        bug_old="\tif not len(buf) == strlen:\n\t\traise ValueError(",
        bug_new="\tif len(buf) > strlen:\n\t\traise ValueError(",
        run_config={"entry": "driver.py"},
        subtopic="py_bencode_trunc_bugfix",
    ))

    # --- Train Repo 2: breezy-team/fastbencode (Apache-2.0) — _bencode_py.py (5 tasks: 2 exec, 3 bugfix) ---
    repo2 = "breezy-team/fastbencode"
    fb_py = read_repo_file("python", repo2, "fastbencode/_bencode_py.py")

    # A-py-06 (exec): FastBencode strict canonical decoding + malformed rejection
    _safe_add(train, errors, "w34_a_py_fastbencode_06", lambda: build_exec_row(
        task_id="w34_a_py_fastbencode_06",
        split="train",
        track=TRACK_A_NAME,
        language="python",
        oss_repo=repo2,
        oss_files=["fastbencode/_bencode_py.py"],
        workspace_files={
            "_bencode_py.py": fb_py,
            "driver.py": """import json
from _bencode_py import BDecoder, bencode

dec = BDecoder(bytestring_encoding="utf-8")
wire = bencode({b"proto": [b"tcp", b"udp"], b"ver": 3})
parsed = dec.bdecode(wire)
errs = {}
for name, bad in [
    ("neg_zero", b"i-0e"),
    ("lead_zero_int", b"i01e"),
    ("lead_zero_str", b"01:a"),
    ("unsorted_dict", b"d1:bi1e1:ai2ee"),
    ("trailing_junk", b"i5eX"),
]:
    try:
        dec.bdecode(bad)
        errs[name] = False
    except ValueError:
        errs[name] = True
print(json.dumps({"wire": wire.decode("ascii"), "parsed": parsed, "rejected": errs}))
""",
        },
        run_config={"entry": "driver.py"},
        schema_description='JSON object with keys `wire` (string), `parsed` (dict), `rejected` (dict of bools).',
        subtopic="fastbencode_strict_decode",
    ))

    # A-py-07 (exec): FastBencode yield_tuples + Bencached pre-encoded framing + max_depth
    _safe_add(train, errors, "w34_a_py_fastbencode_07", lambda: build_exec_row(
        task_id="w34_a_py_fastbencode_07",
        split="train",
        track=TRACK_A_NAME,
        language="python",
        oss_repo=repo2,
        oss_files=["fastbencode/_bencode_py.py"],
        workspace_files={
            "_bencode_py.py": fb_py,
            "driver.py": """import json
from _bencode_py import BDecoder, Bencached, bencode

cached = Bencached(b"l2:abi9ee")
wire = bencode([cached, b"end"])
dec = BDecoder(yield_tuples=True, bytestring_encoding="utf-8")
val = dec.bdecode(wire)
deep_ok = False
try:
    dec.bdecode(b"lll1:aeee", max_depth=2)
except (ValueError, RecursionError):
    deep_ok = True
print(json.dumps({
    "wire": wire.decode("ascii"),
    "is_tuple": isinstance(val, tuple),
    "nested_is_tuple": isinstance(val[0], tuple),
    "flat": [list(val[0]), val[1]],
    "depth_limit_enforced": deep_ok,
}))
""",
        },
        run_config={"entry": "driver.py"},
        schema_description='JSON object with keys `wire` (string), `is_tuple` (bool), `nested_is_tuple` (bool), `flat` (list), `depth_limit_enforced` (bool).',
        subtopic="fastbencode_depth_and_cache",
    ))

    # A-py-08 (bugfix): Strict dict key ordering check in _bencode_py.py
    _safe_add(train, errors, "w34_a_py_fastbencode_08_bf", lambda: build_bugfix_row(
        task_id="w34_a_py_fastbencode_08_bf",
        split="train",
        track=TRACK_A_NAME,
        language="python",
        oss_repo=repo2,
        oss_files=["fastbencode/_bencode_py.py"],
        clean_workspace_files={
            "_bencode_py.py": fb_py,
            "driver.py": """import sys
from _bencode_py import BDecoder

dec = BDecoder()
assert dec.bdecode(b"d1:ai1e1:bi2ee") == {b"a": 1, b"b": 2}
for bad in (b"d1:bi1e1:ai2ee", b"d1:ai1e1:ai2ee"):
    try:
        dec.bdecode(bad)
        print(f"Expected ValueError for {bad!r}", file=sys.stderr)
        sys.exit(1)
    except ValueError:
        pass
print("WAVE34_PASS")
""",
        },
        bug_file="_bencode_py.py",
        bug_old="            if lastkey is not None and lastkey >= k:\n                raise ValueError",
        bug_new="            if lastkey is not None and lastkey > k:\n                raise ValueError",
        run_config={"entry": "driver.py"},
        subtopic="fastbencode_dup_key_bugfix",
    ))

    # A-py-09 (bugfix): Trailing garbage check in _bencode_py.py
    _safe_add(train, errors, "w34_a_py_fastbencode_09_bf", lambda: build_bugfix_row(
        task_id="w34_a_py_fastbencode_09_bf",
        split="train",
        track=TRACK_A_NAME,
        language="python",
        oss_repo=repo2,
        oss_files=["fastbencode/_bencode_py.py"],
        clean_workspace_files={
            "_bencode_py.py": fb_py,
            "driver.py": """import sys
from _bencode_py import BDecoder

dec = BDecoder()
assert dec.bdecode(b"i42e") == 42
try:
    dec.bdecode(b"i42eEXTRA")
    print("Expected ValueError for trailing data", file=sys.stderr)
    sys.exit(1)
except ValueError:
    pass
print("WAVE34_PASS")
""",
        },
        bug_file="_bencode_py.py",
        bug_old="        if l != len(x):  # noqa: E741\n            raise ValueError",
        bug_new="        if l > len(x):  # noqa: E741\n            raise ValueError",
        run_config={"entry": "driver.py"},
        subtopic="fastbencode_trailing_bugfix",
    ))

    # A-py-10 (bugfix): Leading zero integer check in _bencode_py.py
    _safe_add(train, errors, "w34_a_py_fastbencode_10_bf", lambda: build_bugfix_row(
        task_id="w34_a_py_fastbencode_10_bf",
        split="train",
        track=TRACK_A_NAME,
        language="python",
        oss_repo=repo2,
        oss_files=["fastbencode/_bencode_py.py"],
        clean_workspace_files={
            "_bencode_py.py": fb_py,
            "driver.py": """import sys
from _bencode_py import BDecoder

dec = BDecoder()
assert dec.bdecode(b"i0e") == 0
assert dec.bdecode(b"i10e") == 10
try:
    dec.bdecode(b"i05e")
    print("Expected ValueError for i05e", file=sys.stderr)
    sys.exit(1)
except ValueError:
    pass
print("WAVE34_PASS")
""",
        },
        bug_file="_bencode_py.py",
        bug_old='        elif x[f : f + 1] == b"0" and newf != f + 1:\n            raise ValueError',
        bug_new='        elif x[f : f + 1] == b"0" and newf == f + 1:\n            raise ValueError',
        run_config={"entry": "driver.py"},
        subtopic="fastbencode_leadzero_bugfix",
    ))

    # --- Eval Repo: fritz0705/flynn (MIT) — CBOR encoder/decoder (2 tasks: 1 exec, 1 bugfix) ---
    repo3 = "fritz0705/flynn"
    fl_init = read_repo_file("python", repo3, "flynn/__init__.py")
    fl_data = read_repo_file("python", repo3, "flynn/data.py")
    fl_dec = read_repo_file("python", repo3, "flynn/decoder.py")
    fl_enc = read_repo_file("python", repo3, "flynn/encoder.py")
    fl_utils = read_repo_file("python", repo3, "flynn/utils.py")

    def flynn_ws(driver_py: str) -> dict[str, str]:
        return {
            "flynn/__init__.py": fl_init,
            "flynn/data.py": fl_data,
            "flynn/decoder.py": fl_dec,
            "flynn/encoder.py": fl_enc,
            "flynn/utils.py": fl_utils,
            "driver.py": driver_py,
        }

    # A-py-eval-01 (exec): CBOR major types, indefinite-length array, half-float, tags
    _safe_add(eval_, errors, "w34_a_py_flynn_eval_01", lambda: build_exec_row(
        task_id="w34_a_py_flynn_eval_01",
        split="eval",
        track=TRACK_A_NAME,
        language="python",
        oss_repo=repo3,
        oss_files=["flynn/__init__.py", "flynn/data.py", "flynn/decoder.py", "flynn/encoder.py", "flynn/utils.py"],
        workspace_files=flynn_ws("""import json
import flynn
from flynn.decoder import InvalidCborError

obj = {"id": 256, "neg": -25, "flags": [True, False, None], "name": "cbor"}
wire = flynn.dumps(obj)
dec = flynn.loads(wire)
# Indefinite-length array [1, [2, 3], [4, 5]] from RFC 7049
indef = flynn.loads(bytes.fromhex("9f018202039f0405ffff"))
# Half-float 1.5 = 0xf93e00
hf = flynn.loads(bytes.fromhex("f93e00"))
bad_break = False
try:
    flynn.loads(bytes.fromhex("ff"))
except InvalidCborError:
    bad_break = True
print(json.dumps({
    "wire_len": len(wire),
    "roundtrip_ok": dec == obj,
    "indef_array": indef,
    "half_float": hf,
    "stray_break_rejected": bad_break,
}))
"""),
        run_config={"entry": "driver.py"},
        schema_description='JSON object with keys `wire_len` (int), `roundtrip_ok` (bool), `indef_array` (list), `half_float` (float), `stray_break_rejected` (bool).',
        subtopic="py_cbor_roundtrip_indef",
    ))

    # A-py-eval-02 (bugfix): CBOR negative integer decoding formula (-1 - n) in decoder.py
    _safe_add(eval_, errors, "w34_a_py_flynn_eval_02_bf", lambda: build_bugfix_row(
        task_id="w34_a_py_flynn_eval_02_bf",
        split="eval",
        track=TRACK_A_NAME,
        language="python",
        oss_repo=repo3,
        oss_files=["flynn/__init__.py", "flynn/data.py", "flynn/decoder.py", "flynn/encoder.py", "flynn/utils.py"],
        clean_workspace_files=flynn_ws("""import sys
import flynn

for n in (-1, -10, -24, -25, -1000, 0, 42, 65535):
    wire = flynn.dumps(n)
    got = flynn.loads(wire)
    if got != n:
        print(f"Mismatch for {n}: got {got} (wire={wire.hex()})", file=sys.stderr)
        sys.exit(1)
print("WAVE34_PASS")
"""),
        bug_file="flynn/decoder.py",
        bug_old="\t\tif sign is True:\n\t\t\treturn -1 - res\n\t\telse:\n\t\t\treturn res",
        bug_new="\t\tif sign is True:\n\t\t\treturn -res\n\t\telse:\n\t\t\treturn res",
        run_config={"entry": "driver.py"},
        subtopic="py_cbor_neg_int_bugfix",
    ))


# ===========================================================================
# TYPESCRIPT (10 train + 2 eval): mprot/msgpack-js, LeviSchuck/tiny-cbor,
#                                 jprochazk/cbor (eval)
# ===========================================================================

def _build_ts_track_a(train: list[dict[str, Any]], eval_: list[dict[str, Any]], errors: list[dict[str, str]]) -> None:
    # --- Train Repo 1: mprot/msgpack-js (MIT) — MessagePack binary codec (5 tasks: 3 exec, 2 bugfix) ---
    repo1 = "mprot/msgpack-js"
    mp_idx = read_repo_file("typescript", repo1, "src/index.ts")
    mp_buf = read_repo_file("typescript", repo1, "src/buffer.ts")
    mp_tags = read_repo_file("typescript", repo1, "src/tags.ts")
    mp_types = read_repo_file("typescript", repo1, "src/types.ts")
    mp_err = read_repo_file("typescript", repo1, "src/error.ts")

    def mp_ws(driver_ts: str) -> dict[str, str]:
        return {
            "src/index.ts": mp_idx,
            "src/buffer.ts": mp_buf,
            "src/tags.ts": mp_tags,
            "src/types.ts": mp_types,
            "src/error.ts": mp_err,
            "driver.ts": driver_ts,
        }

    mp_cfg = {"entry": "driver.ts", "ts_no_check": True}

    # A-ts-01 (exec): MessagePack typed encode/decode + hex inspection
    _safe_add(train, errors, "w34_a_ts_msgpack_01", lambda: build_exec_row(
        task_id="w34_a_ts_msgpack_01",
        split="train",
        track=TRACK_A_NAME,
        language="typescript",
        oss_repo=repo1,
        oss_files=["src/index.ts", "src/buffer.ts", "src/tags.ts", "src/types.ts", "src/error.ts"],
        workspace_files=mp_ws("""import { encode, decode } from "./src/index";

const payload = { id: 300, neg: -40, ok: true, empty: null, tags: ["a", "bb"] };
const wire = encode(payload);
const hex = Array.from(wire).map((b) => b.toString(16).padStart(2, "0")).join("");
const dec: any = decode(wire as any);
console.log(JSON.stringify({
  wire_len: wire.length,
  first_byte_hex: wire[0].toString(16),
  wire_hex: hex,
  decoded_id: dec.id,
  decoded_neg: dec.neg,
  decoded_ok: dec.ok,
  decoded_empty_is_null: dec.empty === null,
  decoded_tags: dec.tags,
}));
"""),
        run_config=mp_cfg,
        schema_description='JSON object with keys `wire_len` (int), `first_byte_hex` (string), `wire_hex` (string), `decoded_id` (int), `decoded_neg` (int), `decoded_ok` (bool), `decoded_empty_is_null` (bool), `decoded_tags` (list of strings).',
        subtopic="ts_msgpack_roundtrip",
    ))

    # A-ts-02 (exec): MessagePack fixint/int8/int16 boundaries & malformed tag rejection
    _safe_add(train, errors, "w34_a_ts_msgpack_02", lambda: build_exec_row(
        task_id="w34_a_ts_msgpack_02",
        split="train",
        track=TRACK_A_NAME,
        language="typescript",
        oss_repo=repo1,
        oss_files=["src/index.ts", "src/buffer.ts", "src/tags.ts", "src/types.ts", "src/error.ts"],
        workspace_files=mp_ws("""import { encode, decode, Int } from "./src/index";

const nums = [-32, -33, -128, -129, 0, 127, 128, 65535];
const lens = nums.map((n) => encode(n, Int).length);
const vals = nums.map((n) => decode(encode(n, Int) as any, Int));
let badRejected = false;
try {
  decode(new Uint8Array([0xc1]) as any); // Never-used tag 0xc1
} catch (_e) {
  badRejected = true;
}
console.log(JSON.stringify({
  encoded_lens: lens,
  roundtrip_ok: JSON.stringify(vals) === JSON.stringify(nums),
  never_used_tag_rejected: badRejected,
}));
"""),
        run_config=mp_cfg,
        schema_description='JSON object with keys `encoded_lens` (list of ints), `roundtrip_ok` (bool), `never_used_tag_rejected` (bool).',
        subtopic="ts_msgpack_int_boundaries",
    ))

    # A-ts-03 (exec): MessagePack TypedArr & TypedMap codecs with binary blobs
    _safe_add(train, errors, "w34_a_ts_msgpack_03", lambda: build_exec_row(
        task_id="w34_a_ts_msgpack_03",
        split="train",
        track=TRACK_A_NAME,
        language="typescript",
        oss_repo=repo1,
        oss_files=["src/index.ts", "src/buffer.ts", "src/tags.ts", "src/types.ts", "src/error.ts"],
        workspace_files=mp_ws("""import { encode, decode, TypedArr, TypedMap, Str, Uint, Bool } from "./src/index";

const FlagsType = TypedMap(Str, Bool);
const SeqType = TypedArr(Uint);

const f = { syn: true, ack: false, fin: true };
const s = [0, 127, 128, 65535];
const bf = encode(f, FlagsType);
const bs = encode(s, SeqType);
const df = decode(bf as any, FlagsType);
const ds = decode(bs as any, SeqType);
console.log(JSON.stringify({
  bf_len: bf.length,
  bs_len: bs.length,
  flags: df,
  seq: ds,
}));
"""),
        run_config=mp_cfg,
        schema_description='JSON object with keys `bf_len` (int), `bs_len` (int), `flags` (dict of bools), `seq` (list of ints).',
        subtopic="ts_msgpack_typed_collections",
    ))

    # A-ts-04 (bugfix): Fixarray size threshold bug in src/buffer.ts
    _safe_add(train, errors, "w34_a_ts_msgpack_04_bf", lambda: build_bugfix_row(
        task_id="w34_a_ts_msgpack_04_bf",
        split="train",
        track=TRACK_A_NAME,
        language="typescript",
        oss_repo=repo1,
        oss_files=["src/index.ts", "src/buffer.ts", "src/tags.ts", "src/types.ts", "src/error.ts"],
        clean_workspace_files=mp_ws("""import { encode, decode } from "./src/index";

const arr15 = Array.from({ length: 15 }, (_, i) => i);
const arr16 = Array.from({ length: 16 }, (_, i) => i);
const e15 = encode(arr15);
const e16 = encode(arr16);
if (e15[0] !== 0x9f) { console.error("expected fixarray 0x9f, got", e15[0]); process.exit(1); }
if (e16[0] !== 0xdc) { console.error("expected array16 0xdc, got", e16[0]); process.exit(1); }
const d16: any = decode(e16 as any);
if (!Array.isArray(d16) || d16.length !== 16 || d16[15] !== 15) {
  console.error("decode mismatch", d16);
  process.exit(1);
}
console.log("WAVE34_PASS");
"""),
        bug_file="src/buffer.ts",
        bug_old="export function putArrHeader(buf: WriteBuffer, n: number): void {\n\tif(n < 16) {",
        bug_new="export function putArrHeader(buf: WriteBuffer, n: number): void {\n\tif(n <= 16) {",
        run_config=mp_cfg,
        subtopic="ts_msgpack_fixarray_bugfix",
    ))

    # A-ts-05 (bugfix): Fixmap size threshold bug in src/buffer.ts
    _safe_add(train, errors, "w34_a_ts_msgpack_05_bf", lambda: build_bugfix_row(
        task_id="w34_a_ts_msgpack_05_bf",
        split="train",
        track=TRACK_A_NAME,
        language="typescript",
        oss_repo=repo1,
        oss_files=["src/index.ts", "src/buffer.ts", "src/tags.ts", "src/types.ts", "src/error.ts"],
        clean_workspace_files=mp_ws("""import { encode, decode } from "./src/index";

const m: Record<string, number> = {};
for (let i = 0; i < 16; i++) m[`k${i}`] = i;
const enc = encode(m);
if (enc[0] !== 0xde) { console.error("expected map16 0xde, got", enc[0]); process.exit(1); }
const dec: any = decode(enc as any);
if (Object.keys(dec).length !== 16 || dec.k15 !== 15) {
  console.error("decode mismatch", dec);
  process.exit(1);
}
console.log("WAVE34_PASS");
"""),
        bug_file="src/buffer.ts",
        bug_old="export function putMapHeader(buf: WriteBuffer, n: number): void {\n\tif(n < 16) {",
        bug_new="export function putMapHeader(buf: WriteBuffer, n: number): void {\n\tif(n <= 16) {",
        run_config=mp_cfg,
        subtopic="ts_msgpack_fixmap_bugfix",
    ))

    # --- Train Repo 2: LeviSchuck/tiny-cbor (MIT) — CBOR encoder/decoder (5 tasks: 2 exec, 3 bugfix) ---
    repo2 = "LeviSchuck/tiny-cbor"
    tc_cbor = read_repo_file("typescript", repo2, "cbor/cbor.ts")
    tc_int = read_repo_file("typescript", repo2, "cbor/cbor_internal.ts")

    def tc_ws(driver_ts: str) -> dict[str, str]:
        return {
            "cbor/cbor.ts": tc_cbor,
            "cbor/cbor_internal.ts": tc_int,
            "driver.ts": driver_ts,
        }

    # A-ts-06 (exec): CBOR encode/decode + partial stream framing + trailing-byte check
    _safe_add(train, errors, "w34_a_ts_tinycbor_06", lambda: build_exec_row(
        task_id="w34_a_ts_tinycbor_06",
        split="train",
        track=TRACK_A_NAME,
        language="typescript",
        oss_repo=repo2,
        oss_files=["cbor/cbor.ts", "cbor/cbor_internal.ts"],
        workspace_files=tc_ws("""import { encodeCBOR, decodeCBOR, decodePartialCBOR } from "./cbor/cbor";

const m = new Map<any, any>([[1, "one"], [-1, "neg"], ["ok", true]]);
const e1 = encodeCBOR(m);
const e2 = encodeCBOR([0, 24, 256, -25]);
const combined = new Uint8Array(e1.length + e2.length);
combined.set(e1, 0);
combined.set(e2, e1.length);

const [v1, consumed1] = decodePartialCBOR(combined, 0);
const [v2, consumed2] = decodePartialCBOR(combined, consumed1);
let trailingErr = false;
try {
  decodeCBOR(combined);
} catch (_e) {
  trailingErr = true;
}
console.log(JSON.stringify({
  e1_len: e1.length,
  e2_len: e2.length,
  consumed1,
  consumed2,
  v1_size: (v1 as Map<any, any>).size,
  v1_neg: (v1 as Map<any, any>).get(-1),
  v2,
  trailing_rejected: trailingErr,
}));
"""),
        run_config={"entry": "driver.ts", "ts_strict_null": True},
        schema_description='JSON object with keys `e1_len` (int), `e2_len` (int), `consumed1` (int), `consumed2` (int), `v1_size` (int), `v1_neg` (string), `v2` (list of ints), `trailing_rejected` (bool).',
        subtopic="ts_tinycbor_partial_stream",
    ))

    # A-ts-07 (exec): CBOR tags, byte strings, and CTAP2 canonical map ordering
    _safe_add(train, errors, "w34_a_ts_tinycbor_07", lambda: build_exec_row(
        task_id="w34_a_ts_tinycbor_07",
        split="train",
        track=TRACK_A_NAME,
        language="typescript",
        oss_repo=repo2,
        oss_files=["cbor/cbor.ts", "cbor/cbor_internal.ts"],
        workspace_files=tc_ws("""import { encodeCBOR, decodeCBOR, CBORTag } from "./cbor/cbor";

const tagged = new CBORTag(32, "https://example.org");
const wire = encodeCBOR(tagged);
const dec = decodeCBOR(wire) as CBORTag;
const bytesWire = encodeCBOR(new Uint8Array([0xde, 0xad, 0xbe, 0xef]));
const decBytes = decodeCBOR(bytesWire) as Uint8Array;
console.log(JSON.stringify({
  tag_num: dec.tag,
  tag_val: dec.value,
  wire_first_hex: wire[0].toString(16),
  bytes_hex: Array.from(decBytes).map((b) => b.toString(16).padStart(2, "0")).join(""),
  bytes_wire_len: bytesWire.length,
}));
"""),
        run_config={"entry": "driver.ts", "ts_strict_null": True},
        schema_description='JSON object with keys `tag_num` (int), `tag_val` (string), `wire_first_hex` (string), `bytes_hex` (string), `bytes_wire_len` (int).',
        subtopic="ts_tinycbor_tags_and_bytes",
    ))

    # A-ts-08 (bugfix): Trailing data check in decodeCBOR in cbor/cbor.ts
    _safe_add(train, errors, "w34_a_ts_tinycbor_08_bf", lambda: build_bugfix_row(
        task_id="w34_a_ts_tinycbor_08_bf",
        split="train",
        track=TRACK_A_NAME,
        language="typescript",
        oss_repo=repo2,
        oss_files=["cbor/cbor.ts", "cbor/cbor_internal.ts"],
        clean_workspace_files=tc_ws("""import { encodeCBOR, decodeCBOR } from "./cbor/cbor";

const single = encodeCBOR(42);
if (decodeCBOR(single) !== 42) { process.exit(1); }
const withExtra = new Uint8Array([...single, 0x01]);
let threw = false;
try {
  decodeCBOR(withExtra);
} catch (_e) {
  threw = true;
}
if (!threw) {
  console.error("Expected decodeCBOR to reject trailing bytes");
  process.exit(1);
}
console.log("WAVE34_PASS");
"""),
        bug_file="cbor/cbor.ts",
        bug_old="  if (length !== data.byteLength) {\n    throw new Error(",
        bug_new="  if (length > data.byteLength) {\n    throw new Error(",
        run_config={"entry": "driver.ts", "ts_strict_null": True},
        subtopic="ts_tinycbor_trailing_bugfix",
    ))

    # A-ts-09 (bugfix): CBOR boolean false/true simple value encoding in cbor/cbor.ts
    _safe_add(train, errors, "w34_a_ts_tinycbor_09_bf", lambda: build_bugfix_row(
        task_id="w34_a_ts_tinycbor_09_bf",
        split="train",
        track=TRACK_A_NAME,
        language="typescript",
        oss_repo=repo2,
        oss_files=["cbor/cbor.ts", "cbor/cbor_internal.ts"],
        clean_workspace_files=tc_ws("""import { encodeCBOR, decodeCBOR } from "./cbor/cbor";

const t = encodeCBOR(true);
const f = encodeCBOR(false);
if (t[0] !== 0xf5 || f[0] !== 0xf4) {
  console.error("bad bool wire bytes:", t[0], f[0]);
  process.exit(1);
}
if (decodeCBOR(t) !== true || decodeCBOR(f) !== false) {
  console.error("bool roundtrip failed");
  process.exit(1);
}
console.log("WAVE34_PASS");
"""),
        bug_file="cbor/cbor.ts",
        bug_old="  if (data === true) {\n    return 0xf5;\n  } else if (data === false) {\n    return 0xf4;",
        bug_new="  if (data === true) {\n    return 0xf4;\n  } else if (data === false) {\n    return 0xf5;",
        run_config={"entry": "driver.ts", "ts_strict_null": True},
        subtopic="ts_tinycbor_bool_wire_bugfix",
    ))

    # A-ts-10 (bugfix): CBOR null/undefined simple value decoding in cbor/cbor.ts
    _safe_add(train, errors, "w34_a_ts_tinycbor_10_bf", lambda: build_bugfix_row(
        task_id="w34_a_ts_tinycbor_10_bf",
        split="train",
        track=TRACK_A_NAME,
        language="typescript",
        oss_repo=repo2,
        oss_files=["cbor/cbor.ts", "cbor/cbor_internal.ts"],
        clean_workspace_files=tc_ws("""import { encodeCBOR, decodeCBOR } from "./cbor/cbor";

const n = encodeCBOR(null);
const u = encodeCBOR(undefined);
if (decodeCBOR(n) !== null || decodeCBOR(u) !== undefined) {
  console.error("null/undefined mismatch:", decodeCBOR(n), decodeCBOR(u));
  process.exit(1);
}
console.log("WAVE34_PASS");
"""),
        bug_file="cbor/cbor.ts",
        bug_old="        case 22:\n          return [null, 1];\n        case 23:\n          return [undefined, 1];",
        bug_new="        case 22:\n          return [undefined, 1];\n        case 23:\n          return [null, 1];",
        run_config={"entry": "driver.ts", "ts_strict_null": True},
        subtopic="ts_tinycbor_null_simple_bugfix",
    ))

    # --- Eval Repo: jprochazk/cbor (MIT) — Streaming SAX/Writer CBOR (2 tasks: 1 exec, 1 bugfix) ---
    repo3 = "jprochazk/cbor"
    jc_dec_files = {
        "src/common/view.ts": read_repo_file("typescript", repo3, "src/common/view.ts"),
        "src/decode/index.ts": read_repo_file("typescript", repo3, "src/decode/index.ts"),
        "src/decode/error.ts": read_repo_file("typescript", repo3, "src/decode/error.ts"),
        "src/decode/parser.ts": read_repo_file("typescript", repo3, "src/decode/parser.ts"),
        "src/decode/sax.ts": read_repo_file("typescript", repo3, "src/decode/sax.ts"),
        "src/decode/stack.ts": read_repo_file("typescript", repo3, "src/decode/stack.ts"),
    }
    jc_all_files = {
        **jc_dec_files,
        "src/encode/index.ts": read_repo_file("typescript", repo3, "src/encode/index.ts"),
        "src/encode/error.ts": read_repo_file("typescript", repo3, "src/encode/error.ts"),
        "src/encode/writer.ts": read_repo_file("typescript", repo3, "src/encode/writer.ts"),
    }

    # A-ts-eval-01 (exec): CBOR encode/decode nested object + array + negative ints
    _safe_add(eval_, errors, "w34_a_ts_jcbor_eval_01", lambda: build_exec_row(
        task_id="w34_a_ts_jcbor_eval_01",
        split="eval",
        track=TRACK_A_NAME,
        language="typescript",
        oss_repo=repo3,
        oss_files=sorted(jc_all_files.keys()),
        workspace_files={
            **jc_all_files,
            "driver.ts": """import { encode } from "./src/encode/index";
import { decode } from "./src/decode/index";

const payload = { seq: 7, delta: -12, items: [1, 2, 3], active: true };
const encoded = encode(payload, true) as ArrayBuffer;
const decoded: any = decode(encoded, true);
console.log(JSON.stringify({
  byte_len: encoded.byteLength,
  decoded_seq: decoded.seq,
  decoded_delta: decoded.delta,
  decoded_items: decoded.items,
  decoded_active: decoded.active,
}));
""",
        },
        run_config={"entry": "driver.ts", "ts_base_url": "src"},
        schema_description='JSON object with keys `byte_len` (int), `decoded_seq` (int), `decoded_delta` (int), `decoded_items` (list of ints), `decoded_active` (bool).',
        subtopic="ts_jcbor_roundtrip",
    ))

    # A-ts-eval-02 (bugfix): Fix CBOR small negative integer decode offset in src/decode/parser.ts
    _safe_add(eval_, errors, "w34_a_ts_jcbor_eval_02_bf", lambda: build_bugfix_row(
        task_id="w34_a_ts_jcbor_eval_02_bf",
        split="eval",
        track=TRACK_A_NAME,
        language="typescript",
        oss_repo=repo3,
        oss_files=sorted(jc_dec_files.keys()),
        clean_workspace_files={
            **jc_dec_files,
            "driver.ts": """import { decode } from "./src/decode/index";

// RFC 8949 major type 1 negative integers: -1 (0x20), -10 (0x29), -24 (0x37), -25 (0x38 0x18), -500 (0x39 0x01 0xf3)
const cases: [number[], number][] = [
  [[0x20], -1],
  [[0x29], -10],
  [[0x37], -24],
  [[0x38, 0x18], -25],
  [[0x39, 0x01, 0xf3], -500],
];
for (const [bytes, expected] of cases) {
  const buf = new Uint8Array(bytes).buffer;
  const got = decode(buf, true);
  if (got !== expected) {
    console.error(`Mismatch for ${expected}: got ${got}`);
    process.exit(1);
  }
}
console.log("WAVE34_PASS");
""",
        },
        bug_file="src/decode/parser.ts",
        bug_old="            case (this.current_value <= 0x37):\n                return this.sax.number(-(1 + (this.current_value & 0b00011111)));",
        bug_new="            case (this.current_value <= 0x37):\n                return this.sax.number(-(this.current_value & 0b00011111));",
        run_config={"entry": "driver.ts", "ts_base_url": "src"},
        subtopic="ts_jcbor_neg_int_bugfix",
    ))


# ===========================================================================
# ERLANG (10 train + 2 eval): shortishly/resp, yjh0502/cbor-erlang,
#                             lordnull/erlnetstr (eval)
# ===========================================================================

def _build_erlang_track_a(train: list[dict[str, Any]], eval_: list[dict[str, Any]], errors: list[dict[str, str]]) -> None:
    # --- Train Repo 1: shortishly/resp (Apache-2.0) — Redis RESP3 binary codec (5 tasks: 3 exec, 2 bugfix) ---
    repo1 = "shortishly/resp"
    resp_erl = read_repo_file("erlang", repo1, "src/resp.erl")
    resp_codec = read_repo_file("erlang", repo1, "src/resp_codec.erl")
    resp_terms = read_repo_file("erlang", repo1, "priv/type.terms")

    def resp_ws(driver_es: str) -> dict[str, str]:
        return {
            "resp/src/resp.erl": resp_erl,
            "resp/src/resp_codec.erl": resp_codec,
            "resp/priv/type.terms": resp_terms,
            "driver.escript": driver_es,
        }

    resp_cfg = {
        "compile_erls": ["resp/src/resp.erl", "resp/src/resp_codec.erl"],
        "ebin_dir": "resp/ebin",
        "entry": "driver.escript",
    }

    # A-erl-01 (exec): RESP3 encode/decode scalars, booleans, null, bulk, arrays
    _safe_add(train, errors, "w34_a_erl_resp_01", lambda: build_exec_row(
        task_id="w34_a_erl_resp_01",
        split="train",
        track=TRACK_A_NAME,
        language="erlang",
        oss_repo=repo1,
        oss_files=["src/resp.erl", "src/resp_codec.erl", "priv/type.terms"],
        workspace_files=resp_ws("""#!/usr/bin/env escript
%%! -pa resp/ebin
main(_) ->
    Wire = iolist_to_binary([
        resp_codec:encode({string, <<"PONG">>}),
        resp_codec:encode({integer, -77}),
        resp_codec:encode({boolean, true}),
        resp_codec:encode(null),
        resp_codec:encode({bulk, <<"hello">>})
    ]),
    {{string, S}, R1} = resp_codec:decode(Wire),
    {{integer, I}, R2} = resp_codec:decode(R1),
    {{boolean, B}, R3} = resp_codec:decode(R2),
    {null, R4} = resp_codec:decode(R3),
    {{bulk, K}, <<>>} = resp_codec:decode(R4),
    io:format("{\\"wire_len\\":~p,\\"str\\":\\"~s\\",\\"int\\":~p,\\"bool\\":~p,\\"bulk\\":\\"~s\\",\\"null_ok\\":true}~n",
              [byte_size(Wire), S, I, B, K]).
"""),
        run_config=resp_cfg,
        schema_description='JSON object with keys `wire_len` (int), `str` (string), `int` (int), `bool` (bool), `bulk` (string), `null_ok` (bool).',
        subtopic="erl_resp3_scalars",
    ))

    # A-erl-02 (exec): RESP3 partial/fragmented frame handling & verbatim strings
    _safe_add(train, errors, "w34_a_erl_resp_02", lambda: build_exec_row(
        task_id="w34_a_erl_resp_02",
        split="train",
        track=TRACK_A_NAME,
        language="erlang",
        oss_repo=repo1,
        oss_files=["src/resp.erl", "src/resp_codec.erl", "priv/type.terms"],
        workspace_files=resp_ws("""#!/usr/bin/env escript
%%! -pa resp/ebin
main(_) ->
    _ = txt, _ = mkd,
    VWire = iolist_to_binary(resp_codec:encode({verbatim_string, {txt, <<"hi">>}})),
    Part1 = resp_codec:decode(binary:part(VWire, 0, 5)),
    {{verbatim_string, {Fmt, Val}}, <<>>} = resp_codec:decode(VWire),
    PartArr = resp_codec:decode(<<"*2\\r\\n$3\\r\\nfoo\\r\\n$3\\r\\nba">>),
    io:format("{\\"vwire_len\\":~p,\\"part1_partial\\":~p,\\"fmt\\":\\"~p\\",\\"val\\":\\"~s\\",\\"part_arr_partial\\":~p}~n",
              [byte_size(VWire), Part1 =:= partial, Fmt, Val, PartArr =:= partial]).
"""),
        run_config=resp_cfg,
        schema_description='JSON object with keys `vwire_len` (int), `part1_partial` (bool), `fmt` (string), `val` (string), `part_arr_partial` (bool).',
        subtopic="erl_resp3_partial_verbatim",
    ))

    # A-erl-03 (exec): RESP3 nested map & set framing roundtrip
    _safe_add(train, errors, "w34_a_erl_resp_03", lambda: build_exec_row(
        task_id="w34_a_erl_resp_03",
        split="train",
        track=TRACK_A_NAME,
        language="erlang",
        oss_repo=repo1,
        oss_files=["src/resp.erl", "src/resp_codec.erl", "priv/type.terms"],
        workspace_files=resp_ws("""#!/usr/bin/env escript
%%! -pa resp/ebin
main(_) ->
    M = {map, [{{bulk, <<"a">>}, {integer, 1}}, {{bulk, <<"b">>}, {array, [{integer, 2}, {boolean, false}]}}]},
    Bin = iolist_to_binary(resp_codec:encode(M)),
    {{map, Pairs}, <<>>} = resp_codec:decode(Bin),
    io:format("{\\"bin_len\\":~p,\\"pair_count\\":~p,\\"exact_match\\":~p}~n",
              [byte_size(Bin), length(Pairs), Pairs =:= [{{bulk, <<"a">>}, {integer, 1}}, {{bulk, <<"b">>}, {array, [{integer, 2}, {boolean, false}]}}]]).
"""),
        run_config=resp_cfg,
        schema_description='JSON object with keys `bin_len` (int), `pair_count` (int), `exact_match` (bool).',
        subtopic="erl_resp3_map_array",
    ))

    # A-erl-04 (bugfix): RESP3 boolean encoding t/f swapped in resp_codec.erl
    _safe_add(train, errors, "w34_a_erl_resp_04_bf", lambda: build_bugfix_row(
        task_id="w34_a_erl_resp_04_bf",
        split="train",
        track=TRACK_A_NAME,
        language="erlang",
        oss_repo=repo1,
        oss_files=["src/resp.erl", "src/resp_codec.erl", "priv/type.terms"],
        clean_workspace_files=resp_ws("""#!/usr/bin/env escript
%%! -pa resp/ebin
main(_) ->
    T = iolist_to_binary(resp_codec:encode({boolean, true})),
    F = iolist_to_binary(resp_codec:encode({boolean, false})),
    case {T, F, resp_codec:decode(T), resp_codec:decode(F)} of
        {<<"#t\\r\\n">>, <<"#f\\r\\n">>, {{boolean, true}, <<>>}, {{boolean, false}, <<>>}} ->
            io:format("WAVE34_PASS~n");
        Other ->
            io:format(standard_error, "Mismatch: ~p~n", [Other]),
            halt(1)
    end.
"""),
        bug_file="resp/src/resp_codec.erl",
        bug_old='     case Value of\n         true -> "t";\n         false -> "f"\n     end,',
        bug_new='     case Value of\n         true -> "f";\n         false -> "t"\n     end,',
        run_config=resp_cfg,
        subtopic="erl_resp3_bool_bugfix",
    ))

    # A-erl-05 (bugfix): RESP3 verbatim string length offset (+4) bug in resp_codec.erl
    _safe_add(train, errors, "w34_a_erl_resp_05_bf", lambda: build_bugfix_row(
        task_id="w34_a_erl_resp_05_bf",
        split="train",
        track=TRACK_A_NAME,
        language="erlang",
        oss_repo=repo1,
        oss_files=["src/resp.erl", "src/resp_codec.erl", "priv/type.terms"],
        clean_workspace_files=resp_ws("""#!/usr/bin/env escript
%%! -pa resp/ebin
main(_) ->
    _ = txt,
    Bin = iolist_to_binary(resp_codec:encode({verbatim_string, {txt, <<"hello">>}})),
    case resp_codec:decode(Bin) of
        {{verbatim_string, {txt, <<"hello">>}}, <<>>} ->
            io:format("WAVE34_PASS~n");
        Other ->
            io:format(standard_error, "Failed decode: ~p from ~p~n", [Other, Bin]),
            halt(1)
    end.
"""),
        bug_file="resp/src/resp_codec.erl",
        bug_old="encode({verbatim_string = Type, {Format, Value}})\n  when Format == txt; Format == mkd ->\n    [type(?FUNCTION_NAME, Type),\n     integer_to_binary(iolist_size(Value) + 4),",
        bug_new="encode({verbatim_string = Type, {Format, Value}})\n  when Format == txt; Format == mkd ->\n    [type(?FUNCTION_NAME, Type),\n     integer_to_binary(iolist_size(Value)),",
        run_config=resp_cfg,
        subtopic="erl_resp3_verbatim_len_bugfix",
    ))

    # --- Train Repo 2: yjh0502/cbor-erlang (BSD-3-Clause) — CBOR codec (5 tasks: 2 exec, 3 bugfix) ---
    repo2 = "yjh0502/cbor-erlang"
    cbor_erl = read_repo_file("erlang", repo2, "src/cbor.erl")
    cbor_cfg = {"compile_erls": ["cbor.erl"], "entry": "driver.escript"}

    # A-erl-06 (exec): CBOR integer boundaries, tags, booleans, maps roundtrip
    _safe_add(train, errors, "w34_a_erl_cbor_06", lambda: build_exec_row(
        task_id="w34_a_erl_cbor_06",
        split="train",
        track=TRACK_A_NAME,
        language="erlang",
        oss_repo=repo2,
        oss_files=["src/cbor.erl"],
        workspace_files={
            "cbor.erl": cbor_erl,
            "driver.escript": """#!/usr/bin/env escript
main(_) ->
    Nums = [0, 23, 24, 255, 256, -1, -24, -25, -300],
    Encs = [iolist_to_binary(cbor:encode(N)) || N <- Nums],
    Lens = [byte_size(E) || E <- Encs],
    Decs = [cbor:decode(E) || E <- Encs],
    MapBin = iolist_to_binary(cbor:encode(#{<<"k">> => [true, false, null]})),
    MapDec = cbor:decode(MapBin),
    io:format("{\\"lens\\":~p,\\"roundtrip_ok\\":~p,\\"map_ok\\":~p}~n",
              [Lens, Decs =:= Nums, MapDec =:= #{<<"k">> => [true, false, null]}]).
""",
        },
        run_config=cbor_cfg,
        schema_description='JSON object with keys `lens` (list of ints), `roundtrip_ok` (bool), `map_ok` (bool).',
        subtopic="erl_cbor_int_and_map",
    ))

    # A-erl-07 (exec): CBOR bignum & tagged epoch wire bytes
    _safe_add(train, errors, "w34_a_erl_cbor_07", lambda: build_exec_row(
        task_id="w34_a_erl_cbor_07",
        split="train",
        track=TRACK_A_NAME,
        language="erlang",
        oss_repo=repo2,
        oss_files=["src/cbor.erl"],
        workspace_files={
            "cbor.erl": cbor_erl,
            "driver.escript": """#!/usr/bin/env escript
main(_) ->
    Hex = fun(B) -> lists:flatten([io_lib:format("~2.16.0b", [X]) || <<X>> <= B]) end,
    TagBin = iolist_to_binary(cbor:encode({timeepoch, 1700000000})),
    TagDec = cbor:decode(TagBin),
    Big = 1 bsl 70,
    BigBin = iolist_to_binary(cbor:encode(Big)),
    BigDec = cbor:decode(BigBin),
    io:format("{\\"tag_hex\\":\\"~s\\",\\"tag_ok\\":~p,\\"big_prefix\\":~p,\\"big_ok\\":~p}~n",
              [Hex(TagBin), TagDec =:= {timeepoch, 1700000000}, binary:at(BigBin, 0), BigDec =:= Big]).
""",
        },
        run_config=cbor_cfg,
        schema_description='JSON object with keys `tag_hex` (string), `tag_ok` (bool), `big_prefix` (int), `big_ok` (bool).',
        subtopic="erl_cbor_tag_bignum",
    ))

    # A-erl-08 (bugfix): CBOR small negative integer boundary in cbor.erl
    _safe_add(train, errors, "w34_a_erl_cbor_08_bf", lambda: build_bugfix_row(
        task_id="w34_a_erl_cbor_08_bf",
        split="train",
        track=TRACK_A_NAME,
        language="erlang",
        oss_repo=repo2,
        oss_files=["src/cbor.erl"],
        clean_workspace_files={
            "cbor.erl": cbor_erl,
            "driver.escript": """#!/usr/bin/env escript
main(_) ->
    Tests = [-1, -10, -24, -25, -100, -1000],
    Bad = [N || N <- Tests, cbor:decode(iolist_to_binary(cbor:encode(N))) =/= N],
    case Bad of
        [] -> io:format("WAVE34_PASS~n");
        _ -> io:format(standard_error, "Failed negatives: ~p~n", [Bad]), halt(1)
    end.
""",
        },
        bug_file="cbor.erl",
        bug_old="encode_num(N) when N > -25 -> <<(16#1f-N):8>>;",
        bug_new="encode_num(N) when N > -25 -> <<(16#20-N):8>>;",
        run_config=cbor_cfg,
        subtopic="erl_cbor_neg_small_bugfix",
    ))

    # A-erl-09 (bugfix): CBOR boolean true/false wire bytes in cbor.erl
    _safe_add(train, errors, "w34_a_erl_cbor_09_bf", lambda: build_bugfix_row(
        task_id="w34_a_erl_cbor_09_bf",
        split="train",
        track=TRACK_A_NAME,
        language="erlang",
        oss_repo=repo2,
        oss_files=["src/cbor.erl"],
        clean_workspace_files={
            "cbor.erl": cbor_erl,
            "driver.escript": """#!/usr/bin/env escript
main(_) ->
    case {cbor:encode(false), cbor:encode(true), cbor:decode(<<16#f4>>), cbor:decode(<<16#f5>>)} of
        {<<16#f4>>, <<16#f5>>, false, true} -> io:format("WAVE34_PASS~n");
        Other -> io:format(standard_error, "Bad bools: ~p~n", [Other]), halt(1)
    end.
""",
        },
        bug_file="cbor.erl",
        bug_old="encode(false) -> <<16#f4>>;\nencode(true) -> <<16#f5>>;",
        bug_new="encode(false) -> <<16#f5>>;\nencode(true) -> <<16#f4>>;",
        run_config=cbor_cfg,
        subtopic="erl_cbor_bool_bugfix",
    ))

    # A-erl-10 (bugfix): CBOR 1-byte positive int (>23) boundary in cbor.erl
    _safe_add(train, errors, "w34_a_erl_cbor_10_bf", lambda: build_bugfix_row(
        task_id="w34_a_erl_cbor_10_bf",
        split="train",
        track=TRACK_A_NAME,
        language="erlang",
        oss_repo=repo2,
        oss_files=["src/cbor.erl"],
        clean_workspace_files={
            "cbor.erl": cbor_erl,
            "driver.escript": """#!/usr/bin/env escript
main(_) ->
    Tests = [0, 23, 24, 25, 255, 256],
    Bad = [N || N <- Tests, cbor:decode(iolist_to_binary(cbor:encode(N))) =/= N],
    case Bad of
        [] -> io:format("WAVE34_PASS~n");
        _ -> io:format(standard_error, "Failed ints: ~p~n", [Bad]), halt(1)
    end.
""",
        },
        bug_file="cbor.erl",
        bug_old="encode_num(N) when N > 23 -> <<16#18, N:8>>;",
        bug_new="encode_num(N) when N > 24 -> <<16#18, N:8>>;",
        run_config=cbor_cfg,
        subtopic="erl_cbor_int24_bugfix",
    ))

    # --- Eval Repo: lordnull/erlnetstr (MIT) — Streaming continuation netstring (2 tasks: 1 exec, 1 bugfix) ---
    repo3 = "lordnull/erlnetstr"
    ns_erl = read_repo_file("erlang", repo3, "src/netstring.erl")
    ns_cfg = {"compile_erls": ["netstring.erl"], "entry": "driver.escript"}

    # A-erl-eval-01 (exec): Chunked/fragmented netstring streaming across length & payload boundaries
    _safe_add(eval_, errors, "w34_a_erl_netstr_eval_01", lambda: build_exec_row(
        task_id="w34_a_erl_netstr_eval_01",
        split="eval",
        track=TRACK_A_NAME,
        language="erlang",
        oss_repo=repo3,
        oss_files=["src/netstring.erl"],
        workspace_files={
            "netstring.erl": ns_erl,
            "driver.escript": """#!/usr/bin/env escript
main(_) ->
    Wire = iolist_to_binary([
        netstring:encode(<<"hello">>),
        netstring:encode(<<"">>),
        netstring:encode(<<"net:string,ok">>)
    ]),
    % Split across length digits, colon, payload, and comma
    C1 = binary:part(Wire, 0, 4),
    C2 = binary:part(Wire, 4, 8),
    C3 = binary:part(Wire, 12, byte_size(Wire) - 12),
    {M1, K1} = netstring:decode(C1),
    {M2, K2} = netstring:decode(C2, K1),
    {M3, _K3} = netstring:decode(C3, K2),
    All = M1 ++ M2 ++ M3,
    io:format("{\\"wire\\":\\"~s\\",\\"chunk_counts\\":[~p,~p,~p],\\"decoded\\":[\\"~s\\",\\"~s\\",\\"~s\\"]}~n",
              [Wire, length(M1), length(M2), length(M3), lists:nth(1, All), lists:nth(2, All), lists:nth(3, All)]).
""",
        },
        run_config=ns_cfg,
        schema_description='JSON object with keys `wire` (string), `chunk_counts` (list of 3 ints), `decoded` (list of 3 strings).',
        subtopic="erl_netstring_chunked_stream",
    ))

    # A-erl-eval-02 (bugfix): Fix digit order reversal in continuation length parsing in netstring.erl
    _safe_add(eval_, errors, "w34_a_erl_netstr_eval_02_bf", lambda: build_bugfix_row(
        task_id="w34_a_erl_netstr_eval_02_bf",
        split="eval",
        track=TRACK_A_NAME,
        language="erlang",
        oss_repo=repo3,
        oss_files=["src/netstring.erl"],
        clean_workspace_files={
            "netstring.erl": ns_erl,
            "driver.escript": """#!/usr/bin/env escript
main(_) ->
    Msg = <<"0123456789abcdef">>, % 16 bytes -> multi-digit length "16:"
    Wire = iolist_to_binary([netstring:encode(Msg), netstring:encode(<<"0123456789xy">>)]),
    {Msgs, _} = netstring:decode(Wire),
    case Msgs of
        [Msg, <<"0123456789xy">>] -> io:format("WAVE34_PASS~n");
        Other -> io:format(standard_error, "Decode mismatch: ~p~n", [Other]), halt(1)
    end.
""",
        },
        bug_file="netstring.erl",
        bug_old="\tLen = list_to_integer(lists:reverse(RawLen), Radix),",
        bug_new="\tLen = list_to_integer(RawLen, Radix),",
        run_config=ns_cfg,
        subtopic="erl_netstring_length_digits_bugfix",
    ))


def build_track_a_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]]]:
    train: list[dict[str, Any]] = []
    eval_: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    _build_go_track_a(train, eval_, errors)
    _build_rust_track_a(train, eval_, errors)
    _build_c_track_a(train, eval_, errors)
    _build_python_track_a(train, eval_, errors)
    _build_ts_track_a(train, eval_, errors)
    _build_erlang_track_a(train, eval_, errors)
    return train, eval_, errors

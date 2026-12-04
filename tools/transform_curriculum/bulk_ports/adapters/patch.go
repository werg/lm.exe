package main

import (
	"encoding/json"
	"io"
	"os"

	"./patch"
)

type Request struct {
	Doc   json.RawMessage `json:"doc"`
	Patch json.RawMessage `json:"patch"`
}

func execute(raw json.RawMessage) any {
	var request Request
	if json.Unmarshal(raw, &request) != nil {
		return map[string]any{"ok": false}
	}
	target, err := jsonpatch.DecodePatch(request.Patch)
	if err != nil {
		return map[string]any{"ok": false}
	}
	data, err := target.Apply(request.Doc)
	if err != nil || !json.Valid(data) {
		return map[string]any{"ok": false}
	}
	return map[string]any{"ok": true, "value": json.RawMessage(data)}
}

func main() {
	input, err := io.ReadAll(os.Stdin)
	var requests []json.RawMessage
	if err != nil || json.Unmarshal(input, &requests) != nil {
		os.Exit(2)
	}
	outputs := make([]any, 0, len(requests))
	for _, request := range requests {
		outputs = append(outputs, execute(request))
	}
	if json.NewEncoder(os.Stdout).Encode(outputs) != nil {
		os.Exit(1)
	}
}

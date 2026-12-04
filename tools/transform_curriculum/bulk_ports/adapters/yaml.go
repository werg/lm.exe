package main

import (
	"encoding/json"
	"io"
	"os"
	"strings"

	"./yaml"
)

func execute(text string) any {
	decoder := yaml.NewDecoder(strings.NewReader(text))
	result := []any{}
	for {
		var document any
		err := decoder.Decode(&document)
		if err == io.EOF {
			break
		}
		if err != nil {
			return map[string]any{"ok": false}
		}
		result = append(result, document)
	}
	value, err := json.Marshal(result)
	if err != nil {
		return map[string]any{"ok": false}
	}
	return map[string]any{"ok": true, "value": json.RawMessage(value)}
}

func main() {
	var requests []string
	if json.NewDecoder(os.Stdin).Decode(&requests) != nil {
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

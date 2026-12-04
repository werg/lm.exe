package main

import (
	"encoding/json"
	"os"
	"strings"

	"./csv"
)

func execute(text string) any {
	reader := csv.NewReader(strings.NewReader(text))
	table, err := reader.ReadAll()
	if err != nil {
		return map[string]any{"ok": false}
	}
	result := []map[string]string{}
	if len(table) != 0 {
		for _, line := range table[1:] {
			record := map[string]string{}
			for i, key := range table[0] {
				record[key] = line[i]
			}
			result = append(result, record)
		}
	}
	return map[string]any{"ok": true, "value": result}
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

// Adapted from BurntSushi/toml cmd/toml-test-decoder.
// The parser and type tagger are the pinned upstream implementations.
package main

import (
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"strconv"
	"strings"
	"unicode/utf8"

	"./toml"
	"./toml/tag"
)

func canonical(value any) any {
	switch node := value.(type) {
	case []any:
		for i, child := range node {
			node[i] = canonical(child)
		}
	case []map[string]any:
		for i, table := range node {
			node[i] = canonical(table).(map[string]any)
		}
	case map[string]any:
		tagName, tagged := node["type"].(string)
		raw, hasRaw := node["value"].(string)
		if len(node) == 2 && tagged && hasRaw {
			switch tagName {
			case "float":
				number, err := strconv.ParseFloat(raw, 64)
				if err == nil && !math.IsNaN(number) && !math.IsInf(number, 0) {
					if number == 0 {
						number = 0.0
					}
					node["value"] = fmt.Sprintf("%016x", math.Float64bits(number))
				}
			case "datetime":
				if strings.HasSuffix(raw, "Z") {
					node["value"] = strings.TrimSuffix(raw, "Z") + "+00:00"
				}
			}
			return node
		}
		for key, child := range node {
			node[key] = canonical(child)
		}
	}
	return value
}

func main() {
	data, err := io.ReadAll(os.Stdin)
	if err != nil || !utf8.Valid(data) {
		os.Exit(2)
	}
	var decoded any
	if _, err := toml.Decode(string(data), &decoded); err != nil {
		os.Exit(2)
	}
	if err := json.NewEncoder(os.Stdout).Encode(canonical(tag.Add("", decoded))); err != nil {
		os.Exit(1)
	}
}

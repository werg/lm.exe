// Feed authored, closed expressions to the pinned Go CEL implementation.
package main

import (
	"encoding/json"
	"os"

	"github.com/google/cel-go/cel"
)

func main() {
	var programs []string
	if err := json.NewDecoder(os.Stdin).Decode(&programs); err != nil {
		panic(err)
	}
	env, err := cel.NewEnv()
	if err != nil {
		panic(err)
	}
	values := make([]map[string]any, len(programs))
	for i, program := range programs {
		tree, issues := env.Compile(program)
		if issues.Err() != nil {
			continue
		}
		compiled, err := env.Program(tree)
		if err != nil {
			continue
		}
		result, _, err := compiled.Eval(map[string]any{})
		if err == nil {
			values[i] = map[string]any{"value": result.Value()}
		}
	}
	if err := json.NewEncoder(os.Stdout).Encode(values); err != nil {
		panic(err)
	}
}

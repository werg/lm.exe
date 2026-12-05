// Evaluate bounded authored CEL expressions with real JSON activations in cel-go.
package main

import (
	"encoding/json"
	"os"
	"reflect"

	"github.com/google/cel-go/cel"
	"google.golang.org/protobuf/types/known/structpb"
)

type test struct {
	Program string
	Input   map[string]any
}

func nativeJSON(value any) any {
	switch v := value.(type) {
	case json.Number:
		if i, err := v.Int64(); err == nil {
			return i
		}
		n, _ := v.Float64()
		return n
	case []any:
		for i, item := range v {
			v[i] = nativeJSON(item)
		}
	case map[string]any:
		for key, item := range v {
			v[key] = nativeJSON(item)
		}
	}
	return value
}

func evaluate(c test) map[string]any {
	var options []cel.EnvOption
	for key := range c.Input {
		options = append(options, cel.Variable(key, cel.DynType))
	}
	env, err := cel.NewEnv(options...)
	if err != nil {
		return map[string]any{"error": "environment"}
	}
	ast, issues := env.Compile(c.Program)
	if issues.Err() != nil {
		return map[string]any{"error": "compile"}
	}
	program, err := env.Program(ast)
	if err != nil {
		return map[string]any{"error": "program"}
	}
	output, _, err := program.Eval(nativeJSON(c.Input))
	if err != nil {
		return map[string]any{"error": "eval"}
	}
	value, err := output.ConvertToNative(reflect.TypeOf((*structpb.Value)(nil)))
	if err != nil {
		return map[string]any{"error": "json"}
	}
	return map[string]any{"value": value.(*structpb.Value).AsInterface()}
}

func main() {
	var cases []test
	decoder := json.NewDecoder(os.Stdin)
	decoder.UseNumber()
	if err := decoder.Decode(&cases); err != nil {
		panic(err)
	}
	output := make([]map[string]any, len(cases))
	for i, c := range cases {
		output[i] = evaluate(c)
	}
	if err := json.NewEncoder(os.Stdout).Encode(output); err != nil {
		panic(err)
	}
}

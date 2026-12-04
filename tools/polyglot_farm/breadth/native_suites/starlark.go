package main

import (
	"encoding/json"
	"fmt"
	"os"
	"strings"

	starjson "go.starlark.net/lib/json"
	"go.starlark.net/lib/math"
	"go.starlark.net/lib/time"
	"go.starlark.net/starlark"
	"go.starlark.net/starlarkstruct"
	"go.starlark.net/starlarktest"
	"go.starlark.net/syntax"
)

type result struct {
	Stdout          string                     `json:"stdout"`
	Globals         map[string]json.RawMessage `json:"globals"`
	RuntimeError    string                     `json:"error,omitempty"`
	AssertionErrors []string                   `json:"assertion_errors,omitempty"`
}

func (r *result) Error(args ...any) {
	r.AssertionErrors = append(r.AssertionErrors, fmt.Sprint(args...))
}

func main() {
	program, err := os.ReadFile(os.Args[1])
	if err != nil {
		panic(err)
	}
	output := result{Globals: make(map[string]json.RawMessage)}
	var stdout strings.Builder
	thread := &starlark.Thread{
		Print: func(_ *starlark.Thread, message string) {
			stdout.WriteString(message + "\n")
		},
		Load: func(_ *starlark.Thread, module string) (starlark.StringDict, error) {
			switch module {
			case "assert.star":
				return starlarktest.LoadAssertModule()
			case "json.star":
				return starlark.StringDict{"json": starjson.Module}, nil
			case "math.star":
				return starlark.StringDict{"math": math.Module}, nil
			case "time.star":
				return starlark.StringDict{"time": time.Module}, nil
			default:
				return nil, fmt.Errorf("unavailable test module %q", module)
			}
		},
	}
	thread.SetMaxExecutionSteps(1000000)
	starlarktest.SetReporter(thread, &output)
	predeclared := starlark.StringDict{
		"struct": starlark.NewBuiltin("struct", starlarkstruct.Make),
	}
	options := &syntax.FileOptions{
		Set:               strings.Contains(string(program), "# option:set"),
		While:             strings.Contains(string(program), "# option:while"),
		Recursion:         strings.Contains(string(program), "# option:recursion"),
		TopLevelControl:   strings.Contains(string(program), "# option:toplevelcontrol"),
		GlobalReassign:    strings.Contains(string(program), "# option:globalreassign"),
		LoadBindsGlobally: strings.Contains(string(program), "# option:loadbindsglobally"),
	}
	globals, err := starlark.ExecFileOptions(options, thread, os.Args[1], program, predeclared)
	if err != nil {
		output.RuntimeError = err.Error()
	}
	output.Stdout = stdout.String()
	encoder, err := starjson.Module.Attr("encode")
	if err != nil {
		panic(err)
	}
	for name, value := range globals {
		if strings.HasPrefix(name, "_") {
			continue
		}
		encoded, err := starlark.Call(thread, encoder, starlark.Tuple{value}, nil)
		if err == nil {
			output.Globals[name] = json.RawMessage(string(encoded.(starlark.String)))
		}
	}
	if err := json.NewEncoder(os.Stdout).Encode(output); err != nil {
		panic(err)
	}
}

package main

import (
	"bytes"
	"os"
	"path"
	"strings"

	"./gitdiff"
)

func validName(name string) bool {
	return name != "" && name != "." && !path.IsAbs(name) &&
		path.Clean(name) == name && name != ".." && !strings.HasPrefix(name, "../")
}

func apply(filename string) bool {
	raw, err := os.ReadFile(filename)
	if err != nil {
		return false
	}
	changes, _, err := gitdiff.Parse(bytes.NewReader(raw))
	if err != nil || len(changes) == 0 {
		return false
	}
	pending := make(map[string][]byte)
	for _, change := range changes {
		file := change.OldName
		if !validName(file) || change.NewName != file || change.IsBinary ||
			change.IsNew || change.IsDelete || change.IsCopy || change.IsRename {
			return false
		}
		if _, exists := pending[file]; exists {
			return false
		}
		original, err := os.ReadFile(file)
		if err != nil {
			return false
		}
		var result bytes.Buffer
		if err := gitdiff.Apply(&result, bytes.NewReader(original), change); err != nil {
			return false
		}
		pending[file] = result.Bytes()
	}
	for file, contents := range pending {
		if err := os.WriteFile(file, contents, 0o644); err != nil {
			return false
		}
	}
	return true
}

func main() {
	for _, filename := range os.Args[1:] {
		if !apply(filename) {
			os.Exit(1)
		}
	}
}

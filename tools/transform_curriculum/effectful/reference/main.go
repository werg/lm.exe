package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
)

type Step struct {
	ID     string          `json:"id"`
	Method string          `json:"method"`
	Path   string          `json:"path"`
	Op     string          `json:"op"`
	Key    string          `json:"key"`
	Value  json.RawMessage `json:"value"`
}

type Work struct {
	Steps []Step `json:"steps"`
}

type outcome struct {
	OK   bool                `json:"ok"`
	Rows [][]json.RawMessage `json:"rows"`
}

func fail(err error) {
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

func exchange(method, path string, body []byte) (int, []byte) {
	req, err := http.NewRequest(method, os.Getenv("EFFECT_URL")+path, bytes.NewReader(body))
	fail(err)
	if path != "/sqlite" {
		req.Header.Set("Accept", "application/json")
	}
	if len(body) != 0 {
		req.Header.Set("Content-Type", "application/json")
	}
	response, err := http.DefaultClient.Do(req)
	fail(err)
	defer response.Body.Close()
	reply, err := io.ReadAll(response.Body)
	fail(err)
	return response.StatusCode, reply
}

func sql(statement string, parameters ...any) outcome {
	if parameters == nil {
		parameters = []any{}
	}
	payload, err := json.Marshal(map[string]any{"sql": statement, "params": parameters})
	fail(err)
	_, reply := exchange("POST", "/sqlite", payload)
	var answer outcome
	fail(json.Unmarshal(reply, &answer))
	if !answer.OK {
		fail(fmt.Errorf("SQLite operation failed"))
	}
	return answer
}

func runSQLite(work Work) map[string]any {
	sql("PRAGMA journal_mode = DELETE")
	sql("PRAGMA synchronous=OFF")
	sql("CREATE TABLE IF NOT EXISTS \"unnamed\" (key TEXT PRIMARY KEY, value BLOB)")
	active := false
	answers := make(map[string]any)
	for _, step := range work.Steps {
		switch step.Op {
		case "put":
			if !active {
				sql("BEGIN")
				active = true
			}
			var value string
			fail(json.Unmarshal(step.Value, &value))
			sql("REPLACE INTO \"unnamed\" (key, value) VALUES (?,?)", step.Key, value)
		case "get":
			reply := sql("SELECT value FROM \"unnamed\" WHERE key = ?", step.Key)
			answers[step.ID] = reply.Rows[0][0]
		case "commit":
			if active {
				sql("COMMIT")
				active = false
			}
		default:
			fail(fmt.Errorf("unsupported operation: %q", step.Op))
		}
	}
	if active {
		sql("ROLLBACK")
	}
	return answers
}

func runHTTP(work Work) map[string]any {
	answers := make(map[string]any)
	for _, step := range work.Steps {
		status, reply := exchange(step.Method, step.Path, step.Value)
		answers[step.ID] = map[string]any{"status": status, "response": json.RawMessage(reply)}
	}
	return answers
}

func main() {
	var work Work
	fail(json.NewDecoder(os.Stdin).Decode(&work))
	var output any
	switch os.Args[1] {
	case "http":
		output = runHTTP(work)
	case "sqlite":
		output = runSQLite(work)
	default:
		fail(fmt.Errorf("unknown interface"))
	}
	fail(json.NewEncoder(os.Stdout).Encode(output))
}

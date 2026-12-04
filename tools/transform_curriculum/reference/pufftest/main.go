// Port of madler/zlib's contrib/puff/pufftest.c valid raw-stream CLI.
// See the accompanying upstream LICENSE.
package main

import (
	"bytes"
	"compress/flate"
	"fmt"
	"io"
	"os"
	"strconv"
	"strings"
)

func run(args []string) int {
	var write bool
	var name string
	var skip uint64
	for _, arg := range args {
		switch {
		case arg == "-w":
			write = true
		case len(arg) > 1 && arg[0] == '-' && arg[1] >= '0' && arg[1] <= '9':
			digits := strings.TrimLeft(arg[1:], "0123456789")
			skip, _ = strconv.ParseUint(arg[1:len(arg)-len(digits)], 10, 32)
		case strings.HasPrefix(arg, "-"):
			fmt.Fprintf(os.Stderr, "invalid option %s\n", arg)
			return 3
		case name != "":
			fmt.Fprintln(os.Stderr, "only one file name allowed")
			return 3
		default:
			name = arg
		}
	}
	var stream []byte
	if name == "" {
		stream, _ = io.ReadAll(os.Stdin)
		name = "<stdin>"
	} else {
		stream, _ = os.ReadFile(name)
	}
	if len(stream) == 0 {
		fmt.Fprintf(os.Stderr, "could not read %s, or it was empty\n", name)
		return 3
	}
	if skip >= uint64(len(stream)) {
		fmt.Fprintf(os.Stderr, "skip request of %d leaves no input\n", skip)
		return 3
	}
	input := bytes.NewReader(stream[skip:])
	decoder := flate.NewReader(input)
	output := io.Writer(io.Discard)
	if write {
		output = os.Stdout
	}
	n, err := io.Copy(output, decoder)
	decoder.Close()
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}
	fmt.Fprintf(os.Stderr, "puff() succeeded uncompressing %d bytes\n", n)
	if input.Len() > 0 {
		fmt.Fprintf(os.Stderr, "%d compressed bytes unused\n", input.Len())
	}
	return 0
}

func main() {
	os.Exit(run(os.Args[1:]))
}

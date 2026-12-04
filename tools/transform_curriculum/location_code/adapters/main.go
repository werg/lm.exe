package main

import (
	olc "./olc"
	"bufio"
	"fmt"
	"math"
	"os"
	"strconv"
	"strings"
)

func number(s string) float64 {
	v, err := strconv.ParseFloat(s, 64)
	if err != nil {
		panic(err)
	}
	return v
}
func bit(b bool) int {
	if b {
		return 1
	}
	return 0
}

func main() {
	s := bufio.NewScanner(os.Stdin)
	for s.Scan() {
		a := strings.Split(s.Text(), "\t")
		switch a[0] {
		case "encode":
			fmt.Println(olc.Encode(number(a[1]), number(a[2]), int(number(a[3]))))
		case "shorten", "recover":
			operation := olc.Shorten
			if a[0] == "recover" {
				operation = olc.RecoverNearest
			}
			result, err := operation(a[1], number(a[2]), number(a[3]))
			if err != nil {
				panic(err)
			}
			fmt.Println(result)
		case "validity":
			fmt.Printf("%d\t%d\t%d\n", bit(olc.Check(a[1]) == nil), bit(olc.CheckShort(a[1]) == nil), bit(olc.CheckFull(a[1]) == nil))
		case "decode":
			area, err := olc.Decode(a[1])
			if err != nil {
				panic(err)
			}
			fmt.Printf("%d\t%d\t%d\t%d\t%d\n", area.Len, int64(math.Round(area.LatLo*25000000)), int64(math.Round(area.LngLo*8192000)), int64(math.Round(area.LatHi*25000000)), int64(math.Round(area.LngHi*8192000)))
		default:
			panic("unknown operation")
		}
	}
	if err := s.Err(); err != nil {
		panic(err)
	}
}

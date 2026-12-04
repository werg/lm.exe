"""TSV stdin/stdout adapter for the upstream Open Location Code package."""
import sys
from openlocationcode import openlocationcode as olc


def execute(op, args):
    if op == "validity":
        return "\t".join(str(int(check(args[0]))) for check in (olc.isValid, olc.isShort, olc.isFull))
    if op == "encode":
        return olc.encode(float(args[0]), float(args[1]), int(args[2]))
    if op == "decode":
        a = olc.decode(args[0])
        bounds = [round(x * scale) for x, scale in zip(
            (a.latitudeLo, a.longitudeLo, a.latitudeHi, a.longitudeHi), (25000000, 8192000) * 2)]
        return "\t".join(map(str, [a.codeLength, *bounds]))
    method = {"shorten": olc.shorten, "recover": olc.recoverNearest}[op]
    return method(args[0], float(args[1]), float(args[2]))


for line in sys.stdin:
    operation, *fields = line.rstrip("\n").split("\t")
    print(execute(operation, fields))

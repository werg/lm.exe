"""Call the original Wireworld engine with authored world positions."""

import json
import sys
from engine import Engine, Color

worlds = []
for program in json.load(sys.stdin):
    colors = {"=": Color.yellow, "-": Color.red, "#": Color.blue}
    board = {color: [] for color in Color}
    for y, row in enumerate(program.splitlines()):
        for x, ch in enumerate(row):
            if ch != " ":
                board[colors[ch]].append((x, y))
    engine = Engine(board)
    frames = []
    for _ in range(2):
        state = engine.tick()
        position = {p: ch for ch, color in colors.items() for p in state[color]}
        xs, ys = zip(*position)
        frame = "".join(
            "".join(position.get((x, y), " ") for x in range(min(xs), max(xs) + 1))
            + "\n"
            for y in range(min(ys), max(ys) + 1)
        )
        frames.append({"origin": [min(xs), min(ys)], "frame": frame})
    worlds.append(frames)
print(json.dumps(worlds))

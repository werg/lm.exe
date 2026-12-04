"""Observe every occupied cell after native synchronous evolution, including its world position."""
from io import StringIO
import json
import sys
import random

from alpaca.analysis import construct_representation_map, get_default_state
from alpaca.eval import evolve_playfield
from alpaca.parser import Parser
from alpaca.playfield import Playfield


def observe(case):
    module = Parser(case['spec']).alpaca()
    default = get_default_state(module)
    codec = construct_representation_map(module)
    random.getrandbits = lambda n: int(case['input']['guess'])
    board = Playfield(default, codec)
    board.load(StringIO(case['program']))
    for _ in range(case['input']['generations']):
        new = Playfield(default, codec)
        evolve_playfield(board, new, module)
        new.recalculate_limits()
        board = new
    return {'origin': [board.min_x,board.min_y] if board.min_x is not None else None, 'frame':str(board)}


if __name__ == '__main__':
    print(json.dumps([observe(c) for c in json.load(sys.stdin)]))

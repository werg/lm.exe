"""Describe visible full-observation replies without changing their scores."""

import json
from pathlib import PurePosixPath

from tinker_multimodal.semantic_json import parse, typed


JSON_ERRORS = (ValueError, UnicodeError, RecursionError)


def _whitespace(text, offset):
    while offset < len(text) and text[offset] in ' \t\r\n':
        offset += 1
    return offset


def _member_starts(text, opening):
    """Yield direct object keys with a visible colon, including a partial final value."""
    decoder = json.JSONDecoder()
    offset = _whitespace(text, opening + 1)
    while offset < len(text) and text[offset] == '"':
        try:
            key, end = decoder.raw_decode(text, offset)
            separator = _whitespace(text, end)
            if separator == len(text) or text[separator] != ':':
                return
            start = _whitespace(text, separator + 1)
            yield key, start
            _, end = decoder.raw_decode(text, start)
        except (ValueError, RecursionError):
            return
        offset = _whitespace(text, end)
        if offset == len(text) or text[offset] != ',':
            return
        offset = _whitespace(text, offset + 1)


def _visible_world_prefix(text):
    opening = _whitespace(text, 0)
    if text[opening:opening + 1] == '{':
        for key, start in _member_starts(text, opening):
            if key == 'world' and text[start:start + 1] == '{':
                return {path for path, _ in _member_starts(text, start)}
    return set()


def _paths_and_parents(paths):
    result = set(paths)
    result.update(parent.as_posix() for path in tuple(result) for parent in PurePosixPath(path).parents if parent.parts)
    return result


def diagnose_full_observation(visible, *, gold_json, implementation_paths, initial_paths=()):
    """Inspect raw visible text against a full native JSON observation.

    Paths use relative POSIX names from the read-only implementation and mutable
    fixture. A truncated prefix can establish presence only for complete direct
    world keys, so missing evidence is represented by None. The brace check is
    counterfactual and does not change the supplied reply or its grade.
    """
    gold = parse(gold_json.encode())
    if not isinstance(gold, dict) or not isinstance(gold.get('world'), dict):
        raise ValueError('expected a native full observation with a world object')
    result = {'json_parsed': False, 'one_missing_closing_brace_matches_native': False,
              'world_visibility': 'unknown', 'readonly_world_paths': None}
    if not isinstance(visible, str):
        return result

    readonly = _paths_and_parents(implementation_paths) - _paths_and_parents(initial_paths) - gold['world'].keys()
    try:
        body = parse(visible.encode())
    except JSON_ERRORS:
        try:
            body = parse((visible + '}').encode())
        except JSON_ERRORS:
            keys = _visible_world_prefix(visible)
            if keys:
                result['world_visibility'] = 'prefix'
                result['readonly_world_paths'] = sorted(keys & readonly) or None
            return result
        result['one_missing_closing_brace_matches_native'] = typed(body) == typed(gold)
    else:
        result['json_parsed'] = True
    if isinstance(body, dict) and isinstance(body.get('world'), dict):
        result['world_visibility'] = 'complete'
        result['readonly_world_paths'] = sorted(body['world'].keys() & readonly)
    return result

"""Python repair starters and their localized changes."""

NORMALIZE = r'''import re


def normalizePath(path, stripTrailing=True):
    if not isinstance(path, str):
        raise TypeError('expected path to be a string')
    if path in ('/', '\\'):
        return '/'
    if len(path) <= 1:
        return path
    prefix = ''
    if len(path) > 4 and path.startswith(('\\\\?\\', '\\\\.\\')):
        path = path[2:]
        prefix = '//'
    segments = re.split(r'[/\\]+', path)
    if stripTrailing and segments[-1] == '':
        segments.pop()
    return prefix + '/'.join(segments)
'''

INDENT = r'''import math
import re


_MISSING = object()
_BREAKS = '\n\r\u2028\u2029'
_WS = '\t\v\f \u00a0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a\u202f\u205f\u3000\ufeff'


class RangeError(ValueError):
    pass


def _type(value):
    if value is _MISSING:
        return 'undefined'
    if isinstance(value, str):
        return 'string'
    if isinstance(value, bool):
        return 'boolean'
    if isinstance(value, (int, float)):
        return 'number'
    return 'object'


def _truthy(value):
    kind = _type(value)
    if kind == 'number':
        return value != 0 and not math.isnan(value)
    return value is not None and value is not _MISSING and value is not False and value != ''


def _replacement(pattern, text, anchor):
    return re.sub(r"\$[$&`']", lambda match: {
        '$': '$', '&': '', '`': text[:anchor], "'": text[anchor:],
    }[match[0][1]], pattern)


def indentString(string=_MISSING, count=None, options=None):
    if count is None:
        count = 1
    if options is None:
        options = {}
    if not isinstance(options, dict):
        options = {}
    indent = options.get('indent', ' ')
    include_empty = _truthy(options.get('includeEmptyLines', False))
    if not isinstance(string, str):
        raise TypeError(f'Expected `input` to be a `string`, got `{_type(string)}`')
    if _type(count) != 'number':
        raise TypeError(f'Expected `count` to be a `number`, got `{_type(count)}`')
    if count < 0:
        raise RangeError(f'Expected `count` to be at least 0, got `{count:g}`')
    if not isinstance(indent, str):
        raise TypeError(f'Expected `options.indent` to be a `string`, got `{_type(indent)}`')
    if count == 0:
        return string
    if math.isinf(count):
        raise RangeError('Invalid count value: Infinity')
    indent *= 0 if math.isnan(count) else int(count)
    anchors = [0, *(match.end() for match in re.finditer(r'\r\n|[\r\n\u2028\u2029]', string))]
    pieces = []
    for i, start in enumerate(anchors):
        end = anchors[i + 1] if i + 1 < len(anchors) else len(string)
        line = string[start:end]
        if include_empty or line.strip(_WS + _BREAKS):
            pieces.append(_replacement(indent, string, start))
        pieces.append(line)
    return ''.join(pieces)
'''

REPAIRS = {
    'normalize-path': [('if stripTrailing and segments', 'if stripTrailing is not False and segments')],
    'indent-string': [
        ("def indentString(string=_MISSING, count=None, options=None):\n    if count is None:\n        count = 1\n",
         "def indentString(string=_MISSING, count=1, options=None):\n"),
        ("options=None):\n    if options is None:\n        options = {}\n",
         "options=_MISSING):\n    if options is None:\n"
         "        raise TypeError(\"Cannot read properties of null (reading 'indent')\")\n"),
    ],
}

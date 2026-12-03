"""Bounded substitutions for text patterns and regular expressions."""

from string import Formatter

import regex


MAX_TEXT = 65536
REGEX_TIMEOUT = .25


def limited(parts):
    result = []
    length = 0
    for part in parts:
        length += len(part)
        if length > MAX_TEXT:
            raise ValueError(f"The text exceeds {MAX_TEXT} characters.")
        result.append(part)
    return "".join(result)


def substitute(template, values):
    def parts():
        for literal, key, specification, conversion in Formatter().parse(template):
            yield literal
            if key is None:
                continue
            if specification or conversion or key not in values:
                raise ValueError(f"No value available for {{{key}}}.")
            yield values[key] or ""

    return limited(parts())


def groups(match):
    return {**{str(index): value for index, value in enumerate((match[0], *match.groups()))}, **match.groupdict()}


def expression(pattern):
    if len(pattern) > 4096:
        raise ValueError("The regular expression exceeds 4,096 characters.")
    try:
        return regex.compile(pattern)
    except regex.error as exc:
        raise ValueError(f"Invalid regular expression. {exc}") from exc

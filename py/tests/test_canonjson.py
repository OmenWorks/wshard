"""Tests for zero-dependency RFC 8785 / GLYPH SPEC-CANON canonical JSON."""

from __future__ import annotations

import math

import pytest

from wshard._canonjson import (
    MAX_SAFE_INT,
    CanonError,
    canon_json,
    from_json_loose,
    is_canonical,
)


TRICKY_VALUES = [
    None,
    True,
    False,
    0,
    -1,
    1,
    42,
    MAX_SAFE_INT,
    -MAX_SAFE_INT,
    0.0,
    -0.0,
    30.0,
    -30.0,
    30.5,
    -30.5,
    1e-6,
    1e-5,
    1e-4,
    0.0001,
    -0.00001,
    1e5,
    1e6,
    1e20,
    1e-20,
    999999999999999.8,
    0.1 + 0.2,
    "",
    "<>&",
    "<script>a&b>c</script>",
    "\b\f\n\r\t\"\\",
    "".join(chr(c) for c in range(0x20)),
    "a\u2028b\u2029c",
    "caf\u00e9 \u4e2d\u6587 \U0001f680",
    [],
    {},
    {"z": 1, "a": 2, "\u00e4": 3, "b": 4},
    {
        "nested": {
            "b": [0, 0.0, -0.0, 30.0, 30.5, 1e-6, True, False, None],
            "a": "<>&\u2028\u2029\b\f\n\r\t\x00\x1f",
        },
        "empty": {},
    },
]


@pytest.mark.parametrize("val", TRICKY_VALUES)
def test_matches_glyph_canon_json_byte_for_byte(val):
    """_canonjson.canon_json must match glyph.canon_json byte-for-byte."""
    glyph = pytest.importorskip("glyph")
    expected = glyph.canon_json(glyph.from_json_loose(val))
    got = canon_json(val)
    got_loose = canon_json(from_json_loose(val))
    assert got == expected
    assert got_loose == expected
    assert is_canonical(got) is True
    assert is_canonical(got.encode("utf-8")) is True
    assert glyph.is_canonical(got.encode("utf-8")) is True


def test_raw_html_and_line_separators():
    """RFC 8785 leaves <, >, &, U+2028, and U+2029 unescaped."""
    out = canon_json({"s": "<>&\u2028\u2029"})
    assert out == '{"s":"<>&\u2028\u2029"}'
    assert "\\u003c" not in out
    assert "\\u003e" not in out
    assert "\\u0026" not in out
    assert "\\u2028" not in out
    assert "\\u2029" not in out


def test_c0_control_escapes():
    """Short forms for \\b \\f \\n \\r \\t and lowercase \\u00xx for other C0 controls."""
    assert canon_json("\b\f\n\r\t\"\\") == r'"\b\f\n\r\t\"\\"'
    assert canon_json("\x00\x01\x07\x0b\x1f") == r'"\u0000\u0001\u0007\u000b\u001f"'


def test_whole_number_floats_render_without_dot_zero():
    assert canon_json(0.0) == "0"
    assert canon_json(-0.0) == "0"
    assert canon_json(30.0) == "30"
    assert canon_json(-30.0) == "-30"
    assert canon_json(30.5) == "30.5"
    assert canon_json(1e-6) == "1e-06"


@pytest.mark.parametrize("bad_int", [2**53, -(2**53), 2**53 + 1, 2**63, -(2**63)])
def test_rejects_ints_outside_safe_bound(bad_int):
    with pytest.raises(CanonError):
        canon_json(bad_int)
    with pytest.raises(CanonError):
        from_json_loose(bad_int)
    assert is_canonical(str(bad_int)) is False


@pytest.mark.parametrize("bad_float", [float("nan"), float("inf"), float("-inf")])
def test_rejects_non_finite_floats(bad_float):
    with pytest.raises(CanonError):
        canon_json(bad_float)
    with pytest.raises(CanonError):
        from_json_loose(bad_float)


@pytest.mark.parametrize(
    "non_canon",
    [
        b'{"b":1,"a":2}',          # unsorted keys
        b'{"a": 1}',               # whitespace
        b'{"a":1,"a":1}',          # duplicate keys
        b'{"a":30.0}',             # whole-number float with .0
        b'{"a":-0.0}',             # negative zero
        b"NaN",                    # non-finite
        b"Infinity",               # non-finite
        b'{"a":9007199254740992}', # 2^53 out of safe range
        b'{"a":"\\u003c"}',        # over-escaped <
        b"not json",
    ],
)
def test_is_canonical_rejects_non_canonical(non_canon):
    assert is_canonical(non_canon) is False

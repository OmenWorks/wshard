r"""
Zero-dependency glyph SPEC-CANON (§1–§4) canonical JSON serializer
(with RFC 8785 §3.2.2.2 string escaping).

Produces byte-for-byte identical output to ``glyph.canon_json`` (and Go's
``MarshalCanonJSON``) with zero third-party dependencies:
  - Object keys sorted strictly by UTF-8 byte order
  - Zero insignificant whitespace (``","`` and ``":"``)
  - RFC 8785 §3.2.2.2 string escaping (``\"``, ``\\``, ``\b``, ``\f``, ``\n``,
    ``\r``, ``\t``, ``\u00xx`` for other C0 controls; raw UTF-8 for ``<``,
    ``>``, ``&``, U+2028, U+2029, and all non-ASCII Unicode)
  - Whole-number floats within ``±(2^53 - 1)`` render without ``.0`` (e.g.,
    ``30.0`` -> ``"30"``, ``-0.0`` -> ``"0"``), matching ``glyph.canon_json``
    and Go ``strconv.FormatFloat(v, 'g', -1, 64)``
  - Strict safe-integer enforcement: integers outside ``±(2^53 - 1)`` and
    non-finite floats (NaN/Inf) are rejected with ``CanonError`` (a subclass
    of ``ValueError``) rather than silently losing precision.
"""

from __future__ import annotations

import json
import math
from typing import Any, List, Tuple, Union

# IEEE-754 double exact integer bound: ±(2^53 - 1) = ±9007199254740991.
MAX_SAFE_INT = (1 << 53) - 1
MAX_DEPTH = 256


class CanonError(ValueError):
    """Raised when a value cannot be canonically serialized."""


def _quote(s: str) -> str:
    """RFC 8785 §3.2.2.2 string escaping.

    Python's ``json.dumps(s, ensure_ascii=False)`` escapes ``"``, ``\\``,
    ``\\b``, ``\\f``, ``\\n``, ``\\r``, ``\\t`` with short forms, remaining C0
    controls (0x00..0x1F) with lowercase ``\\u00xx``, and emits ``<``, ``>``,
    ``&``, U+2028, U+2029, and all other valid Unicode characters raw.
    """
    # Ensure string is valid UTF-8 (rejects lone surrogates).
    try:
        s.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise CanonError(f"string is not valid UTF-8: {exc}") from exc
    return json.dumps(s, ensure_ascii=False)


def _canon_float(f: float) -> str:
    """Canonicalize a finite float matching glyph.canon_json / Go FormatFloat('g', -1, 64)."""
    if not math.isfinite(f):
        raise CanonError("non-finite float is not allowed in canonical JSON")

    # Whole numbers within the safe integer window render as integers (-0.0 -> "0", 30.0 -> "30").
    if f == 0.0:
        return "0"
    if f.is_integer() and abs(f) <= MAX_SAFE_INT:
        return str(int(f))

    neg = math.copysign(1.0, f) < 0
    abs_f = abs(f)
    r = repr(abs_f)

    if "e" in r or "E" in r:
        mant_str, exp_str = r.lower().split("e")
        py_exp = int(exp_str)
        sign_char = "+" if py_exp >= 0 else "-"
        s = f"{mant_str}e{sign_char}{abs(py_exp):02d}"
    else:
        # Compute exact decimal exponent E from decimal digits (never math.log10,
        # which can round the wrong way just below a power of 10).
        if "." in r:
            int_p, frac_p = r.split(".")
        else:
            int_p, frac_p = r, ""
        if int_p != "0":
            E = len(int_p) - 1
        else:
            stripped = frac_p.lstrip("0")
            E = -(len(frac_p) - len(stripped)) - 1

        if E >= 6 or E <= -5:
            if "." in r:
                if int_p == "0":
                    all_digits = frac_p.lstrip("0").rstrip("0") or "0"
                else:
                    all_digits = (int_p + frac_p).rstrip("0") or "0"
            else:
                all_digits = r.rstrip("0") or "0"

            if len(all_digits) == 1:
                mant = all_digits
            else:
                mant = all_digits[0] + "." + all_digits[1:]

            sign_char = "+" if E >= 0 else "-"
            s = f"{mant}e{sign_char}{abs(E):02d}"
        else:
            s = r
            if "." not in s and "e" not in s:
                s += ".0"

    return ("-" if neg else "") + s


def _normalize(val: Any, depth: int) -> Any:
    """Validate and normalize a Python/JSON value for canonical serialization."""
    if depth >= MAX_DEPTH:
        raise CanonError(f"nesting depth exceeds {MAX_DEPTH}")

    if val is None:
        return None
    if isinstance(val, bool):
        return val
    # Handle numpy 0-d scalar types without requiring numpy as a hard import here.
    # Non-scalar np.ndarray (ndim != 0) is rejected as unsupported below.
    if (
        type(val).__module__ == "numpy"
        and hasattr(val, "item")
        and callable(val.item)
        and getattr(val, "ndim", None) == 0
    ):
        val = val.item()
        if isinstance(val, bool):
            return val
    if isinstance(val, int):
        if abs(val) > MAX_SAFE_INT:
            raise CanonError(
                f"integer {val} exceeds +/-2^53-1 safe canonical JSON bound"
            )
        return val
    if isinstance(val, float):
        if not math.isfinite(val):
            raise CanonError("non-finite float is not allowed in canonical JSON")
        if val == 0.0:
            return 0
        if val.is_integer() and abs(val) <= MAX_SAFE_INT:
            return int(val)
        return val
    if isinstance(val, str):
        try:
            val.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise CanonError(f"string is not valid UTF-8: {exc}") from exc
        return val
    if isinstance(val, (list, tuple)):
        return [_normalize(item, depth + 1) for item in val]
    if isinstance(val, dict):
        out = {}
        for k, v in val.items():
            if not isinstance(k, str):
                raise CanonError(
                    f"JSON object key must be str, got {type(k).__name__}"
                )
            try:
                k.encode("utf-8")
            except UnicodeEncodeError as exc:
                raise CanonError(f"object key is not valid UTF-8: {exc}") from exc
            out[k] = _normalize(v, depth + 1)
        return out
    raise CanonError(f"unsupported type for canonical JSON: {type(val).__name__}")


def from_json_loose(val: Any) -> Any:
    """Validate and normalize a JSON-compatible Python object for ``canon_json``.

    Accepts parsed Python values (dict, list, str, int, float, bool, None) —
    matching ``glyph.from_json_loose``'s calling convention — while enforcing
    strict safe-integer bounds ``±(2^53 - 1)`` and finite floats.
    """
    try:
        return _normalize(val, 0)
    except RecursionError as exc:
        raise CanonError(f"nesting depth exceeds {MAX_DEPTH}") from exc


def _canon(val: Any, depth: int) -> str:
    if depth >= MAX_DEPTH:
        raise CanonError(f"nesting depth exceeds {MAX_DEPTH}")

    if val is None:
        return "null"
    if isinstance(val, bool):
        return "true" if val else "false"
    if (
        type(val).__module__ == "numpy"
        and hasattr(val, "item")
        and callable(val.item)
        and getattr(val, "ndim", None) == 0
    ):
        val = val.item()
        if isinstance(val, bool):
            return "true" if val else "false"
    if isinstance(val, int):
        if abs(val) > MAX_SAFE_INT:
            raise CanonError(
                f"integer {val} exceeds +/-2^53-1 safe canonical JSON bound"
            )
        return str(val)
    if isinstance(val, float):
        return _canon_float(val)
    if isinstance(val, str):
        return _quote(val)
    if isinstance(val, (list, tuple)):
        parts: List[str] = []
        for x in val:
            parts.append(_canon(x, depth + 1))
        return "[" + ",".join(parts) + "]"
    if isinstance(val, dict):
        items: List[Tuple[bytes, str, Any]] = []
        for k, v in val.items():
            if not isinstance(k, str):
                raise CanonError(
                    f"JSON object key must be str, got {type(k).__name__}"
                )
            try:
                kb = k.encode("utf-8")
            except UnicodeEncodeError as exc:
                raise CanonError(f"object key is not valid UTF-8: {exc}") from exc
            items.append((kb, k, v))
        items.sort(key=lambda t: t[0])
        parts = []
        for _, k, v in items:
            parts.append(_quote(k) + ":" + _canon(v, depth + 1))
        return "{" + ",".join(parts) + "}"
    raise CanonError(f"unsupported type for canonical JSON: {type(val).__name__}")


def canon_json(val: Any) -> str:
    """Serialize *val* to glyph SPEC-CANON canonical JSON text."""
    try:
        return _canon(val, 0)
    except RecursionError as exc:
        raise CanonError(f"nesting depth exceeds {MAX_DEPTH}") from exc


def _reject_constant(token: str) -> None:
    raise CanonError(f"non-finite JSON constant not allowed: {token}")


def _no_duplicate_keys(pairs: List[Tuple[str, Any]]) -> dict:
    obj = {}
    for k, v in pairs:
        if k in obj:
            raise CanonError(f"duplicate JSON object key: {k!r}")
        obj[k] = v
    return obj


def is_canonical(data: Union[bytes, str]) -> bool:
    """Return True iff *data* is already in exact canonical JSON byte form."""
    if isinstance(data, str):
        try:
            raw = data.encode("utf-8")
        except UnicodeEncodeError:
            return False
    elif isinstance(data, (bytes, bytearray, memoryview)):
        raw = bytes(data)
    else:
        return False

    try:
        text = raw.decode("utf-8")
        parsed = json.loads(
            text,
            parse_constant=_reject_constant,
            object_pairs_hook=_no_duplicate_keys,
        )
        return canon_json(parsed).encode("utf-8") == raw
    except (ValueError, OverflowError, RecursionError, UnicodeError):
        return False

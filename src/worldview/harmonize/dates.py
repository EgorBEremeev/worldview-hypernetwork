"""Лексические датировки ORACC и явные преобразования календаря."""

import re

from worldview.core import historical_to_astronomical


_FIELDS = ("period", "date_of_origin", "dates_referenced", "date_remarks")
_TEXT_KINDS = {"period": "period", "date_remarks": "remark"}
_ZERO_X = r"[0Xx]+"
_ONLY_ZERO_X = re.compile(rf"{_ZERO_X}(?:[ .-]+{_ZERO_X})*")
_MARKER = re.compile(rf"{_ZERO_X}|--")


def _date_components(text: str) -> tuple[str, dict | None]:
    stripped = text.strip()
    only_zero_x = _ONLY_ZERO_X.fullmatch(stripped) is not None
    kind = "unparsed"
    separator = None
    parts = []
    for delimiter, count, label in ((" - ", 3, "regnal_hyphen"), (".", 4, "regnal_dot")):
        split = [piece.strip() for piece in stripped.split(delimiter)]
        if len(split) == count and all(split):
            kind, separator, parts = label, delimiter, split
            break
    if only_zero_x:
        kind = "unknown_markers"
        if not parts:
            parts = re.findall(_ZERO_X, stripped)
    if not parts:
        return kind, None

    tokens = [{"text": part, "marker": _MARKER.fullmatch(part) is not None} for part in parts]
    return kind, {
        "separator": separator,
        "tokens": tokens,
        "all_markers": all(token["marker"] for token in tokens),
        "has_alternatives": "//" in stripped,
    }


def oracc_time(native: dict) -> list[dict]:
    """Сохранить четыре нативные временные поддержки и лексические формы дат."""
    if not isinstance(native, dict):
        raise ValueError("ORACC: ожидается словарь нативных полей")
    result = []
    for field in _FIELDS:
        raw = native.get(field)
        kind, components = "missing", None
        if field not in native:
            presence = "absent"
        elif raw is None:
            presence = "null"
        elif isinstance(raw, str) and not raw.strip():
            presence = "blank"
        else:
            presence = "present"
            if not isinstance(raw, str):
                kind = "invalid"
            elif field in _TEXT_KINDS:
                kind = _TEXT_KINDS[field]
            else:
                kind, components = _date_components(raw)
        result.append({
            "field": field,
            "presence": presence,
            "raw": raw,
            "kind": kind,
            "components": components,
            "absolute_interval": None,
        })
    return result


def absolute_interval(
    start: int | None, end: int | None, *, calendar: str, basis: str,
) -> dict | None:
    """Привести известные границы к астрономической шкале с явным основанием."""
    if calendar not in ("historical", "astronomical"):
        raise ValueError("calendar: укажите historical или astronomical")
    if not isinstance(basis, str) or not basis.strip():
        raise ValueError("basis: требуется именованное основание интервала")
    for bound in (start, end):
        if bound is not None and (isinstance(bound, bool) or not isinstance(bound, int)):
            raise ValueError("границы интервала должны быть целыми годами или None")
    if calendar == "historical":
        lower, upper = historical_to_astronomical(start), historical_to_astronomical(end)
    else:
        lower, upper = start, end
    if lower is None or upper is None:
        return None
    if lower > upper:
        raise ValueError("начальная граница следует за конечной")
    return {
        "start": lower,
        "end": upper,
        "calendar": "astronomical",
        "source_calendar": calendar,
        "source_start": start,
        "source_end": end,
        "basis": basis,
    }

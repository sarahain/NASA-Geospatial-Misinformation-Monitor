"""Extract the event date a post refers to, relative to its publication time.

Handles explicit dates (2026-10-21, 10/21/2026, Oct 21, 21 October 2026),
relative expressions (today, tonight, this morning, yesterday, last night,
N days ago, last week, on Monday) and falls back to the publication date.
Returns the date, the matched expression and an uncertainty window in days so
verification can widen its temporal search when the reference is vague.
"""
import re
from datetime import date, datetime, timedelta, timezone

MONTHS = {m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov",
                                      "dec"], start=1)}
WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
_MONTH_RE = r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"

PATTERNS = [
    ("iso", re.compile(r"\b(20\d{2})-(\d{1,2})-(\d{1,2})\b")),
    ("us_numeric", re.compile(r"\b(\d{1,2})/(\d{1,2})(?:/(\d{2,4}))?\b")),
    ("month_day", re.compile(_MONTH_RE + r"\.?\s+(\d{1,2})(?:st|nd|rd|th)?(?:,?\s+(20\d{2}))?\b")),
    ("day_month", re.compile(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?" + _MONTH_RE + r"\.?(?:,?\s+(20\d{2}))?\b")),
]
RELATIVE = [
    (re.compile(r"\b(\d+)\s+days?\s+ago\b"), None, 0),
    (re.compile(r"\blast\s+night\b"), -1, 0),
    (re.compile(r"\byesterday\b"), -1, 0),
    (re.compile(r"\b(tonight|this\s+(morning|afternoon|evening)|today|right\s+now|currently|now)\b"), 0, 0),
    (re.compile(r"\bthis\s+week(end)?\b"), 0, 3),
    (re.compile(r"\blast\s+week(end)?\b"), -7, 4),
    (re.compile(r"\bearlier\s+this\s+month\b"), -10, 10),
]


def _as_datetime(published):
    if isinstance(published, datetime):
        return published if published.tzinfo else published.replace(tzinfo=timezone.utc)
    if isinstance(published, date):
        return datetime(published.year, published.month, published.day, tzinfo=timezone.utc)
    s = str(published).strip().replace("Z", "+00:00")
    dt = datetime.fromisoformat(s)
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _month(token):
    return MONTHS.get(token[:3].lower())


def _year_for(month, day, ref):
    """Year for a month/day without a year: the most recent such date not after
    the post (people describe past or current events)."""
    for y in (ref.year, ref.year - 1):
        try:
            d = date(y, month, day)
        except ValueError:
            return None
        if d <= ref + timedelta(days=1):
            return y
    return ref.year - 1


def extract_event_date(text, published):
    """Return {event_date, expression, method, uncertainty_days, published_date}."""
    ref_dt = _as_datetime(published)
    ref = ref_dt.date()
    low = (text or "").lower()
    out = {"published_date": ref.isoformat()}
    for kind, rx in PATTERNS:
        m = rx.search(low)
        if not m:
            continue
        try:
            if kind == "iso":
                d = date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
            elif kind == "us_numeric":
                mo, dy, yr = int(m.group(1)), int(m.group(2)), m.group(3)
                if not (1 <= mo <= 12 and 1 <= dy <= 31):
                    continue
                y = (int(yr) + 2000 if len(yr) == 2 else int(yr)) if yr else _year_for(mo, dy, ref)
                d = date(y, mo, dy)
            elif kind == "month_day":
                mo, dy = _month(m.group(1)), int(m.group(2))
                d = date(int(m.group(3)) if m.group(3) else _year_for(mo, dy, ref), mo, dy)
            else:
                dy, mo = int(m.group(1)), _month(m.group(2))
                d = date(int(m.group(3)) if m.group(3) else _year_for(mo, dy, ref), mo, dy)
        except (TypeError, ValueError):
            continue
        return {**out, "event_date": d.isoformat(), "expression": m.group(0), "method": f"explicit_{kind}",
                "uncertainty_days": 0}
    for rx, offset, unc in RELATIVE:
        m = rx.search(low)
        if m:
            days = -int(m.group(1)) if offset is None else offset
            return {**out, "event_date": (ref + timedelta(days=days)).isoformat(), "expression": m.group(0),
                    "method": "relative", "uncertainty_days": unc}
    m = re.search(r"\b(last\s+|on\s+)?(" + "|".join(WEEKDAYS) + r")\b", low)
    if m:
        target = WEEKDAYS.index(m.group(2))
        back = (ref.weekday() - target) % 7 or (7 if m.group(1) and "last" in m.group(1) else 0)
        return {**out, "event_date": (ref - timedelta(days=back)).isoformat(), "expression": m.group(0),
                "method": "weekday", "uncertainty_days": 0}
    return {**out, "event_date": ref.isoformat(), "expression": None, "method": "publication_date",
            "uncertainty_days": 1}

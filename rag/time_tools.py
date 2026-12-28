"""Deterministic LangChain clock-arithmetic tools and offset-direction hints for temporal RAG."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from langchain_core.tools import BaseTool, tool

_CLOCK_RE = re.compile(
    r"^\s*(?P<hour>\d{1,2})\s*[:.]\s*(?P<minute>\d{2})\s*(?P<meridiem>[AaPp][Mm])?\s*$"
)

_UNITS_WORDS: dict[str, int] = {
    "zero": 0,
    "a": 1,
    "an": 1,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
}

_TENS_WORDS: dict[str, int] = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
}

_NUM_WORD_PATTERN = (
    r"(?:an?|zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|"
    r"(?:twenty|thirty|forty|fifty)(?:[-\s](?:one|two|three|four|five|six|seven|eight|nine))?|"
    r"\d+(?:\.\d+)?)"
)

_DURATION_PATTERN = (
    r"(?:"
    r"\d{1,2}:[0-5]\d"
    r"|(?:a\s+)?(?:half(?:\s+an?)?|three[-\s]quarters(?:\s+of\s+an?)?|quarter(?:\s+of\s+an?)?)\s+hour"
    rf"|{_NUM_WORD_PATTERN}\s+and\s+(?:a\s+half|a\s+quarter|three[-\s]quarters)\s+(?:hours?|hrs?)"
    rf"|{_NUM_WORD_PATTERN}\s+(?:hours?|hrs?|h)\s+and\s+(?:a\s+half|a\s+quarter|three[-\s]quarters)"
    rf"|{_NUM_WORD_PATTERN}\s+(?:hours?|hrs?|h)"
    rf"(?:(?:\s*,?\s*and\s+|\s+){_NUM_WORD_PATTERN}\s*(?:minutes?|mins?|m))?"
    rf"|{_NUM_WORD_PATTERN}\s+(?:minutes?|mins?|m)"
    r")"
)

_HHMM_DURATION_RE = re.compile(r"^(?P<h>\d{1,2}):(?P<m>[0-5]\d)$")
_STANDALONE_FRAC_HOUR_RE = re.compile(
    r"^(?:a\s+)?(?P<frac>half|three[-\s]quarters|quarter)(?:\s+(?:of\s+)?an?)?\s+hour$"
)
_NUM_AND_FRAC_HOUR_RE = re.compile(
    rf"^(?P<h>{_NUM_WORD_PATTERN})\s+and\s+(?:a\s+)?(?P<frac>half|quarter|three[-\s]quarters)\s+"
    r"(?:hours?|hrs?)$"
)
_HOUR_AND_FRAC_RE = re.compile(
    rf"^(?P<h>{_NUM_WORD_PATTERN})\s+(?:hours?|hrs?|h)\s+and\s+(?:a\s+)?"
    r"(?P<frac>half|quarter|three[-\s]quarters)$"
)
_HOURS_AND_MINS_RE = re.compile(
    rf"^(?P<h>{_NUM_WORD_PATTERN})(?:(?<=\d)\s*|\s+)(?:hours?|hrs?|h)"
    rf"(?:(?:\s*,?\s*and\s+|\s+)(?P<m>{_NUM_WORD_PATTERN})(?:(?<=\d)\s*|\s+)(?:minutes?|mins?|m))?$"
)
_MINS_ONLY_RE = re.compile(rf"^(?P<m>{_NUM_WORD_PATTERN})(?:(?<=\d)\s*|\s+)(?:minutes?|mins?|m)$")

_SENTENCE_SPLIT_RE = re.compile(
    r"(?<!\bMr)(?<!\bMrs)(?<!\bMs)(?<!\bDr)(?<!\bProf)(?<!\bSt)(?<!\bJr)(?<!\bSr)"
    r"(?<!\bp)(?<!\bpp)(?<!\be\.g)(?<!\bi\.e)[.!?](?!\d)(?=\s+|$)"
)
_XML_TAG_LINE_RE = re.compile(r"^\s*</?(?:untrusted_context|verified_calculations)\s*>\s*$")
_SOURCE_HEADER_LINE_RE = re.compile(r"^\s*\[\d+\]\s*\(Source:")

_DEVICE_NOUNS = r"(?:clock|watch|camera|server|logger|log|timer|meter|recorder|device|system)"
_DRIFT_VERB = (
    r"(?:is|was|ran|running|runs|had\s+been\s+running|has\s+been\s+running|keeps|kept|reads|read)"
)

_DRIFT_OFFSET_RE = re.compile(
    rf"\b(?P<device>{_DEVICE_NOUNS})\b"
    r"(?:(?!\b(?:local|and|but|while|whereas|because)\b)[^,;().!?]){0,60}?"
    rf"\b(?P<verb>{_DRIFT_VERB})\s+"
    r"(?:about\s+|roughly\s+|approximately\s+)?"
    rf"(?P<duration>{_DURATION_PATTERN})\s+"
    r"(?P<dir>fast|slow|ahead|behind)\b"
    r"(?!\s+of\s+schedule\b)",
    re.IGNORECASE,
)

_TZ_OFFSET_RE = re.compile(
    r"\b(?:left\s+(?:it\s+)?on|set\s+to|kept\s+on|recorded\s+in|uses?|used|on|in)\s+"
    r"(?P<tz>[A-Za-z][A-Za-z0-9_-]*(?:\s+[A-Za-z][A-Za-z0-9_-]*){0,2}(?:\s+time)?)"
    r"(?:\s*,\s*|\s*\(\s*)"
    r"(?:(?:which|that)\s+(?:is|was)\s+)?"
    rf"(?P<duration>{_DURATION_PATTERN})\s+"
    r"(?P<dir>ahead\s+of|behind)\b"
    r"(?!\s+schedule\b)",
    re.IGNORECASE,
)
_LOCAL_TZ_PREFIX_RE = re.compile(r"^(?:local|actual|true|real)\b", re.IGNORECASE)
_TZ_CODE_RE = re.compile(r"^[A-Z]{2,5}(?:[+-]\d{1,2})?$")

_FRACTION_MINUTES: dict[str, int] = {
    "half": 30,
    "quarter": 15,
    "three-quarters": 45,
    "three quarters": 45,
}


@dataclass(frozen=True)
class ClockOffsetHint:
    """Deterministic offset direction parsed from an unambiguous device-relative sentence."""

    source_sentence: str
    offset_minutes: int
    reads: Literal["ahead", "behind"]
    kind: Literal["drift", "timezone"] = "drift"

    @property
    def preferred_behavior(self) -> Literal["fast", "slow", "behind_local", "ahead_of_local"]:
        """Return the adjust_clock_reading behavior matching both sign and hint family."""
        if self.kind == "timezone":
            return "ahead_of_local" if self.reads == "ahead" else "behind_local"
        return "fast" if self.reads == "ahead" else "slow"


def _parse_number_token(raw: str) -> float | None:
    """Parse a non-negative numeric token or English number word (0-59) into a float."""
    cleaned = " ".join(raw.strip().lower().split())
    if not cleaned:
        return None
    try:
        val = float(cleaned)
        return val if val >= 0 else None
    except ValueError:
        pass
    if cleaned in _UNITS_WORDS:
        return float(_UNITS_WORDS[cleaned])
    if cleaned in _TENS_WORDS:
        return float(_TENS_WORDS[cleaned])
    parts = re.split(r"[-\s]+", cleaned)
    if len(parts) == 2 and parts[0] in _TENS_WORDS and parts[1] in _UNITS_WORDS:
        unit_val = _UNITS_WORDS[parts[1]]
        if 1 <= unit_val <= 9:
            return float(_TENS_WORDS[parts[0]] + unit_val)
    return None


def parse_duration_phrase(text: str) -> int | None:
    """Convert an English or numeric duration phrase into integer minutes, or None."""
    if not isinstance(text, str):
        return None
    cleaned = " ".join(text.strip().lower().split())
    if not cleaned:
        return None

    m = _HHMM_DURATION_RE.match(cleaned)
    if m is not None:
        return int(m.group("h")) * 60 + int(m.group("m"))

    m = _STANDALONE_FRAC_HOUR_RE.match(cleaned)
    if m is not None:
        return _FRACTION_MINUTES.get(m.group("frac"))

    m = _NUM_AND_FRAC_HOUR_RE.match(cleaned) or _HOUR_AND_FRAC_RE.match(cleaned)
    if m is not None:
        hours = _parse_number_token(m.group("h"))
        frac_mins = _FRACTION_MINUTES.get(m.group("frac"))
        if hours is not None and frac_mins is not None:
            return round(hours * 60) + frac_mins
        return None

    m = _HOURS_AND_MINS_RE.match(cleaned)
    if m is not None:
        hours = _parse_number_token(m.group("h"))
        if hours is None:
            return None
        total = round(hours * 60)
        raw_mins = m.group("m")
        if raw_mins is not None:
            mins = _parse_number_token(raw_mins)
            if mins is None:
                return None
            total += round(mins)
        return total

    m = _MINS_ONLY_RE.match(cleaned)
    if m is not None:
        mins = _parse_number_token(m.group("m"))
        return round(mins) if mins is not None else None

    return None


def _split_context_sentences(context: str) -> list[str]:
    """Split context into sentences while skipping XML wrappers, headers, and abbreviations."""
    sentences: list[str] = []
    for raw_line in context.splitlines():
        line = raw_line.strip()
        if not line or _XML_TAG_LINE_RE.match(line) or _SOURCE_HEADER_LINE_RE.match(line):
            continue
        for piece in _SENTENCE_SPLIT_RE.split(line):
            cleaned = " ".join(piece.split()).strip()
            if cleaned:
                sentences.append(cleaned)
    return sentences


def _is_valid_timezone_label(raw_tz: str) -> bool:
    """Accept '<Place> time' or uppercase timezone codes while rejecting local-reference labels."""
    tz = raw_tz.strip()
    if not tz or _LOCAL_TZ_PREFIX_RE.match(tz):
        return False
    if tz.lower().endswith(" time"):
        return True
    return bool(_TZ_CODE_RE.match(tz))


def extract_clock_offset_hints(context: str) -> list[ClockOffsetHint]:
    """Conservatively extract unambiguous device-relative clock/timezone offsets from Context."""
    if not context or not context.strip():
        return []

    hints: list[ClockOffsetHint] = []
    seen: set[tuple[int, Literal["ahead", "behind"]]] = set()

    for sentence in _split_context_sentences(context):
        for tz_match in _TZ_OFFSET_RE.finditer(sentence):
            tz_label = tz_match.group("tz")
            if not _is_valid_timezone_label(tz_label):
                continue
            mins = parse_duration_phrase(tz_match.group("duration"))
            if mins is None or mins <= 0:
                continue
            direction: Literal["ahead", "behind"] = (
                "ahead" if tz_match.group("dir").lower().startswith("ahead") else "behind"
            )
            key = (mins, direction)
            if key not in seen:
                seen.add(key)
                hints.append(
                    ClockOffsetHint(
                        source_sentence=sentence,
                        offset_minutes=mins,
                        reads=direction,
                        kind="timezone",
                    )
                )

        for drift_match in _DRIFT_OFFSET_RE.finditer(sentence):
            mins = parse_duration_phrase(drift_match.group("duration"))
            if mins is None or mins <= 0:
                continue
            raw_dir = drift_match.group("dir").lower()
            direction = "ahead" if raw_dir in {"fast", "ahead"} else "behind"
            key = (mins, direction)
            if key not in seen:
                seen.add(key)
                hints.append(
                    ClockOffsetHint(
                        source_sentence=sentence,
                        offset_minutes=mins,
                        reads=direction,
                        kind="drift",
                    )
                )

    return hints


def _parse_clock_hhmm(raw: str) -> tuple[int, int]:
    """Parse 24-hour 'HH:MM'/'H.MM' (or optional 12-hour AM/PM) into (hour, minute)."""
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"Invalid clock time {raw!r}: expected HH:MM (e.g. '16:44' or '9.40').")
    match = _CLOCK_RE.match(raw)
    if match is None:
        raise ValueError(f"Invalid clock time {raw!r}: expected HH:MM (e.g. '16:44' or '9.40').")

    hour = int(match.group("hour"))
    minute = int(match.group("minute"))
    meridiem = match.group("meridiem")

    if not (0 <= minute <= 59):
        raise ValueError(f"Invalid minute {minute} in clock time {raw!r}: must be 00-59.")

    if meridiem is not None:
        if not (1 <= hour <= 12):
            raise ValueError(f"Invalid 12-hour clock time {raw!r}: hour must be 1-12 with AM/PM.")
        hour = (hour % 12) + (12 if meridiem.upper() == "PM" else 0)
    elif not (0 <= hour <= 23):
        raise ValueError(f"Invalid 24-hour clock time {raw!r}: hour must be 0-23.")

    return hour, minute


@tool
def shift_clock_time(time_hhmm: str, minutes: int) -> str:
    """Shift a clock time (HH:MM or H.MM, 24h or AM/PM) by an integer minute offset.

    Use positive minutes when converting a slow clock or behind timezone to actual/local time,
    and negative minutes when converting a fast clock to actual time.
    """
    hour, minute = _parse_clock_hhmm(time_hhmm)
    total_minutes = hour * 60 + minute + int(minutes)
    day_delta, rem_minutes = divmod(total_minutes, 1440)
    new_hour, new_minute = divmod(rem_minutes, 60)
    formatted = f"{new_hour:02d}:{new_minute:02d}"
    if day_delta == 0:
        return formatted
    unit = "day" if abs(day_delta) == 1 else "days"
    return f"{formatted} ({day_delta:+d} {unit})"


@tool
def compare_clock_times(first_hhmm: str, second_hhmm: str) -> str:
    """Compare two same-day clock times and state how many minutes BEFORE or AFTER the first is."""
    h1, m1 = _parse_clock_hhmm(first_hhmm)
    h2, m2 = _parse_clock_hhmm(second_hhmm)
    t1 = f"{h1:02d}:{m1:02d}"
    t2 = f"{h2:02d}:{m2:02d}"
    diff = (h1 * 60 + m1) - (h2 * 60 + m2)
    if diff == 0:
        return f"{t1} is equal to {t2}"
    if diff < 0:
        return f"{t1} is {abs(diff)} minutes BEFORE {t2}"
    return f"{t1} is {diff} minutes AFTER {t2}"


@tool
def adjust_clock_reading(
    recorded_hhmm: str,
    offset_minutes: int,
    clock_behavior: Literal["fast", "slow", "behind_local", "ahead_of_local"],
) -> str:
    """Convert a faulty or non-local clock reading to actual local time without sign mistakes.

    Pass a positive ``offset_minutes`` magnitude and specify ``clock_behavior`` directly from
    the source text:
    - ``fast``: clock reads ahead of actual time (subtracts offset_minutes).
    - ``slow``: clock reads behind actual time (adds offset_minutes).
    - ``behind_local``: clock timezone is behind local time, e.g. local is ahead (adds offset).
    - ``ahead_of_local``: clock timezone is ahead of local time (subtracts offset).
    """
    if offset_minutes < 0:
        raise ValueError(
            f"offset_minutes must be non-negative (got {offset_minutes}); "
            "encode direction via clock_behavior."
        )
    signed = offset_minutes if clock_behavior in {"slow", "behind_local"} else -offset_minutes
    actual = shift_clock_time.invoke({"time_hhmm": recorded_hhmm, "minutes": signed})
    return (
        f"actual local time {actual} (from {recorded_hhmm}, {clock_behavior} by {offset_minutes}m)"
    )


CLOCK_TOOLS: list[BaseTool] = [adjust_clock_reading, shift_clock_time, compare_clock_times]
CLOCK_TOOLS_BY_NAME: dict[str, BaseTool] = {t.name: t for t in CLOCK_TOOLS}

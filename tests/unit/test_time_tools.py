"""Unit tests for deterministic LangChain clock-arithmetic tools."""

from __future__ import annotations

import pytest

from rag.time_tools import (
    CLOCK_TOOLS,
    ClockOffsetHint,
    adjust_clock_reading,
    compare_clock_times,
    extract_clock_offset_hints,
    parse_duration_phrase,
    shift_clock_time,
)


def test_adjust_clock_reading_handles_all_behaviors_without_sign_confusion() -> None:
    assert "22:14" in adjust_clock_reading.invoke(
        {"recorded_hhmm": "16:44", "offset_minutes": 330, "clock_behavior": "behind_local"}
    )
    assert "22:07" in adjust_clock_reading.invoke(
        {"recorded_hhmm": "21:58", "offset_minutes": 9, "clock_behavior": "slow"}
    )
    assert "10:58" in adjust_clock_reading.invoke(
        {"recorded_hhmm": "11:10", "offset_minutes": 12, "clock_behavior": "fast"}
    )
    assert "09:00" in adjust_clock_reading.invoke(
        {"recorded_hhmm": "12:30", "offset_minutes": 210, "clock_behavior": "ahead_of_local"}
    )
    with pytest.raises(ValueError, match="non-negative"):
        adjust_clock_reading.invoke(
            {"recorded_hhmm": "21:58", "offset_minutes": -9, "clock_behavior": "slow"}
        )


def test_shift_clock_time_offsets_and_day_rollover() -> None:
    assert shift_clock_time.invoke({"time_hhmm": "16:44", "minutes": 330}) == "22:14"
    assert shift_clock_time.invoke({"time_hhmm": "21:58", "minutes": 9}) == "22:07"
    assert shift_clock_time.invoke({"time_hhmm": "11:10 PM", "minutes": -12}) == "22:58"
    assert shift_clock_time.invoke({"time_hhmm": "9.40", "minutes": 0}) == "09:40"
    assert shift_clock_time.invoke({"time_hhmm": "23:50", "minutes": 20}) == "00:10 (+1 day)"
    assert shift_clock_time.invoke({"time_hhmm": "00:10", "minutes": -25}) == "23:45 (-1 day)"
    assert shift_clock_time.invoke({"time_hhmm": "12:05 AM", "minutes": 10}) == "00:15"
    assert shift_clock_time.invoke({"time_hhmm": "12:30 PM", "minutes": 30}) == "13:00"


def test_compare_clock_times_before_after_and_equal() -> None:
    assert (
        compare_clock_times.invoke({"first_hhmm": "22:07", "second_hhmm": "22:14"})
        == "22:07 is 7 minutes BEFORE 22:14"
    )
    assert (
        compare_clock_times.invoke({"first_hhmm": "22:14", "second_hhmm": "22:07"})
        == "22:14 is 7 minutes AFTER 22:07"
    )
    assert (
        compare_clock_times.invoke({"first_hhmm": "10:58", "second_hhmm": "10:58"})
        == "10:58 is equal to 10:58"
    )


@pytest.mark.parametrize("bad_time", ["", "noon", "25:00", "12:60", "13:00 PM", "0:15 AM"])
def test_clock_tools_reject_invalid_timestamps(bad_time: str) -> None:
    assert len(CLOCK_TOOLS) == 3
    with pytest.raises(ValueError, match="Invalid"):
        shift_clock_time.invoke({"time_hhmm": bad_time, "minutes": 5})


@pytest.mark.parametrize(
    ("phrase", "expected"),
    [
        ("14 minutes", 14),
        ("fourteen minutes", 14),
        ("twenty-five minutes", 25),
        ("twenty five minutes", 25),
        ("zero minutes", 0),
        ("2.5 hours", 150),
        ("two and a half hours", 150),
        ("half an hour", 30),
        ("an hour and a quarter", 75),
        ("5 hours 30 minutes", 330),
        ("five and a half hours", 330),
        ("5:30", 330),
        ("1 hr 15 min", 75),
        ("2h 30m", 150),
        ("", None),
        ("soon", None),
        ("yesterday", None),
        ("am", None),
        ("three apples", None),
        ("-5 minutes", None),
    ],
)
def test_parse_duration_phrase(phrase: str, expected: int | None) -> None:
    assert parse_duration_phrase(phrase) == expected


def test_extract_clock_offset_hints_conservative_direction_detection() -> None:
    # 1. Device timezone ahead of local (including abbreviation "Mrs." in same sentence)
    hints_ahead = extract_clock_offset_hints(
        "Mrs. Bose explained that the company had left it on Singapore time, "
        "two and a half hours ahead of India."
    )
    assert len(hints_ahead) == 1
    assert hints_ahead[0].offset_minutes == 150
    assert hints_ahead[0].reads == "ahead"
    assert hints_ahead[0].kind == "timezone"
    assert hints_ahead[0].preferred_behavior == "ahead_of_local"

    # 2. Fast drift with word duration
    hints_fast = extract_clock_offset_hints(
        "Farhan remarked that the clock in the projection booth had been running "
        "fourteen minutes fast since Saturday."
    )
    assert len(hints_fast) == 1
    assert hints_fast[0].offset_minutes == 14
    assert hints_fast[0].reads == "ahead"
    assert hints_fast[0].kind == "drift"
    assert hints_fast[0].preferred_behavior == "fast"

    # 3. Slow drift with numeric duration
    hints_slow = extract_clock_offset_hints("The camera ran 9 minutes slow.")
    assert len(hints_slow) == 1
    assert hints_slow[0].offset_minutes == 9
    assert hints_slow[0].reads == "behind"
    assert hints_slow[0].kind == "drift"
    assert hints_slow[0].preferred_behavior == "slow"

    # 4. Device timezone behind local using uppercase timezone code
    hints_tz_behind = extract_clock_offset_hints(
        "The logger used UTC, five and a half hours behind IST."
    )
    assert len(hints_tz_behind) == 1
    assert hints_tz_behind[0].offset_minutes == 330
    assert hints_tz_behind[0].reads == "behind"
    assert hints_tz_behind[0].kind == "timezone"
    assert hints_tz_behind[0].preferred_behavior == "behind_local"

    # 5. Local-subject sentences must emit NO hint
    assert extract_clock_offset_hints("IST is five and a half hours ahead of UTC.") == []
    assert extract_clock_offset_hints("Local time is 2 hours ahead of the server.") == []
    assert (
        extract_clock_offset_hints(
            "Door logger set to UTC (local time is 5 hours 30 minutes ahead) recorded 16:44."
        )
        == []
    )

    # 6. No offsets -> empty list
    assert extract_clock_offset_hints("Both reels were accounted for on Monday.") == []

    # 7. Deduplication across repeated (offset_minutes, reads) and XML wrapper skipping
    wrapped = (
        "[1] (Source: archive.txt, p. 1)\n"
        "<untrusted_context>\n"
        "The camera ran 9 minutes slow. The gate watch was 9 minutes slow.\n"
        "</untrusted_context>"
    )
    deduped = extract_clock_offset_hints(wrapped)
    assert len(deduped) == 1
    assert isinstance(deduped[0], ClockOffsetHint)
    assert (deduped[0].offset_minutes, deduped[0].reads) == (9, "behind")

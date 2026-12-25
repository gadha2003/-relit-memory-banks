"""Unit tests for filename parsing in the manifest."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.manifest import parse_filename  # noqa: E402


@pytest.mark.parametrize("name,expected", [
    ("000_regular.png", (0, "regular")),
    ("012_shift_2.png", (12, "shift_2")),
    ("105_underexposed.png", (105, "underexposed")),
    ("003_mixed.png", (3, "mixed")),
])
def test_parse_ok(name, expected):
    assert parse_filename(name) == expected


@pytest.mark.parametrize("name", ["000_regular_mask.png", "abc_regular.png", "000_daylight.png", "000_regular.jpg"])
def test_parse_rejects(name):
    with pytest.raises(ValueError):
        parse_filename(name)

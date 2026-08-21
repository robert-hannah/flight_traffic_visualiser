from __future__ import annotations

import re
from pathlib import Path

import pytest

from globe_vis.ui import theme

UI_DIRECTORY = Path(theme.__file__).parent
THEME_FILE = Path(theme.__file__).name

# Hex colours, rgb()/rgba() calls, and the font stacks. Anything matching this
# outside the theme is a widget that has quietly opted out of it.
COLOUR_PATTERN = re.compile(r"#[0-9a-fA-F]{3,8}\b|rgba?\s*\(|font-family\s*:")


def ui_modules() -> list[Path]:
    """Every UI module except the theme itself."""
    return sorted(
        path for path in UI_DIRECTORY.rglob("*.py")
        if path.name != THEME_FILE and path.stat().st_size > 0
    )


def test_there_are_ui_modules_to_check():
    """Guards the guard: a bad glob would make every check below vacuous."""
    assert len(ui_modules()) >= 6


@pytest.mark.parametrize("module", ui_modules(), ids=lambda path: path.name)
def test_no_widget_hardcodes_a_colour(module: Path):
    """The whole point of one palette: changing the accent is one edit.

    A widget that writes its own colour still looks right the day it is written
    and is invisible the day the theme changes, so this fails instead.
    """
    offenders = [
        f"line {number}: {line.strip()}"
        for number, line in enumerate(module.read_text().splitlines(), start=1)
        if COLOUR_PATTERN.search(line)
    ]
    assert not offenders, f"{module.name} styles itself instead of using the theme:\n" + "\n".join(
        offenders
    )


@pytest.mark.parametrize("module", ui_modules(), ids=lambda path: path.name)
def test_no_widget_sets_its_own_stylesheet(module: Path):
    """One application stylesheet, so the cascade stays predictable."""
    assert "setStyleSheet" not in module.read_text()


def test_every_token_is_a_colour_the_stylesheet_can_use():
    """A malformed token fails silently in Qt - the rule is simply ignored."""
    tokens = (
        theme.BACKGROUND, theme.SURFACE, theme.SURFACE_RAISED, theme.BORDER,
        theme.TEXT, theme.TEXT_DIM, theme.DISABLED, theme.ACCENT, theme.ACCENT_FILL,
    )
    for token in tokens:
        assert re.fullmatch(r"#[0-9a-fA-F]{6}", token), token


def test_the_accent_matches_the_traffic_symbols():
    """One accent, meaning one thing: this is the live thing you are looking at.
    A panel accent that drifted from the map's would break that."""
    from globe_vis.scene.traffic import TRAFFIC_COLOUR

    expected = "#{:02x}{:02x}{:02x}".format(*TRAFFIC_COLOUR)
    assert theme.ACCENT.lower() == expected


def test_the_stylesheet_is_built_from_the_tokens():
    stylesheet = theme._stylesheet()
    assert theme.ACCENT in stylesheet
    assert theme.BACKGROUND in stylesheet
    assert theme.MONO_FAMILY in stylesheet

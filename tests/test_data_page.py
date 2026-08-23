from __future__ import annotations

from globe_vis.ui.pages.data_page import CAPTION_TEMPLATE, PANELS, ROW_STRETCH

# The grid the specs are laid out on.
COLUMN_COUNT = 4


def occupied_cells() -> list[tuple[int, int]]:
    """Every grid cell each spec claims, with duplicates kept so overlaps show."""
    return [
        (spec.row + row_offset, spec.column + column_offset)
        for spec in PANELS
        for row_offset in range(spec.row_span)
        for column_offset in range(spec.column_span)
    ]


def test_no_two_panels_claim_the_same_cell():
    """QGridLayout stacks overlapping widgets silently rather than complaining,
    so a typo in a span shows up as one panel mysteriously behind another."""
    cells = occupied_cells()
    assert len(cells) == len(set(cells))


def test_the_grid_has_no_holes():
    """A gap reads as a rendering fault rather than as deliberate space."""
    rows = max(spec.row + spec.row_span for spec in PANELS)
    expected = {(row, column) for row in range(rows) for column in range(COLUMN_COUNT)}
    assert set(occupied_cells()) == expected


def test_every_row_has_a_stretch():
    """A row missing from ROW_STRETCH silently defaults to zero and collapses."""
    rows = max(spec.row + spec.row_span for spec in PANELS)
    assert len(ROW_STRETCH) == rows


def test_the_page_offers_both_wide_and_tall_regions():
    """The point of the layout: uniform boxes would need no spec at all."""
    assert any(spec.column_span > spec.row_span for spec in PANELS)
    assert any(spec.row_span > spec.column_span for spec in PANELS)


def test_panels_are_named_down_the_phonetic_alphabet():
    """Placeholders, so the names carry no meaning and must not start to look
    like they do - the order is the only thing distinguishing them."""
    assert [spec.name for spec in PANELS] == [
        "ALPHA", "BRAVO", "CHARLIE", "DELTA", "ECHO", "FOXTROT", "GOLF",
    ]
    assert CAPTION_TEMPLATE.format(name="ALPHA") == "BLANK WIDGET ALPHA"

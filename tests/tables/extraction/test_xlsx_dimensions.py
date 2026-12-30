from io import BytesIO
from unittest.mock import patch

import pytest
from openpyxl import load_workbook

from img2table._validation import ValidationError
from img2table.document import PDF
from img2table.tables.types import Cell, Row, Table


def test_preserve_cell_dimensions() -> None:
    heading = Cell(10, 10, 220, 50, "Heading")
    label = Cell(10, 50, 80, 170, "A")
    rows = [
        Row([heading, heading]),
        Row([label, Cell(80, 50, 220, 90, "B")]),
        Row([label, Cell(80, 90, 220, 170, "C")]),
    ]
    table = Table(rows).extracted_table(image_width=300, image_height=200)
    pdf = PDF(src=b"")
    with patch.object(pdf, "extract_tables", return_value={0: [table]}):
        result = pdf.to_xlsx(BytesIO(), preserve_cell_dimensions=True)
        default = pdf.to_xlsx(BytesIO())

    sheet = load_workbook(result)["Page 1 - Table 1"]
    assert {str(r) for r in sheet.merged_cells.ranges} == {"A1:B1", "A2:A3"}
    assert sheet["B3"].value == "C"
    # Excel stores column widths in character units and row heights in points.
    assert sheet.column_dimensions["A"].width == pytest.approx(10)
    assert sheet.column_dimensions["B"].width == pytest.approx(20)
    assert [sheet.row_dimensions[r].height for r in (1, 2, 3)] == [30, 30, 60]

    default_sheet = load_workbook(default)["Page 1 - Table 1"]
    assert default_sheet.row_dimensions[1].height is None
    assert default_sheet.column_dimensions["A"].width != sheet.column_dimensions["A"].width


def test_merged_grid_scales_both_axes() -> None:
    # No interior column boundary is visible. Split the span evenly and scale
    # the entire grid by half to fit the tall row within Excel's height limit.
    top = Cell(0, 0, 560, 1090, "A")
    bottom = Cell(0, 1090, 560, 1170, "B")
    table = Table([Row([top, top]), Row([bottom, bottom])]).extracted_table(
        image_width=560, image_height=1170
    )
    pdf = PDF(src=b"")
    with patch.object(pdf, "extract_tables", return_value={1: [table]}):
        result = pdf.to_xlsx(BytesIO(), preserve_cell_dimensions=True)

    sheet = load_workbook(result)["Page 2 - Table 1"]
    assert sheet.column_dimensions["A"].width == pytest.approx(20)
    assert [sheet.row_dimensions[r].height for r in (1, 2)] == [408.75, 30]


@pytest.mark.parametrize("preserve", [False, True])
def test_irregular_merge_keeps_single_cell_remainder(preserve: bool) -> None:
    shared = Cell(0, 0, 210, 120, "Area")
    rows = [Row([shared, shared]), Row([shared, Cell(70, 40, 210, 120, "B")])]
    table = Table(rows).extracted_table(image_width=210, image_height=120)
    pdf = PDF(src=b"")
    with patch.object(pdf, "extract_tables", return_value={0: [table]}):
        result = pdf.to_xlsx(BytesIO(), preserve_cell_dimensions=preserve)

    sheet = load_workbook(result)["Page 1 - Table 1"]
    assert {str(r) for r in sheet.merged_cells.ranges} == {"A1:B1"}
    assert list(sheet.values) == [("Area", None), ("Area", "B")]
    if preserve:
        assert sheet.column_dimensions["A"].width == pytest.approx(10)
        assert [sheet.row_dimensions[r].height for r in (1, 2)] == [30, 60]


def test_validate_preserve_cell_dimensions() -> None:
    with pytest.raises(ValidationError, match="preserve_cell_dimensions"):
        PDF(src=b"").to_xlsx(BytesIO(), preserve_cell_dimensions=1)  # ty:ignore[no-matching-overload]

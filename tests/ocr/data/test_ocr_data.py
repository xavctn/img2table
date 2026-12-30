import json
from pathlib import Path

import pytest

from img2table._validation import ValidationError
from img2table.ocr._types import OCRData
from img2table.tables.types import Cell, Row, Table
from tests.ocr_data_utils import read_ocr_data


def test_validators() -> None:
    with pytest.raises(ValidationError):
        OCRData(records={})


def test_get_text_cell() -> None:
    ocr_data = read_ocr_data("test_data/ocr.csv")
    cell = Cell(x1=200, x2=800, y1=700, y2=850)

    result = ocr_data.get_text_cell(cell=cell, min_confidence=50)

    assert result == "Use these data to create\nChecklist for a Data Table."


@pytest.mark.parametrize("middle_left", [73, 62])
def test_cell_line_fragments(middle_left: int) -> None:
    def word(text: str, left: int, top: int, right: int, parent: str) -> dict:
        return {
            "id": text,
            "parent": parent,
            "value": text,
            "confidence": 99,
            "x1": left,
            "y1": top,
            "x2": right,
            "y2": top + 20,
        }

    # Independently positioned PDF text runs can have slightly different baselines.
    words = [
        word("years", 134, 11, 180, "right"),
        word("26", 100, 11, 130, "right"),
        word("From", 5, 15, 40, "left"),
        word("18", 45, 15, 65, "left"),
        # In the second case the glyph bounds of "18" and "to" overlap by 3 pixels.
        word("to", middle_left, 9, 91, "middle"),
        word("Next", 5, 34, 43, "below"),
        word("stacked", 5, 42, 43, "stacked"),
        word("column", 205, 10, 260, "right"),
    ]
    table = Table([Row([Cell(0, 0, 200, 60), Cell(200, 0, 300, 60)])])
    result = OCRData(records={0: words}).get_text_table(table)
    assert result.rows[0].cells[0].content == "From 18 to 26 years\nNext\nstacked"
    assert result.rows[0].cells[1].content == "column"


def test_get_text_table() -> None:
    ocr_data = read_ocr_data("test_data/ocr.csv")

    with Path("test_data/table.json").open() as f:
        table = Table(rows=[Row(cells=[Cell(**el) for el in row]) for row in json.load(f)])

    result = ocr_data.get_text_table(table=table, min_confidence=50)

    with Path("test_data/expected_table.json").open() as f:
        expected = Table(rows=[Row(cells=[Cell(**el) for el in row]) for row in json.load(f)])

    assert result == expected

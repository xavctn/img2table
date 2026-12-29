from unittest.mock import Mock

import pytest

from img2table._validation import ValidationError
from img2table.document import PDF
from img2table.ocr._types import OCRInstance
from img2table.ocr.pdf import PdfOCR


@pytest.mark.parametrize("workers", [1, 2])
def test_non_table_text(workers: int) -> None:
    pdf = PDF(src="test_data/test.pdf", include_non_table_text=True)
    tables = pdf.extract_tables(max_workers=workers)

    for page, (first, second) in tables.items():
        text = first.non_table_text
        assert text is not None
        assert text == second.non_table_text
        assert f"Example of Data Table {page * 2 + 1}" in text
        assert f"Example of Data Table {page * 2 + 2}" in text
        assert f"Graph {page + 1}" in text
        assert "sample" not in text.lower()
        assert "LED" not in text


def test_non_table_text_reuses_ocr() -> None:
    source = PDF(src="test_data/test.pdf", pages=[1])
    ocr = Mock(spec=OCRInstance)
    ocr.of.return_value = PdfOCR().of(document=source)
    pdf = PDF(
        src=source.src,
        pages=[1],
        pdf_text_extraction=False,
        include_non_table_text=True,
    )
    tables = pdf.extract_tables(ocr=ocr)

    ocr.of.assert_called_once()
    assert "Graph 2" in (tables[1][0].non_table_text or "")
    assert pdf.ocr_data is None


def test_non_table_text_opt_in() -> None:
    tables = PDF(src="test_data/test.pdf", pages=[0]).extract_tables()
    assert tables[0][0].non_table_text is None

    with pytest.raises(ValidationError, match="include_non_table_text"):
        PDF(src=b"", include_non_table_text=1)  # ty:ignore[invalid-argument-type]

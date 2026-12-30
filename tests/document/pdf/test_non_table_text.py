from unittest.mock import Mock, patch

import pytest

from img2table._validation import ValidationError
from img2table.document import PDF
from img2table.ocr import DocTR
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


def test_non_table_text_keeps_separate_doctr_blocks() -> None:
    def block(value: str, x: float, y: float) -> Mock:
        word = Mock(value=value, confidence=0.95, geometry=((x, y), (x + 0.2, y + 0.1)))
        return Mock(lines=[Mock(words=[word])])

    # Both blocks start with line zero. The footer is further left than the header.
    blocks = [block("Invoice", 0.6, 0.1), block("Footer", 0.1, 0.8)]
    models = Mock()
    page = Mock(dimensions=(100, 100), blocks=blocks)
    models.ocr_predictor.return_value.return_value.pages = [page]
    with patch.dict("sys.modules", {"doctr.models": models}):
        data = DocTR().of(document=Mock(spec=PDF, images=[Mock()]))

    assert data is not None
    text = data.get_text_outside_tables(tables=[], page_number=0, min_confidence=50)
    assert text == "Invoice\nFooter"


def test_non_table_text_opt_in() -> None:
    tables = PDF(src="test_data/test.pdf", pages=[0]).extract_tables()
    assert tables[0][0].non_table_text is None

    with pytest.raises(ValidationError, match="include_non_table_text"):
        PDF(src=b"", include_non_table_text=1)  # ty:ignore[invalid-argument-type]

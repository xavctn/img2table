from unittest.mock import Mock, patch

import pytest

from img2table.document.image import Image
from img2table.ocr import DocTR
from tests.ocr_data_utils import drop_record_fields, read_ocr_data


def test_doctr_default_device() -> None:
    models = Mock()
    with patch.dict("sys.modules", {"doctr.models": models}):
        instance = DocTR(True, {"pretrained": False})

    models.ocr_predictor.assert_called_once_with(detect_language=True, pretrained=False)
    models.ocr_predictor.return_value.to.assert_not_called()
    assert instance.model is models.ocr_predictor.return_value


@pytest.mark.parametrize("device", ["cpu", "cuda:1"])
def test_doctr_explicit_device(device: str) -> None:
    models = Mock()
    with patch.dict("sys.modules", {"doctr.models": models}):
        instance = DocTR(kw={"det_arch": "db_resnet50"}, device=device)

    models.ocr_predictor.assert_called_once_with(
        det_arch="db_resnet50", detect_language=False, pretrained=True
    )
    model = models.ocr_predictor.return_value
    model.to.assert_called_once_with(device)
    assert instance.model is model.to.return_value


def test_doctr_document() -> None:
    instance = DocTR()
    doc = Image(src="test_data/test.png")

    result = instance.of(document=doc)

    expected = read_ocr_data("test_data/ocr.csv")

    assert result is not None
    assert drop_record_fields(result.records, {"confidence"}) == drop_record_fields(
        expected.records, {"confidence"}
    )

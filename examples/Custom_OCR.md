# Writing an OCR adapter

If you use [Surya](../README.md#surya) or [RapidOCR](../README.md#rapidocr), try the built-in adapter first.
For example, after installing the Surya extra, use `image.extract_tables(ocr=SuryaOCR())` with
`SuryaOCR` imported from `img2table.ocr`.

## Count the images before calling a service

During extraction, img2table detects tables first. It sends the OCR adapter one full image
for each page with at least one candidate table. Three tables on one page share the same
image. Pages without candidates are skipped. Native PDF text can also bypass the adapter
for the whole batch.

Run this local check with the same document and extraction options you intend to use.
It discards the extraction result because the counter supplies no text.

```python
from img2table.document import PDF
from img2table.ocr import OCRInstance


class ImageCounter(OCRInstance):
    def __init__(self):
        self.count = 0

    def of(self, document):
        self.count += len(document.images)
        return None


counter = ImageCounter()
pdf = PDF(src="report.pdf")
pdf.extract_tables(ocr=counter)
print(counter.count)
```

This counts input images. The service adapter may batch images or poll for results,
so the number of HTTP calls and the provider's billing units can differ.

## Supply recognized text

The adapter below expects a function `read_lines(image)` that returns an iterable of
`(polygon, text, score)` triples. Each polygon contains pixel coordinates
`[(x, y), ...]` in the supplied image. Each score is between 0 and 1.
If the model resizes the image, map the coordinates back before returning them.

```python
from img2table.ocr import OCRData, OCRInstance


class LineOCR(OCRInstance):
    def __init__(self, read_lines):
        self.read_lines = read_lines

    def of(self, document):
        records = {}
        for page, image in enumerate(document.images):
            for index, (polygon, text, score) in enumerate(self.read_lines(image)):
                if not text:
                    continue
                xs, ys = zip(*polygon)
                line_id = f"line_{page}_{index}"
                records.setdefault(page, []).append({
                    "id": line_id,
                    "parent": line_id,
                    "value": text,
                    "confidence": round(100 * score),
                    "x1": round(min(xs)),
                    "y1": round(min(ys)),
                    "x2": round(max(xs)),
                    "y2": round(max(ys)),
                })
        return OCRData(records=records) if records else None
```

Pass your function to `LineOCR` and use the resulting adapter with an image or a PDF.

```python
from img2table.document import Image

image = Image(src="table.png")
tables = image.extract_tables(ocr=LineOCR(read_lines), min_confidence=50)
```

- Use the zero-based index within `document.images` for the record key, even when the
  original PDF page numbers are different. Keep the index of an empty page reserved.
- The default confidence threshold is 50. A raw score of 0.96 would be filtered out.
  This example converts it to 96. Skip the multiplication for an engine that already
  returns percentages.
- The adapter assigns a separate parent to each line. For word-level results, give
  words on the same line a shared `parent` and each word its own `id`.
- If a table disappears after OCR, try `image.extract_tables()` first to check its
  geometry. Rows and columns with no accepted text can be removed during extraction.

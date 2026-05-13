"""PDF loader: prefer digital text layer; OCR fallback for scans."""
from __future__ import annotations

import logging
from io import BytesIO
from pathlib import Path

from src.config import settings
from src.ingestion.ocr import ocr_image
from src.processing.schema import PageBlock, SourceType

logger = logging.getLogger(__name__)

try:
    import pdfplumber  # type: ignore
except ImportError:  # pragma: no cover
    pdfplumber = None

try:
    from pdf2image import convert_from_path, convert_from_bytes  # type: ignore
except ImportError:  # pragma: no cover
    convert_from_path = None
    convert_from_bytes = None

try:
    from PIL import Image  # type: ignore
except ImportError:  # pragma: no cover
    Image = None


_MIN_DIGITAL_CHARS_PER_PAGE = 40
_HANDWRITING_CONF_THRESHOLD = 0.55


def _classify(text_len: int, ocr_conf: float | None) -> SourceType:
    if ocr_conf is None:
        return SourceType.digital
    if ocr_conf < _HANDWRITING_CONF_THRESHOLD:
        return SourceType.handwriting
    return SourceType.ocr


def _ocr_page_image(img) -> tuple[str, float]:
    res = ocr_image(img)
    return res.text, res.mean_confidence


def load_pdf(path: str | Path) -> list[PageBlock]:
    """Return ordered list of PageBlock for a PDF.

    Strategy: try digital text first. If a page has too little text we
    rasterize that page and run OCR. Confidence guides source_type.
    """
    p = Path(path)
    blocks: list[PageBlock] = []

    digital_text: dict[int, str] = {}
    page_count = 0
    if pdfplumber is not None:
        try:
            with pdfplumber.open(p) as pdf:
                page_count = len(pdf.pages)
                for i, page in enumerate(pdf.pages, start=1):
                    txt = page.extract_text() or ""
                    digital_text[i] = txt
        except Exception as e:
            logger.warning("pdfplumber failed on %s: %s", p, e)

    if page_count == 0 and convert_from_path is not None:
        try:
            kwargs = {}
            if settings.poppler_path:
                kwargs["poppler_path"] = settings.poppler_path
            images = convert_from_path(str(p), dpi=300, **kwargs)
            page_count = len(images)
            for i, img in enumerate(images, start=1):
                text, conf = _ocr_page_image(img)
                blocks.append(PageBlock(
                    page=i, text=text,
                    source_type=_classify(len(text), conf),
                    ocr_confidence=conf,
                ))
            return blocks
        except Exception as e:
            logger.error("OCR-only path failed: %s", e)
            return blocks

    needs_ocr_pages: list[int] = [
        i for i, t in digital_text.items()
        if len(t.strip()) < _MIN_DIGITAL_CHARS_PER_PAGE
    ]

    page_images: dict[int, "Image.Image"] = {}
    if needs_ocr_pages and convert_from_path is not None:
        try:
            kwargs = {}
            if settings.poppler_path:
                kwargs["poppler_path"] = settings.poppler_path
            for pg in needs_ocr_pages:
                imgs = convert_from_path(
                    str(p), dpi=300, first_page=pg, last_page=pg, **kwargs,
                )
                if imgs:
                    page_images[pg] = imgs[0]
        except Exception as e:
            logger.warning("OCR rasterization failed: %s", e)

    for i in range(1, page_count + 1):
        digital = digital_text.get(i, "")
        if i in page_images:
            text, conf = _ocr_page_image(page_images[i])
            stype = _classify(len(text), conf)
            blocks.append(PageBlock(page=i, text=text, source_type=stype,
                                    ocr_confidence=conf))
        else:
            blocks.append(PageBlock(page=i, text=digital,
                                    source_type=SourceType.digital))
    return blocks


def load_image(path: str | Path) -> list[PageBlock]:
    """Single-image scan or handwritten note → one OCR page."""
    if Image is None:
        return []
    img = Image.open(path)
    text, conf = _ocr_page_image(img)
    return [PageBlock(
        page=1, text=text,
        source_type=_classify(len(text), conf),
        ocr_confidence=conf,
    )]


def load_text(path: str | Path) -> list[PageBlock]:
    p = Path(path)
    raw = p.read_text(encoding="utf-8", errors="replace")
    return [PageBlock(page=1, text=raw, source_type=SourceType.digital)]


def load_any(path: str | Path) -> list[PageBlock]:
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix == ".pdf":
        return load_pdf(p)
    if suffix in {".png", ".jpg", ".jpeg", ".tiff", ".bmp"}:
        return load_image(p)
    if suffix in {".txt", ".md"}:
        return load_text(p)
    raise ValueError(f"Unsupported file type: {suffix}")

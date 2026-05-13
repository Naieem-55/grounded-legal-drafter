"""OCR with confidence tracking. Tesseract via pytesseract."""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

logger = logging.getLogger(__name__)

try:
    import cv2  # type: ignore
except ImportError:  # pragma: no cover
    cv2 = None

try:
    import pytesseract  # type: ignore
    from PIL import Image
except ImportError:  # pragma: no cover
    pytesseract = None
    Image = None


@dataclass
class OcrResult:
    text: str
    mean_confidence: float
    word_confidences: list[float]
    low_conf_ratio: float


def _preprocess(img: "Image.Image") -> "Image.Image":
    """Deskew, denoise, threshold. Skip on failure rather than crash."""
    if cv2 is None or Image is None:
        return img
    try:
        arr = np.array(img.convert("L"))
        arr = cv2.fastNlMeansDenoising(arr, h=10)
        _, arr = cv2.threshold(arr, 0, 255,
                                cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        coords = np.column_stack(np.where(arr < 128))
        if coords.size > 50:
            rect = cv2.minAreaRect(coords)
            angle = rect[-1]
            if angle < -45:
                angle = -(90 + angle)
            else:
                angle = -angle
            if abs(angle) > 0.5:
                h, w = arr.shape
                m = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
                arr = cv2.warpAffine(arr, m, (w, h),
                                     flags=cv2.INTER_CUBIC,
                                     borderMode=cv2.BORDER_REPLICATE)
        return Image.fromarray(arr)
    except Exception as e:
        logger.warning("Preprocess failed: %s; using raw image", e)
        return img


def ocr_image(img: "Image.Image", lang: str = "eng") -> OcrResult:
    """Run Tesseract; return text + confidence stats."""
    if pytesseract is None or Image is None:
        return OcrResult(text="", mean_confidence=0.0,
                         word_confidences=[], low_conf_ratio=1.0)
    pre = _preprocess(img)
    try:
        data = pytesseract.image_to_data(
            pre, lang=lang, output_type=pytesseract.Output.DICT,
            config="--oem 1 --psm 6",
        )
    except Exception as e:
        logger.warning("Tesseract failed: %s", e)
        return OcrResult(text="", mean_confidence=0.0,
                         word_confidences=[], low_conf_ratio=1.0)

    words: list[str] = []
    confs: list[float] = []
    for text, conf in zip(data.get("text", []), data.get("conf", [])):
        if text and text.strip():
            try:
                c = float(conf)
            except (TypeError, ValueError):
                c = -1.0
            if c < 0:
                continue
            words.append(text)
            confs.append(c)
    if not confs:
        return OcrResult(text="", mean_confidence=0.0,
                         word_confidences=[], low_conf_ratio=1.0)
    mean = float(np.mean(confs)) / 100.0
    low_ratio = sum(1 for c in confs if c < 60) / len(confs)
    return OcrResult(text=" ".join(words), mean_confidence=mean,
                     word_confidences=[c / 100.0 for c in confs],
                     low_conf_ratio=low_ratio)

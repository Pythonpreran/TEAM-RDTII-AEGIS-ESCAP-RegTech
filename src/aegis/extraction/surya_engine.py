"""Surya-backed OCR engine for scanned/image-only PDFs (R2.4, R14.1).

Surya is a high-accuracy, open-source, PyTorch document-OCR model. On clean
printed statute scans it recovers text more faithfully than lighter engines
(correct legal terms, punctuation, and citation numbers), which directly helps
the Round-1 "generating correct citations" bar — so it is the project's
**primary** OCR engine, with the lighter EasyOCR engine as a fast fallback.

This adapter plugs into the same injectable ``ocr_engine`` slot as
:class:`~aegis.extraction.easyocr_engine.EasyOcrEngine` (a callable
``(pdf_bytes, language) -> Sequence[OcrPage]``), so the two are interchangeable
by config with no pipeline changes.

Design notes:

- **GPU-aware**: Surya uses the torch device it detects (an NVIDIA GPU when
  present, else CPU). It is accurate but noticeably slower than EasyOCR, so it is
  best used for a bounded number of pages (see ``max_pages``).
- **PDF rendering via PyMuPDF (``fitz``)** — pages are rasterised in-process, so
  no Poppler/pdf2image system dependency is needed on Windows.
- **Lazy + optional**: ``surya`` and ``fitz`` are imported lazily so importing
  this module (and ``run.py --help`` / unit tests) never requires them. When they
  are absent the engine raises :class:`SuryaUnavailableError`, which the caller
  catches to fall back to EasyOCR.
- **Version sensitivity**: Surya 0.10.x requires ``transformers==4.51.x``; newer
  transformers break its model config. The project pins this in requirements.

The engine targets the Surya 0.10.x Python API
(``RecognitionPredictor`` + ``DetectionPredictor``); it detects the older/newer
call signatures at runtime so minor version drift does not hard-break it.
"""

from __future__ import annotations

import importlib
import threading
import time
from collections.abc import Sequence

from aegis.extraction.scanned_pdf_extractor import OcrPage

__all__ = [
    "SuryaUnavailableError",
    "SuryaOcrEngine",
    "surya_available",
    "import_surya_predictors",
    "gpu_available",
]

_RENDER_DPI = 200

# Surya is a large multi-subpackage tree living under a heavily-scanned
# ``site-packages`` path. On some Windows setups a filesystem-filter driver
# (antivirus real-time scan / Windows Search indexer / OneDrive) momentarily
# holds a Transactional-NTFS lock on a package directory while Python enumerates
# it during import, surfacing as a transient ``OSError`` (e.g. WinError 6714 /
# 6715, "transaction context ... not a valid handle"). The import succeeds on a
# retry, so we retry a few times with a short backoff before giving up. This is
# a benign, targeted robustness wrapper — it never masks a genuine ImportError.
_IMPORT_RETRIES = 5
_IMPORT_BACKOFF_SECONDS = 0.4

# Transient Windows filesystem-transaction errno values seen during scandir on
# the package tree. WinError 6714/6715 map to these OSError.winerror codes.
_TRANSIENT_WINERRORS = frozenset({6714, 6715, 6800, 6801})


def _import_with_retry(module_name: str, attr: str | None = None):
    """Import ``module_name`` (optionally an attribute), retrying transient FS errors.

    Retries only on transient OS filesystem-transaction ``OSError``s (see
    :data:`_TRANSIENT_WINERRORS`) or bare ``OSError`` during import-time directory
    enumeration; a genuine :class:`ImportError`/:class:`ModuleNotFoundError` is
    raised immediately so a real missing dependency is never hidden.
    """
    last_exc: Exception | None = None
    for attempt in range(_IMPORT_RETRIES):
        try:
            module = importlib.import_module(module_name)
            return getattr(module, attr) if attr else module
        except (ImportError, ModuleNotFoundError):
            raise  # a real missing dependency — do not retry/mask
        except OSError as exc:
            winerror = getattr(exc, "winerror", None)
            # Retry transient FS-transaction errors; re-raise anything else.
            if winerror is not None and winerror not in _TRANSIENT_WINERRORS:
                raise
            last_exc = exc
            time.sleep(_IMPORT_BACKOFF_SECONDS * (attempt + 1))
    if last_exc is not None:
        raise last_exc
    raise RuntimeError(f"could not import {module_name}")  # pragma: no cover


class SuryaUnavailableError(RuntimeError):
    """Raised when Surya or PyMuPDF is not importable (Surya OCR cannot run)."""


def import_surya_predictors():
    """Import and return ``(RecognitionPredictor, DetectionPredictor)`` classes.

    Uses :func:`_import_with_retry` so a transient Windows filesystem-transaction
    error during import is retried rather than fatally failing. Raises
    :class:`SuryaUnavailableError` when Surya (or PyMuPDF) is genuinely absent.
    """
    try:
        _import_with_retry("fitz")  # PyMuPDF (page rasteriser)
        det = _import_with_retry("surya.detection", "DetectionPredictor")
        rec = _import_with_retry("surya.recognition", "RecognitionPredictor")
    except (ImportError, ModuleNotFoundError) as exc:
        raise SuryaUnavailableError(
            "surya-ocr / PyMuPDF are not installed (or the transformers pin is "
            "unsatisfied); install surya-ocr==0.10.0 and transformers==4.51.3, "
            "or use the EasyOCR engine."
        ) from exc
    return rec, det


def surya_available() -> bool:
    """True when both surya and PyMuPDF can be imported (Surya OCR can run).

    Retries transient filesystem-transaction import errors so a sporadic OS-level
    hiccup does not falsely report Surya as unavailable.
    """
    try:
        import_surya_predictors()
    except Exception:  # noqa: BLE001
        return False
    return True


def gpu_available() -> bool:
    """True when a CUDA GPU is visible to torch (Surya will use it)."""
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001
        return False


class SuryaOcrEngine:
    """A reusable Surya OCR engine callable ``(pdf_bytes, language) -> [OcrPage]``.

    The heavy Surya predictors (which load model weights) are created once and
    cached, so OCR'ing many documents pays the model-load cost only once. Model
    load and inference are guarded by a lock because the predictors are not
    thread-safe.

    Parameters
    ----------
    max_pages:
        Safety cap on pages OCR'd per document (Surya is the slow step); ``None``
        means no cap.
    render_dpi:
        DPI used to rasterise each PDF page before OCR.
    """

    def __init__(
        self,
        *,
        max_pages: int | None = None,
        render_dpi: int = _RENDER_DPI,
    ) -> None:
        self._max_pages = max_pages
        self._render_dpi = render_dpi
        self._rec = None
        self._det = None
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ #
    # Predictor management
    # ------------------------------------------------------------------ #

    def _predictors(self):
        """Return cached ``(recognition, detection)`` predictors, creating once."""
        with self._lock:
            if self._rec is not None and self._det is not None:
                return self._rec, self._det
            # Retry-wrapped import (handles transient Windows FS-transaction errors).
            RecognitionPredictor, DetectionPredictor = import_surya_predictors()
            self._rec = RecognitionPredictor()
            self._det = DetectionPredictor()
            return self._rec, self._det

    # ------------------------------------------------------------------ #
    # Rendering + OCR
    # ------------------------------------------------------------------ #

    def _render_pages(self, pdf_bytes: bytes):
        """Yield ``(page_index, PIL.Image)`` for each page via PyMuPDF."""
        try:
            import fitz  # PyMuPDF
        except Exception as exc:  # noqa: BLE001
            raise SuryaUnavailableError(
                "PyMuPDF (fitz) is not installed; it is required to rasterise "
                "PDF pages for OCR."
            ) from exc
        from io import BytesIO

        from PIL import Image

        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        try:
            zoom = self._render_dpi / 72.0
            matrix = fitz.Matrix(zoom, zoom)
            count = doc.page_count
            limit = count if self._max_pages is None else min(count, self._max_pages)
            for index in range(limit):
                page = doc.load_page(index)
                pixmap = page.get_pixmap(matrix=matrix)
                image = Image.open(BytesIO(pixmap.tobytes("png"))).convert("RGB")
                yield index, image
        finally:
            doc.close()

    def _run_recognition(self, rec, det, images: list, language: str):
        """Call the Surya recognition predictor across API variants.

        Surya 0.10.x expects ``rec(images, [[lang], ...], det_predictor=det)``;
        some point releases accept ``langs=`` or omit the language list. We try
        the documented signature first and fall back defensively.
        """
        langs = [[language]] * len(images)
        try:
            return rec(images, langs, det_predictor=det)
        except TypeError:
            pass
        try:
            return rec(images, langs, det)
        except TypeError:
            pass
        # Newest signature drops explicit langs.
        return rec(images, det_predictor=det)

    def __call__(self, pdf_bytes: bytes, language: str) -> list[OcrPage]:
        """OCR every page of ``pdf_bytes``; return page-ordered :class:`OcrPage`s.

        Each page is rendered to an image and run through Surya detection +
        recognition; the recognised text lines are kept in reading order. Pages
        that yield no text still produce an (empty) :class:`OcrPage` so page
        numbering stays aligned with the source document.
        """
        rec, det = self._predictors()
        images: list = []
        indices: list[int] = []
        for index, image in self._render_pages(pdf_bytes):
            indices.append(index)
            images.append(image)

        if not images:
            return []

        with self._lock:
            predictions = self._run_recognition(rec, det, images, language or "en")

        pages: list[OcrPage] = []
        for index, prediction in zip(indices, predictions, strict=False):
            text_lines = getattr(prediction, "text_lines", None) or []
            lines = tuple(
                tl.text for tl in text_lines if getattr(tl, "text", "").strip()
            )
            pages.append(
                OcrPage(page_number=index, text="\n".join(lines), lines=lines)
            )
        return pages

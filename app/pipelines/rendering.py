"""Render a document's pages to PNG images for the vision-LLM converter.

Two stages, deliberately kept out of this service's container image:

- **office -> PDF** is delegated to a **Gotenberg** HTTP sidecar (headless
  LibreOffice behind a clean API), the same deployment model as the ``tika`` and
  ``kreuzberg`` sidecars. This keeps LibreOffice — and its cold start, user
  profile, and profile-lock concurrency traps — entirely out of this image.
- **PDF -> PNG** is done locally with **pypdfium2** (pip-only, ships its own
  pdfium, permissive-licensed). No ``apt`` packages, no ``subprocess``.

Every failure raises :class:`ExtractionError` so the route-layer classifier maps
it to ``EXTRACTION_FAILED`` (see ``app/routes/ingest.py``). Filenames appear in
error messages; secrets never do (there are none at this layer).
"""

from __future__ import annotations

import io
import logging
import math
import mimetypes
import threading
from functools import lru_cache
from pathlib import Path

import httpx

from app.pipelines.errors import ExtractionError

# Imported for its side effect: registers the OOXML/OpenDocument mimetypes the
# slim image lacks — Gotenberg dispatches partly on the part's Content-Type.
from app.pipelines import kreuzberg_converter  # noqa: F401  # isort: skip

log = logging.getLogger(__name__)

# PDFium is not thread-safe, and the ctypes bindings release the GIL. Ingests run
# in worker threads, so hold this lock for every pdfium call in the process.
PDFIUM_LOCK = threading.Lock()


@lru_cache(maxsize=2)
def _gotenberg_client(verify: bool) -> httpx.Client:
    """One pooled client per verify mode, reused across calls.

    httpx pins ``verify`` at client construction (timeouts stay per-request),
    so the cache is keyed on it — in practice only one entry ever exists.
    """
    return httpx.Client(verify=verify)


# Office formats LibreOffice (via Gotenberg) can turn into PDF. ``.pdf`` is
# handled separately (no conversion). Anything not in here is rejected before we
# bother the sidecar — the vision engine is only meaningful for paginated,
# renderable documents.
_OFFICE_EXTS = frozenset(
    {".docx", ".doc", ".odt", ".rtf", ".pptx", ".ppt", ".odp", ".xlsx", ".xls", ".ods"}
)


def office_to_pdf(
    path: str,
    *,
    gotenberg_url: str,
    connect_timeout: float = 5.0,
    read_timeout: float = 120.0,
    verify: bool = True,
) -> bytes:
    """Convert an office document to PDF bytes via the Gotenberg sidecar.

    POSTs the file to ``{gotenberg_url}/forms/libreoffice/convert`` as a
    multipart ``files`` part (mirrors ``KreuzbergRemoteConverter``'s upload).
    Split ``httpx.Timeout`` so a stalled sidecar fails fast on connect.
    """
    p = Path(path)
    timeout = httpx.Timeout(connect_timeout, read=read_timeout)
    url = gotenberg_url.rstrip("/") + "/forms/libreoffice/convert"
    content_type = mimetypes.guess_type(p.name)[0] or "application/octet-stream"
    try:
        with p.open("rb") as fh:
            resp = _gotenberg_client(verify).post(
                url,
                files={"files": (p.name, fh, content_type)},
                timeout=timeout,
            )
        resp.raise_for_status()
    except httpx.HTTPError as exc:
        raise ExtractionError(f"gotenberg convert failed for {p.name}: {exc}") from exc
    return resp.content


# ponytail: fixed per-page pixel cap (~4096², ~64 MB RGBA); a setting if needed
_MAX_PAGE_PIXELS = 16_000_000


def pdf_to_pngs(pdf_bytes: bytes, *, dpi: int = 150, max_pages: int = 20) -> list[bytes]:
    """Rasterize the first ``max_pages`` pages of a PDF to PNG byte blobs.

    Pure/local via pypdfium2 — no network, trivially mockable. ``scale`` is
    ``dpi / 72`` because pdfium renders at 72 dpi when ``scale=1``.
    """
    import pypdfium2 as pdfium

    scale = dpi / 72.0
    try:
        pdf = pdfium.PdfDocument(pdf_bytes)
    except Exception as exc:  # pdfium raises its own error types on bad input
        raise ExtractionError(f"could not open PDF for rendering: {exc}") from exc

    pngs: list[bytes] = []
    try:
        page_count = min(len(pdf), max_pages)
        for i in range(page_count):
            page = pdf[i]
            try:
                w, h = page.get_size()  # points
                area = w * h
                page_scale = min(scale, math.sqrt(_MAX_PAGE_PIXELS / area)) if area > 0 else scale
                pil_image = page.render(scale=page_scale).to_pil()
                buf = io.BytesIO()
                pil_image.save(buf, format="PNG")
                pngs.append(buf.getvalue())
            finally:
                page.close()
    except ExtractionError:
        raise
    except Exception as exc:
        raise ExtractionError(f"PDF page render failed: {exc}") from exc
    finally:
        pdf.close()
    return pngs


def render_to_pngs(
    path: str,
    *,
    gotenberg_url: str,
    dpi: int = 150,
    max_pages: int = 20,
    connect_timeout: float = 5.0,
    read_timeout: float = 120.0,
    verify: bool = True,
) -> list[bytes]:
    """Render any supported document to a list of PNG byte blobs.

    ``.pdf`` is read straight off disk and rasterized; office formats go through
    Gotenberg first. Returns one PNG per rendered page (capped at ``max_pages``).
    Raises :class:`ExtractionError` for unsupported types or an empty render.
    """
    ext = Path(path).suffix.lower()
    if ext == ".pdf":
        try:
            pdf_bytes = Path(path).read_bytes()
        except OSError as exc:
            raise ExtractionError(f"could not read {Path(path).name}: {exc}") from exc
    elif ext in _OFFICE_EXTS:
        pdf_bytes = office_to_pdf(
            path,
            gotenberg_url=gotenberg_url,
            connect_timeout=connect_timeout,
            read_timeout=read_timeout,
            verify=verify,
        )
    else:
        raise ExtractionError(
            f"vision-llm rendering does not support {ext or 'this file'!r} ({Path(path).name})"
        )

    with PDFIUM_LOCK:
        pngs = pdf_to_pngs(pdf_bytes, dpi=dpi, max_pages=max_pages)
    if not pngs:
        raise ExtractionError(f"rendering produced no pages for {Path(path).name}")
    return pngs

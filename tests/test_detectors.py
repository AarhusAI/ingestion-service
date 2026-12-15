"""Content-based engine detection (app/pipelines/detectors.py).

Builds minimal ``.docx`` zips and PDFs and asserts the routing decision. No
real Word, no network.
"""

import logging
import zipfile

from app.config import Settings
from app.pipelines.detectors import classify_engine, docx_diagram_profile


def _settings(**overrides) -> Settings:
    # Pin the diagram engine explicitly so these detection tests assert the
    # engine they configure, independent of the code/router default (which is
    # hybrid-diagram). Overridable per test.
    base = {"extraction_router_diagram_engine": "vision-llm"}
    base.update(overrides)
    return Settings(_env_file=None, api_key="a" * 32, **base)


def _write_docx(tmp_path, document_xml, *, app_words=None, name="f.docx"):
    p = tmp_path / name
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("word/document.xml", document_xml)
        if app_words is not None:
            z.writestr(
                "docProps/app.xml",
                f"<Properties><Words>{app_words}</Words></Properties>",
            )
    return str(p)


def _textboxes(n, tag="w:txbxContent"):
    return f"<{tag}><w:t>label</w:t></{tag}>" * n


def _image_drawing(cx, cy):
    """A DrawingML floating picture displayed at cx by cy EMU, like Word emits."""
    return (
        f'<w:drawing><wp:anchor><wp:extent cx="{cx}" cy="{cy}"/>'
        '<wp:effectExtent l="0" t="0" r="0" b="0"/>'
        "<a:graphic><a:graphicData><pic:pic><pic:blipFill>"
        '<a:blip r:embed="rId1"/>'
        "</pic:blipFill></pic:pic></a:graphicData></a:graphic>"
        "</wp:anchor></w:drawing>"
    )


# Display extents (EMU) taken from the real motivating file: the body process
# diagram (~4.26 in²) and a footer logo banner (~0.087 in²).
_REAL_DIAGRAM = (1999615, 1780442)
_LOGO_BANNER = (1016673, 72000)


def test_diagram_heavy_docx_routes_to_vision(tmp_path):
    # 50 text boxes, 5 body words → 50 ≥ 20 and 50/6 ≈ 8.3 ≥ 2.0.
    xml = f"<w:document><w:body>{_textboxes(50)}</w:body></w:document>"
    src = _write_docx(tmp_path, xml, app_words=5)
    assert classify_engine(src, _settings()).engine == "vision-llm"


def test_diagram_engine_name_comes_from_settings(tmp_path):
    xml = f"<w:document><w:body>{_textboxes(50)}</w:body></w:document>"
    src = _write_docx(tmp_path, xml, app_words=5)
    s = _settings(extraction_router_diagram_engine="docling")
    assert classify_engine(src, s).engine == "docling"


def test_ordinary_prose_docx_passes_through(tmp_path):
    body = "<w:p><w:r><w:t>lots of normal prose</w:t></w:r></w:p>"
    xml = f"<w:document><w:body>{body}</w:body></w:document>"
    src = _write_docx(tmp_path, xml, app_words=4000)
    assert classify_engine(src, _settings()).engine is None


def test_few_textboxes_below_floor_passes_through(tmp_path):
    # 10 < EXTRACTION_ROUTER_MIN_TEXTBOXES (20) — never routes regardless of ratio.
    xml = f"<w:document><w:body>{_textboxes(10)}</w:body></w:document>"
    src = _write_docx(tmp_path, xml, app_words=1)
    assert classify_engine(src, _settings()).engine is None


def test_many_textboxes_but_large_body_passes_through(tmp_path):
    # 50 ≥ 20 but ratio 50/1001 ≈ 0.05 < 2.0 — a normal report with some diagrams.
    xml = f"<w:document><w:body>{_textboxes(50)}</w:body></w:document>"
    src = _write_docx(tmp_path, xml, app_words=1000)
    assert classify_engine(src, _settings()).engine is None


def test_vml_and_wps_textboxes_are_counted(tmp_path):
    # 15 legacy VML + 15 modern WPS = 30 ≥ 20, tiny body → routes.
    xml = (
        "<w:document><w:body>"
        + "<v:textbox><w:t>x</w:t></v:textbox>" * 15
        + "<wps:txbx><w:t>y</w:t></wps:txbx>" * 15
        + "</w:body></w:document>"
    )
    src = _write_docx(tmp_path, xml, app_words=2)
    assert classify_engine(src, _settings()).engine == "vision-llm"


def test_missing_app_xml_uses_body_word_fallback(tmp_path):
    # No docProps/app.xml → count <w:t> words after stripping text-box regions.
    # 30 boxes, 2 body words outside any box → 30/3 = 10 ≥ 2.0.
    xml = (
        "<w:document><w:body>"
        "<w:p><w:r><w:t>one two</w:t></w:r></w:p>" + _textboxes(30) + "</w:body></w:document>"
    )
    src = _write_docx(tmp_path, xml, app_words=None)
    assert classify_engine(src, _settings()).engine == "vision-llm"


def test_debug_logs_routing_signal(tmp_path, caplog):
    xml = f"<w:document><w:body>{_textboxes(50)}</w:body></w:document>"
    src = _write_docx(tmp_path, xml, app_words=5, name="Diagram.docx")
    with caplog.at_level(logging.DEBUG, logger="app.pipelines.detectors"):
        classify_engine(src, _settings())
    assert "docx routing Diagram.docx: textboxes=50 body_words=5 ratio=8.33" in caplog.text
    assert "-> vision-llm" in caplog.text


def test_malformed_zip_returns_none(tmp_path):
    p = tmp_path / "broken.docx"
    p.write_bytes(b"this is not a zip file")
    assert classify_engine(str(p), _settings()).engine is None


def test_non_docx_returns_none():
    assert classify_engine("/nonexistent/report.pdf", _settings()).engine is None
    assert classify_engine("notes.txt", _settings()).engine is None


# ----- Raster-image signal (second trigger for the diagram route) -----


def test_large_body_raster_image_routes_to_diagram_engine(tmp_path):
    # One big figure, no textboxes, lots of prose → the raster signal fires.
    xml = f"<w:document><w:body>{_image_drawing(*_REAL_DIAGRAM)}</w:body></w:document>"
    src = _write_docx(tmp_path, xml, app_words=1536)
    assert classify_engine(src, _settings()).engine == "vision-llm"


def test_small_logo_image_passes_through(tmp_path):
    # A logo-sized image (~0.087 in²) is below the area floor → default.
    xml = f"<w:document><w:body>{_image_drawing(*_LOGO_BANNER)}</w:body></w:document>"
    src = _write_docx(tmp_path, xml, app_words=1536)
    assert classify_engine(src, _settings()).engine is None


def test_tiny_icon_below_area_floor_passes_through(tmp_path):
    xml = f"<w:document><w:body>{_image_drawing(150000, 150000)}</w:body></w:document>"
    src = _write_docx(tmp_path, xml, app_words=1536)
    assert classify_engine(src, _settings()).engine is None


def test_many_small_icons_do_not_sum(tmp_path):
    # Ten small icons: count ≥ 1 but each area tiny — we use max, not sum.
    body = _image_drawing(200000, 200000) * 10
    xml = f"<w:document><w:body>{body}</w:body></w:document>"
    src = _write_docx(tmp_path, xml, app_words=1536)
    assert classify_engine(src, _settings()).engine is None


def test_no_body_images_passes_through(tmp_path):
    body = "<w:p><w:r><w:t>just ordinary prose</w:t></w:r></w:p>"
    xml = f"<w:document><w:body>{body}</w:body></w:document>"
    src = _write_docx(tmp_path, xml, app_words=1536)
    assert classify_engine(src, _settings()).engine is None


def test_effect_extent_not_mistaken_for_real_extent(tmp_path):
    # The huge dimensions sit on <wp:effectExtent> (l/t/r/b); the real
    # <wp:extent cx/cy> is tiny, so the area gate must not be fooled.
    drawing = (
        '<w:drawing><wp:anchor><wp:extent cx="150000" cy="150000"/>'
        '<wp:effectExtent l="0" t="0" r="99999999" b="99999999"/>'
        "<a:graphic><a:graphicData><pic:pic><pic:blipFill>"
        '<a:blip r:embed="rId1"/>'
        "</pic:blipFill></pic:pic></a:graphicData></a:graphic></wp:anchor></w:drawing>"
    )
    xml = f"<w:document><w:body>{drawing}</w:body></w:document>"
    src = _write_docx(tmp_path, xml, app_words=10)
    assert classify_engine(src, _settings()).engine is None


def test_textbox_signal_takes_priority_over_raster(tmp_path):
    # Both signals present: routing still happens (same engine); the textbox
    # path is checked first. Profile choice is covered by docx_diagram_profile.
    body = _textboxes(50) + _image_drawing(*_REAL_DIAGRAM)
    xml = f"<w:document><w:body>{body}</w:body></w:document>"
    src = _write_docx(tmp_path, xml, app_words=5)
    assert classify_engine(src, _settings()).engine == "vision-llm"


def test_optional_word_ratio_gate_rejects_prose_heavy_image(tmp_path):
    # area 3.56e12 / (5000+1) ≈ 7.1e8: a gate above that rejects; default 0 keeps.
    xml = f"<w:document><w:body>{_image_drawing(*_REAL_DIAGRAM)}</w:body></w:document>"
    src = _write_docx(tmp_path, xml, app_words=5000)
    assert classify_engine(src, _settings()).engine == "vision-llm"  # gate disabled by default
    strict = _settings(extraction_router_min_image_word_ratio=1e9)
    assert classify_engine(src, strict).engine is None


def test_raster_debug_logs_routing_signal(tmp_path, caplog):
    xml = f"<w:document><w:body>{_image_drawing(*_REAL_DIAGRAM)}</w:body></w:document>"
    src = _write_docx(tmp_path, xml, app_words=1536, name="Wheel.docx")
    with caplog.at_level(logging.DEBUG, logger="app.pipelines.detectors"):
        classify_engine(src, _settings())
    assert "docx routing Wheel.docx: images=1" in caplog.text
    assert "-> vision-llm" in caplog.text


# ----- docx_diagram_profile (vector vs raster vision-pass profile) -----


def test_docx_diagram_profile_vector_is_topology(tmp_path):
    xml = f"<w:document><w:body>{_textboxes(30)}</w:body></w:document>"
    src = _write_docx(tmp_path, xml, app_words=5)
    assert docx_diagram_profile(src, _settings()) == "diagram-topology"


def test_docx_diagram_profile_raster_is_figure(tmp_path):
    xml = f"<w:document><w:body>{_image_drawing(*_REAL_DIAGRAM)}</w:body></w:document>"
    src = _write_docx(tmp_path, xml, app_words=1536)
    assert docx_diagram_profile(src, _settings()) == "figure"


def test_docx_diagram_profile_missing_file_defaults_to_topology():
    assert docx_diagram_profile("/nonexistent/x.docx", _settings()) == "diagram-topology"


# ----- classify_engine: full decision (engine + signal + metrics) -----


def test_classify_engine_textbox_signal_with_metrics(tmp_path):
    xml = f"<w:document><w:body>{_textboxes(50)}</w:body></w:document>"
    src = _write_docx(tmp_path, xml, app_words=5)
    decision = classify_engine(src, _settings())
    assert decision.engine == "vision-llm"
    assert decision.signal == "textbox"
    assert decision.metrics["textboxes"] == 50
    assert decision.metrics["body_words"] == 5
    assert decision.metrics["ratio"] > 2.0


def test_classify_engine_raster_signal_with_metrics(tmp_path):
    xml = f"<w:document><w:body>{_image_drawing(*_REAL_DIAGRAM)}</w:body></w:document>"
    src = _write_docx(tmp_path, xml, app_words=1536)
    decision = classify_engine(src, _settings())
    assert decision.engine == "vision-llm"
    assert decision.signal == "raster"
    assert decision.metrics["image_count"] == 1
    assert decision.metrics["max_image_emu"] > 0


def test_classify_engine_default_carries_metrics(tmp_path):
    # Enough textboxes to be measured, but the ratio is below the gate → default
    # decision, but the measured numbers are still surfaced ("why default").
    body = "<w:p><w:r><w:t>" + ("word " * 100) + "</w:t></w:r></w:p>" + _textboxes(20)
    xml = f"<w:document><w:body>{body}</w:body></w:document>"
    src = _write_docx(tmp_path, xml, app_words=100)
    decision = classify_engine(src, _settings())
    assert decision.engine is None
    assert decision.signal == "default"
    assert decision.metrics["textboxes"] == 20


def test_classify_engine_non_docx_is_default():
    decision = classify_engine("notes.txt", _settings())
    assert decision.engine is None
    assert decision.signal == "default"
    assert decision.metrics == {}


def test_csv_and_tsv_route_to_csv_engine():
    for name in ("export.csv", "EXPORT.TSV"):
        decision = classify_engine(name, _settings())
        assert (decision.engine, decision.signal) == ("csv", "csv")


# ----- PDF occlusion signal (text painted over by a later opaque fill) -----


def _write_pdf(tmp_path, *page_streams: bytes, name="f.pdf") -> str:
    """Write a minimal valid PDF: one page per content stream, Helvetica as /F1."""
    page_ids = [4 + 2 * i for i in range(len(page_streams))]
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids ["
        + b" ".join(b"%d 0 R" % p for p in page_ids)
        + b"] /Count %d >>" % len(page_streams),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    for page_id, stream in zip(page_ids, page_streams, strict=True):
        objs.append(
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] "
            b"/Resources << /Font << /F1 3 0 R >> >> /Contents %d 0 R >>" % (page_id + 1)
        )
        objs.append(b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream")
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objs, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % number + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    out += b"".join(b"%010d 00000 n \n" % o for o in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref)
    p = tmp_path / name
    p.write_bytes(bytes(out))
    return str(p)


# "2.14" painted, then a white box over it, then "2.08" on top.
_OCCLUDED = (
    b"BT /F1 12 Tf 40 700 Td (Room) Tj ET "
    b"BT /F1 12 Tf 100 700 Td (2.14) Tj ET "
    b"1 g 95 695 40 20 re f "
    b"0 g BT /F1 12 Tf 100 712 Td (2.08) Tj ET"
)
# The same box painted FIRST: background shading, not a cover.
_SHADED = b"1 g 95 695 40 20 re f 0 g BT /F1 12 Tf 100 700 Td (2.14) Tj ET"
# An OCR layer: invisible text (render mode 3) below a full-page scan image.
_OCR_SCAN = (
    b"BT /F1 12 Tf 3 Tr 100 700 Td (2.14) Tj ET "
    b"q 595 0 0 842 0 0 cm BI /W 1 /H 1 /CS /G /BPC 8 ID \xff EI Q"
)
# A white curved shape painted after the text. Its bounding box covers the text.
_CURVED = b"BT /F1 12 Tf 100 700 Td (2.14) Tj ET 1 g 95 695 m 95 725 135 725 135 695 c f"
# Explicit values, so the container environment cannot change the result.
_VLM = {"vision_llm_api_base_url": "http://vlm:8000/v1", "vision_llm_max_pages": 20}


def test_pdf_with_painted_over_text_routes_to_vision(tmp_path):
    decision = classify_engine(_write_pdf(tmp_path, _OCCLUDED), _settings(**_VLM))
    assert (decision.engine, decision.signal) == ("vision-llm", "occluded")
    # "Room" and "2.08" are not counted.
    assert decision.metrics == {"hidden_chars": 4, "page_count": 1, "hidden_pages": [1]}


def test_pdf_fill_painted_before_text_is_not_occlusion(tmp_path):
    decision = classify_engine(_write_pdf(tmp_path, _SHADED), _settings(**_VLM))
    assert (decision.engine, decision.signal) == (None, "default")
    assert decision.metrics["hidden_chars"] == 0


def test_pdf_invisible_ocr_layer_below_scan_image_is_not_occlusion(tmp_path):
    decision = classify_engine(_write_pdf(tmp_path, _OCR_SCAN), _settings(**_VLM))
    assert (decision.engine, decision.signal) == (None, "default")


def test_pdf_curved_shape_over_text_is_not_occlusion(tmp_path):
    decision = classify_engine(_write_pdf(tmp_path, _CURVED), _settings(**_VLM))
    assert (decision.engine, decision.signal) == (None, "default")


def test_occluded_pdf_stays_default_without_vision_endpoint(tmp_path):
    s = _settings(**{**_VLM, "vision_llm_api_base_url": ""})
    decision = classify_engine(_write_pdf(tmp_path, _OCCLUDED), s)
    assert (decision.engine, decision.signal) == (None, "default")
    assert decision.metrics["occluded_skipped"] == "vision_llm_not_configured"


def test_occluded_pdf_stays_default_when_over_page_cap(tmp_path):
    s = _settings(**{**_VLM, "vision_llm_max_pages": 1})
    decision = classify_engine(_write_pdf(tmp_path, _OCCLUDED, _OCCLUDED), s)
    assert (decision.engine, decision.signal) == (None, "default")
    assert decision.metrics["occluded_skipped"] == "too_many_pages"
    assert decision.metrics["hidden_pages"] == [1, 2]

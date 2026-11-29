"""Actual ReportLab layout of synthetic approved snapshots, without a model call."""

import json
import math
from pathlib import Path
import re
import sqlite3

import pytest
from reportlab import rl_config
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Flowable, Paragraph, Table

from hankeluotsi import idea_paper_pdf as paper
from hankeluotsi.draft_schemas import ApplicationDraft
from hankeluotsi.schemas import ProjectIdea


APPROVED_AT = "2026-11-14T10:00:00+00:00"
FIXTURE = Path(__file__).parent / "fixtures" / "planning_quality_cases_v1.json"


def source(language):
    case = next(item for item in json.loads(FIXTURE.read_text(encoding="utf-8"))["cases"]
        if item["language"] == language)
    return ProjectIdea.model_validate(case["idea"]), ApplicationDraft.model_validate(case["draft"])


def trace_layout(monkeypatch):
    paragraphs, bounds, footers = [], [], []
    original_draw = Flowable.drawOn
    original_right = Canvas.drawRightString

    def record(document, flowable):
        if isinstance(flowable, Paragraph):
            paragraphs.append(flowable.getPlainText())
        elif isinstance(flowable, Table):
            for row in flowable._cellvalues:
                for cell in row:
                    for child in cell if isinstance(cell, (tuple, list)) else [cell]:
                        record(document, child)

    def draw(flowable, canvas, x, y, _sW=0):
        if isinstance(flowable, (Paragraph, Table)):
            adjusted_x = flowable._hAlignAdjust(x, _sW)
            left, bottom = canvas.absolutePosition(adjusted_x, y)
            width, height = ((flowable._width, flowable._height) if isinstance(flowable, Table)
                else (flowable.width, flowable.height))
            bounds.append((canvas.getPageNumber(), left, bottom, width, height))
        return original_draw(flowable, canvas, x, y, _sW)

    def footer(canvas, x, y, text, *args, **kwargs):
        if text.startswith(("Page ", "Sivu ")):
            footers.append(text)
        return original_right(canvas, x, y, text, *args, **kwargs)

    monkeypatch.setattr(paper._IdeaPaperDocument, "afterFlowable", record)
    monkeypatch.setattr(Flowable, "drawOn", draw)
    monkeypatch.setattr(Canvas, "drawRightString", footer)
    return paragraphs, bounds, footers


@pytest.mark.parametrize("language", ["fi", "en"])
def test_approved_paper_is_readable_a4_unicode_paginated_and_keeps_all_recorded_content(monkeypatch, language):
    idea, draft = source(language)
    before = (idea.model_dump(mode="json"), draft.model_dump(mode="json"))
    paragraphs, bounds, footers = trace_layout(monkeypatch)

    pdf = paper.render_idea_paper_pdf(idea.title, idea, draft, approved_at=APPROVED_AT, language=language)

    assert pdf.startswith(b"%PDF-") and b"/FontFile2" in pdf and b"/ToUnicode" in pdf
    pages = len(re.findall(rb"/Type\s*/Page\b", pdf))
    assert 3 <= pages <= 5  # Existing substantive synthetic fixture; no page padding.
    assert footers == [("Sivu " if language == "fi" else "Page ") + str(i) for i in range(1, pages + 1)]
    media = re.search(rb"/MediaBox\s*\[\s*0\s+0\s+([\d.]+)\s+([\d.]+)\s*\]", pdf)
    assert media and math.isclose(float(media[1]), A4[0], abs_tol=0.001)
    assert math.isclose(float(media[2]), A4[1], abs_tol=0.001)
    assert bounds
    for _, left, bottom, width, height in bounds:
        assert left >= 18 * mm - 0.2
        assert bottom >= 22 * mm - 0.2
        assert left + width <= A4[0] - 18 * mm + 0.2
        assert bottom + height <= A4[1] - 24 * mm + 0.2
    font = pdfmetrics.getFont("HankeVera")
    assert all(font.face.charToGlyph[ord(char)] != 0 for char in "äöåÄÖÅ›·–")

    text = " ".join(paragraphs)
    required = [idea.title, idea.development_need, idea.expected_change, idea.geography,
        *(idea.partners or []), *idea.target_groups, idea.funding_context,
        draft.project_summary, draft.background_need, draft.general_objective,
        draft.sustainability, draft.longer_term_impact, *draft.target_groups, *draft.beneficiaries,
        *draft.outputs, *draft.assumptions, *draft.open_questions]
    for collection in (draft.objectives, draft.work_packages, draft.activities,
                       draft.expected_results, draft.proposed_indicators):
        required.extend(item.description for item in collection)
        required.extend(item.id for item in collection)
    required.extend(item.measurement_method for item in draft.proposed_indicators)
    required.extend(item.period for item in draft.timeline)
    required.extend(item.partner for item in draft.partner_roles)
    required.extend(item.role for item in draft.partner_roles)
    required.extend(item.description for item in draft.risks)
    required.extend(item.mitigation for item in draft.risks)
    for value in required:
        if value:
            assert value in text, value
    assert paper._approval_label(APPROVED_AT, language) in text
    assert before == (idea.model_dump(mode="json"), draft.model_dump(mode="json"))
    assert ("Rahoitustausta" if language == "fi" else "Funding context") in text
    assert ("eivät yksin vahvista" if language == "fi" else "do not establish confirmed") in text
    assert ("eivät riippumattomasti varmennettuja" if language == "fi" else "not independently verified facts") in text


def test_pdf_does_not_interpret_markup_modify_models_or_contact_database_or_network(monkeypatch):
    idea, draft = source("en")
    marker = '<b>FICTIONAL_PLAIN_TEXT</b> & <script>never_execute()</script>'
    idea.title = marker
    draft.project_summary = marker
    before = (idea.model_dump(mode="json"), draft.model_dump(mode="json"))
    paragraphs, _, _ = trace_layout(monkeypatch)

    def forbidden(*args, **kwargs):
        pytest.fail("The pure PDF renderer must not access SQLite")

    monkeypatch.setattr(sqlite3, "connect", forbidden)
    pdf = paper.render_idea_paper_pdf(idea.title, idea, draft, approved_at=APPROVED_AT)
    assert pdf.startswith(b"%PDF-") and marker in " ".join(paragraphs)
    assert before == (idea.model_dump(mode="json"), draft.model_dump(mode="json"))


@pytest.mark.parametrize("language", ["fi", "en"])
def test_oversized_source_table_row_and_indicator_split_without_losing_ending(monkeypatch, language):
    idea, draft = source(language)
    idea.development_need = ("Fictional source detail for a synthetic training pilot. " * 230
        + " Ääkköset åäö FICTIONAL_SOURCE_END")
    draft.proposed_indicators[0].measurement_method = (
        "Fictional observation criterion and denominator. " * 190 + " Ääkköset FICTIONAL_INDICATOR_END")
    draft.outputs = ["Unbroken fictional label: " + "x" * 1700 + " FICTIONAL_OUTPUT_END"]
    monkeypatch.setattr(rl_config, "pageCompression", 0)
    _, bounds, _ = trace_layout(monkeypatch)
    pdf = paper.render_idea_paper_pdf(idea.title, idea, draft, approved_at=APPROVED_AT, language=language)
    assert len(re.findall(rb"/Type\s*/Page\b", pdf)) > 5  # Preserve content instead of forcing a cap.
    assert all(marker in pdf for marker in (b"FICTIONAL_SOURCE_END", b"FICTIONAL_INDICATOR_END", b"FICTIONAL_OUTPUT_END"))
    for _, left, bottom, width, height in bounds:
        assert left >= 18 * mm - 0.2 and bottom >= 22 * mm - 0.2
        assert left + width <= A4[0] - 18 * mm + 0.2
        assert bottom + height <= A4[1] - 24 * mm + 0.2


@pytest.mark.parametrize("approved_at", [None, "", "   "])
def test_renderer_requires_recorded_approval_timestamp(approved_at):
    idea, draft = source("en")
    with pytest.raises(ValueError, match="approval timestamp"):
        paper.render_idea_paper_pdf(idea.title, idea, draft, approved_at=approved_at)


@pytest.mark.parametrize("language", ["en", "fi"])
def test_ordinary_activity_table_stays_complete_without_empty_continuation(monkeypatch, language):
    idea, draft = source(language)
    tables = []
    draw = paper.Table.drawOn

    def record(table, canvas, *args, **kwargs):
        texts = []
        for row in table._cellvalues:
            for cell in row:
                for item in cell if isinstance(cell, (tuple, list)) else [cell]:
                    if hasattr(item, "getPlainText"):
                        texts.append(item.getPlainText())
        if texts and texts[0] == ("Toimenpide" if language == "fi" else "Activity"):
            tables.append(texts)
        return draw(table, canvas, *args, **kwargs)

    monkeypatch.setattr(paper.Table, "drawOn", record)
    paper.render_idea_paper_pdf(idea.title, idea, draft, approved_at=APPROVED_AT, language=language)
    assert len(tables) == 1
    assert draft.activities[0].description in " ".join(tables[0])


@pytest.mark.parametrize("language,expected", [("fi", "13.11.2026 12:00 UTC"), ("en", "2026-11-13 12:00 UTC")])
def test_approval_date_label_is_readable_and_keeps_timezone(language, expected):
    assert paper._approval_label("2026-11-13T12:00:00.123456+00:00", language) == expected


@pytest.mark.parametrize("language", ["fi", "en"])
def test_historical_short_assumptions_are_grouped_and_placeholder_roles_remain_verbatim(monkeypatch, language):
    cases = json.loads((FIXTURE.parent / "professional_quality_scenarios_v1.json").read_text(encoding="utf-8"))["cases"]
    case = cases[1]
    idea, draft = ProjectIdea.model_validate(case["idea"]), ApplicationDraft.model_validate(case["draft"])
    paragraphs, _, _ = trace_layout(monkeypatch)
    pages = []
    original = paper._IdeaPaperDocument.afterFlowable

    def record(document, flowable):
        original(document, flowable)
        if isinstance(flowable, Paragraph):
            pages.append((document.page, flowable.getPlainText()))

    monkeypatch.setattr(paper._IdeaPaperDocument, "afterFlowable", record)
    before = draft.model_dump_json()
    paper.render_idea_paper_pdf(idea.title, idea, draft, approved_at=APPROVED_AT, language=language)
    assumption_pages = {page for page, text in pages if any(value in text for value in draft.assumptions)}
    assert len(assumption_pages) == 1
    for page in assumption_pages:
        first = next(text for number, text in pages if number == page)
        assert not any(value in first for value in draft.assumptions)
    text = " ".join(paragraphs)
    assert "Q3-Q4 2025" in text
    assert all(role.role in text for role in draft.partner_roles)
    assert ("Vastuu on vahvistettava" if language == "fi" else "Responsibility requires confirmation") in text
    assert draft.model_dump_json() == before


@pytest.mark.parametrize("language", ["fi", "en"])
def test_development_tables_and_indicator_blocks_preserve_links_and_page_bounds(monkeypatch, language):
    case = json.loads((FIXTURE.parent / "professional_quality_scenarios_v1.json").read_text(encoding="utf-8"))["cases"][2]
    idea, draft = ProjectIdea.model_validate(case["idea"]), ApplicationDraft.model_validate(case["draft"])
    paragraphs, bounds, _ = trace_layout(monkeypatch)
    paper.render_idea_paper_pdf(idea.title, idea, draft, approved_at=APPROVED_AT, language=language)
    text = " ".join(paragraphs)
    for item in (*draft.activities, *draft.expected_results, *draft.proposed_indicators):
        assert item.id in text and item.description in text
    assert all(value in text for value in draft.outputs)
    for _, left, bottom, width, height in bounds:
        assert left >= 18 * mm - .2 and bottom >= 22 * mm - .2
        assert left + width <= A4[0] - 18 * mm + .2
        assert bottom + height <= A4[1] - 24 * mm + .2



@pytest.mark.parametrize("language", ["en", "fi"])
def test_risk_heading_and_first_row_use_available_page_without_holding_whole_table(monkeypatch, language):
    idea, draft = source(language)
    risk = draft.risks[0]
    draft.risks = [risk.model_copy(update={
        "description": f"RISK_START_{i} " + "Delivery capacity requires staffing confirmation. " * 3,
        "mitigation": f"MITIGATION_{i} " + "Confirm availability with fictional stakeholders. " * 3,
    }) for i in range(5)]
    located = {}
    repeated_headers = []

    def record(document, flowable):
        if isinstance(flowable, Paragraph):
            text = flowable.getPlainText()
            for heading in ("05", "06"):
                if text.startswith(heading + " "):
                    located[heading] = document.page
        if isinstance(flowable, Table):
            first_column = [cell.getPlainText() for row in flowable._cellvalues for cell in row[0]
                            if isinstance(cell, Paragraph)]
            markers = [text.split()[0] for text in first_column if text.startswith("RISK_START_")]
            if markers:
                repeated_headers.append(first_column[0])
                for marker in markers:
                    assert marker not in located
                    located[marker] = document.page

    monkeypatch.setattr(paper._IdeaPaperDocument, "afterFlowable", record)
    paper.render_idea_paper_pdf(idea.title, idea, draft, approved_at=APPROVED_AT, language=language)
    assert located["05"] == located["06"] == located["RISK_START_0"] < located["RISK_START_4"]
    assert len([key for key in located if key.startswith("RISK_START_")]) == 5
    assert repeated_headers == [("Riski" if language == "fi" else "Risk")] * 2

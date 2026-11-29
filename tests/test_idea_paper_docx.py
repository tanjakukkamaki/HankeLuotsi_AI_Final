"""Native Word packages and faithful cross-format content, using fictional sources."""

from io import BytesIO
import json
from pathlib import Path
import re
import sqlite3
from types import SimpleNamespace
from zipfile import ZipFile
from xml.etree import ElementTree as ET

from docx import Document
import pytest

from hankeluotsi import idea_paper_docx as word, idea_paper_pdf as pdf
from hankeluotsi.draft_exporter import (
    _text, DISCLAIMER, export_approved_idea_paper_word, export_approved_idea_paper_pdf, export_approved_markdown,
)
from hankeluotsi.draft_schemas import ApplicationDraft, ReviewReport
from hankeluotsi.draft_workflow import WorkflowService
from hankeluotsi.i18n import translate
from hankeluotsi.idea_paper_text import approval_label, original_idea_rows
from hankeluotsi.repository import ExportNotApproved, ProjectRepository
from hankeluotsi.review_evidence import ReviewSelection
from hankeluotsi.schemas import ProjectIdea


DATA = Path(__file__).parent / "fixtures"
CASES = json.loads((DATA / "professional_quality_scenarios_v1.json").read_text(encoding="utf-8"))["cases"]
APPROVED_AT = "2026-11-13T14:05:00+00:00"
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def texts(package):
    with ZipFile(BytesIO(package)) as archive:
        return "\n".join(element.text or "" for name in archive.namelist() if name.startswith("word/") and name.endswith(".xml")
            for element in ET.fromstring(archive.read(name)).iter(W + "t"))


def content_values(value):
    """All stored source text and reference IDs, excluding supplementary provenance."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, list):
        for item in value:
            yield from content_values(item)
    elif isinstance(value, dict):
        for name, item in value.items():
            if name not in {"schema_version", "generation_metadata", "status"}:
                yield from content_values(item)


def approved(tmp_path, case):
    repository = ProjectRepository(tmp_path / "fictional.sqlite3")
    project = repository.create_project(case["idea"], operation_id="idea")
    repository.save_concept(project.project_id, case["concept"], operation_id="concept")
    repository.save_draft(project.project_id, case["draft"], model_type=ApplicationDraft, operation_id="draft")
    review = ReviewReport(strengths=["Fictional linked-ID test control; no model evaluation."], findings=[],
        overall_assessment="Synthetic export test.", missing_information=[], uncertainties=["Not independent validation."])
    repository.save_review(project.project_id, review, model_type=ReviewReport, deterministic_findings=[], operation_id="review")
    return repository, repository.approve_project(project.project_id, operation_id="historical-human-approval")


@pytest.mark.parametrize("method", [
    "Assessment follows the fictional measurement protocol. " * 12,
    "Assessment follows the fictional measurement protocol. " * 22,
    "Assessment step.\n" * 12 + "Record the result.",
])
def test_indicator_rows_request_keep_together_regardless_of_method_length(method):
    case = CASES[0]
    draft = ApplicationDraft.model_validate(case["draft"])
    indicator = draft.proposed_indicators[0]
    indicator.measurement_method = method.strip()
    package = word.render_idea_paper_docx(case["idea"]["title"], case["idea"], draft, approved_at=APPROVED_AT)
    document = Document(BytesIO(package))
    table = next(t for t in document.tables if t.rows[1].cells[-1].text == indicator.measurement_method)
    assert table.rows[0]._tr.find(W + "trPr/" + W + "tblHeader") is not None
    row = table.rows[1]
    assert row._tr.find(W + "trPr/" + W + "cantSplit") is not None
    assert [c.text for c in row.cells] == [indicator.description, ", ".join(indicator.result_ids), method.strip()]
    assert any(p.text.startswith(indicator.id + " · ") for p in document.paragraphs)


@pytest.mark.parametrize("case", CASES, ids=lambda item: item["case_id"])
@pytest.mark.parametrize("language", ["fi", "en"])
def test_native_word_has_every_approved_field_a4_styles_tables_page_field_and_uncertainty(case, language):
    idea, draft = ProjectIdea.model_validate(case["idea"]), ApplicationDraft.model_validate(case["draft"])
    before = idea.model_dump_json(), draft.model_dump_json()
    package = word.render_idea_paper_docx(idea.title, idea, draft, approved_at=APPROVED_AT, language=language)
    document = Document(BytesIO(package))
    text = texts(package)
    for value in content_values({"idea": case["idea"], "draft": case["draft"]}):
        assert value in text, value
    section = document.sections[0]
    assert abs(section.page_width.mm - 210) < .1 and abs(section.page_height.mm - 297) < .1
    assert section.left_margin.mm == pytest.approx(18, abs=.1)
    assert section.right_margin.mm == pytest.approx(18, abs=.1)
    headings = [p for p in document.paragraphs if p.style.name == "Heading 1"]
    assert len(headings) == 9 and headings[0].text.startswith("01") and headings[-1].text.startswith("09")
    assert any(p.style.name == "Heading 3" and "WP1" in p.text for p in document.paragraphs)
    assert document.tables and all(len(t.rows) >= 2 for t in document.tables)
    for table in document.tables:
        assert not table.autofit
        assert table.rows[0]._tr.find(W + "trPr/" + W + "tblHeader") is not None
        assert sum(c.width.mm for c in table.columns) == pytest.approx(174, abs=.2)
    with ZipFile(BytesIO(package)) as archive:
        assert archive.testzip() is None
        names = archive.namelist()
        assert not any("media/" in name or "embeddings/" in name or name.endswith(".bin") for name in names)
        assert not any(e.attrib.get("TargetMode") == "External" for name in names if name.endswith(".rels")
            for e in ET.fromstring(archive.read(name)))
        root = ET.fromstring(archive.read("word/document.xml"))
        assert len(list(root.iter(W + "sectPr"))) == 1
        body = list(root.find(W + "body"))
        assert body[-2].tag == W + "tbl"
        assert all(next_block.tag != W + "p" or next_block.find(".//" + W + "t") is not None
                   for block, next_block in zip(body, body[1:]) if block.tag == W + "tbl")
        assert not any(br.get(W + "type") == "page" for br in root.iter(W + "br"))
        assert not list(root.iter(W + "altChunk")) and not list(root.iter(W + "drawing"))
        assert ET.fromstring(archive.read("word/settings.xml")).find(W + "documentProtection") is None
        footers = [ET.fromstring(archive.read(name)) for name in names if re.fullmatch(r"word/footer\d+.xml", name)]
        assert any(field.attrib[W + "instr"] == "PAGE" for root in footers for field in root.iter(W + "fldSimple"))
    assert ("muokattava kopio" if language == "fi" else "editable copy") in text
    assert ("eivät riippumattomasti varmennettuja" if language == "fi" else "not independently verified facts") in text
    assert before == (idea.model_dump_json(), draft.model_dump_json())
    if case["case_id"] == "S2":
        assert "Q3-Q4 2025" in text and "provided" in text and "proposed" in text
        assert ("Vastuu on vahvistettava" if language == "fi" else "Responsibility requires confirmation") in text


@pytest.mark.parametrize("language", ["en", "fi"])
@pytest.mark.parametrize("case", CASES, ids=lambda item: item["case_id"])
def test_all_formats_agree_on_approved_plan_and_export_leaves_database_bytes_unchanged(tmp_path, monkeypatch, language, case):
    repository, original = approved(tmp_path, case)
    database_before = repository.database_path.read_bytes()
    paragraphs = []

    def record(document, flowable):
        if isinstance(flowable, pdf.Paragraph):
            paragraphs.append(flowable.getPlainText())
        elif isinstance(flowable, pdf.Table):
            for row in flowable._cellvalues:
                for cell in row:
                    for child in cell if isinstance(cell, (list, tuple)) else [cell]:
                        record(document, child)

    monkeypatch.setattr(pdf._IdeaPaperDocument, "afterFlowable", record)
    docx = export_approved_idea_paper_word(repository, original.project_id, language=language)
    export_approved_idea_paper_pdf(repository, original.project_id, language=language)
    markdown = export_approved_markdown(repository, original.project_id, language=language)
    word_text, pdf_text = texts(docx), " ".join(paragraphs)
    if language == "fi":
        approval = "Luonnos hyväksytty vientiin"
        scope = ("Hyväksyntä koskee vain tämän suunnitteluluonnoksen vientiä. "
                 "Tietojen paikkansapitävyys, rahoituskelpoisuus ja ohjelman vaatimusten täyttyminen on tarkistettava erikseen.")
    else:
        approval = "Draft approved for export"
        scope = ("Approval authorizes export of this planning draft only. "
                 "Factual accuracy, funding eligibility and programme compliance still require verification.")
    assert all(approval in output for output in (word_text, pdf_text, markdown))
    assert scope in word_text and scope in pdf_text and _text(scope) in markdown
    disclaimer = translate(DISCLAIMER, language)
    assert all(disclaimer in output for output in (word_text, pdf_text, markdown))
    assert approval_label(original.approved_at, language) in word_text and approval_label(original.approved_at, language) in pdf_text
    assert _text(original.approved_at) in markdown
    assert approval in Document(BytesIO(docx)).sections[0].footer.paragraphs[0].text
    for value in content_values(case["draft"]):
        assert value in word_text and value in pdf_text and _text(value) in markdown
    for field, value in original_idea_rows(original.idea, language):
        assert field in word_text and field in pdf_text and _text(field) in markdown
        for line in value.splitlines():
            assert line in word_text and line in pdf_text and _text(line) in markdown
    assert repository.load_project(original.project_id) == original
    assert repository.database_path.read_bytes() == database_before


@pytest.mark.parametrize("extra_invalid", [False, True], ids=["vertical-tab", "all-rendering-paths"])
def test_approved_legacy_xml_characters_are_rendered_in_word_without_changing_the_snapshot(tmp_path, extra_invalid):
    case = CASES[0]
    idea = ProjectIdea.model_validate(case["idea"])
    draft = ApplicationDraft.model_validate(case["draft"])
    draft.project_summary = "Fictional summary\x0bwith a second line."
    if extra_invalid:
        idea.title = "Fictional\x00project"
        idea.development_need = "Source context\x0ccontinues here."
        draft.work_packages[0].description = "Proposed work\ufffewith a retained boundary."
        draft.proposed_indicators[0].measurement_method = "Count\x01participants\twithout dropping text."

    repository = ProjectRepository(tmp_path / "legacy-xml.sqlite3")
    project_id = repository.create_project(idea, operation_id="idea").project_id
    repository.save_concept(project_id, case["concept"], operation_id="concept")
    repository.save_draft(project_id, draft, model_type=ApplicationDraft, operation_id="draft")
    selection = ReviewSelection(strengths=["Fictional planning input."], findings=[], missing_information=[],
        overall_assessment="Fictional review.", uncertainties=["Confirm the measurement plan."])
    client = SimpleNamespace(generate=lambda *args, **kwargs: SimpleNamespace(
        data=selection, model="fictional", finish_reason="stop"))
    service = WorkflowService(repository, client_factory=lambda *args: client)
    service.review_draft(project_id, provider="local", operation_id="review")
    original = service.approve(project_id, operation_id="approve",
                               expected_source=repository.source_fingerprint(project_id))
    database_before = repository.database_path.read_bytes()

    package = export_approved_idea_paper_word(repository, project_id)
    with ZipFile(BytesIO(package)) as archive:
        assert archive.testzip() is None
        for name in ("word/document.xml", "docProps/core.xml"):
            ET.fromstring(archive.read(name))
    document = Document(BytesIO(package))
    assert "Fictional summary\nwith a second line." in [p.text for p in document.paragraphs]
    if extra_invalid:
        assert document.core_properties.title == document.paragraphs[0].text == "Fictional\ufffdproject"
        assert any("Proposed work\ufffdwith a retained boundary." in p.text and p.style.name == "Heading 3"
                   for p in document.paragraphs)
        cells = [cell.text for table in document.tables for row in table.rows for cell in row.cells]
        assert "Count\ufffdparticipants\twithout dropping text." in cells
        assert "Source context\ncontinues here." in cells
    assert export_approved_idea_paper_pdf(repository, project_id).startswith(b"%PDF")
    markdown = export_approved_markdown(repository, project_id)
    assert _text(draft.project_summary) in markdown
    assert "\ufffd" not in markdown
    assert repository.load_project(project_id) == original
    assert repository.database_path.read_bytes() == database_before


@pytest.mark.parametrize("length", [255, 256, 305])
def test_approved_title_is_limited_only_in_docx_metadata(tmp_path, monkeypatch, length):
    title = ("Fictional Ääkköset and 🧭 planning title " * length)[:length - 1] + "Ω"
    case = CASES[0]
    repository, original = approved(tmp_path, {**case, "idea": {**case["idea"], "title": title}})
    database_before = repository.database_path.read_bytes()

    package = export_approved_idea_paper_word(repository, original.project_id)
    with ZipFile(BytesIO(package)) as archive:
        assert archive.testzip() is None
        for name in ("docProps/core.xml", "word/document.xml"):
            ET.fromstring(archive.read(name))
    document = Document(BytesIO(package))
    assert document.core_properties.title == title[:255]
    assert document.paragraphs[0].style.name == "Title"
    assert document.paragraphs[0].text == title
    assert document.tables[-1].cell(1, 1).text == title

    pdf_text = []

    def record_paragraph(_, flowable):
        if isinstance(flowable, pdf.Paragraph):
            pdf_text.append(flowable.getPlainText())

    monkeypatch.setattr(pdf._IdeaPaperDocument, "afterFlowable", record_paragraph)
    assert export_approved_idea_paper_pdf(repository, original.project_id).startswith(b"%PDF")
    assert title in pdf_text
    assert export_approved_markdown(repository, original.project_id).startswith("# " + _text(title) + "\n")
    assert original.idea.title == title and repository.load_project(original.project_id) == original
    assert repository.database_path.read_bytes() == database_before


@pytest.mark.parametrize("invalid", ["unapproved", "stale_findings", "invalid_evidence", "missing_approval_time"])
def test_word_cannot_bypass_shared_approval_and_evidence_gate(tmp_path, monkeypatch, invalid):
    repository, project = approved(tmp_path, CASES[0])
    record = repository.load_project(project.project_id)
    if invalid == "unapproved":
        def unapproved(_):
            raise ExportNotApproved("only human-approved projects can be exported")
        monkeypatch.setattr(repository, "load_for_export", unapproved)
    else:
        if invalid == "stale_findings":
            record.deterministic_findings.append({"code": "FORGED"})
        elif invalid == "invalid_evidence":
            record.review["findings"] = [dict(reference="O1", evidence_quote="fabricated absent text",
                observation="Fictional weakness", suggestion="Confirm evidence", severity="question")]
        else:
            from dataclasses import replace
            record = replace(record, approved_at=None)
        monkeypatch.setattr(repository, "load_for_export", lambda _: record)
    monkeypatch.setattr(word, "render_idea_paper_docx", lambda *args, **kwargs: pytest.fail("Unsafe Word rendering"))
    before = repository.database_path.read_bytes()
    with pytest.raises((ExportNotApproved, ValueError)):
        export_approved_idea_paper_word(repository, project.project_id)
    assert repository.database_path.read_bytes() == before


@pytest.mark.parametrize("language", ["fi", "en"])
def test_long_unicode_text_missing_optional_fields_and_plain_markup_are_editable_and_commentable(tmp_path, monkeypatch, language):
    idea, draft = ProjectIdea.model_validate(CASES[2]["idea"]), ApplicationDraft.model_validate(CASES[2]["draft"])
    idea.partners = idea.funding_context = None
    draft.partner_roles, draft.assumptions, draft.open_questions = [], [], []
    markup = '<script>plain fictional text</script> & [link](https://example.invalid) Ääkköset åäö'
    draft.work_packages[0].description = (markup + " ") * 15 + "WORK_PACKAGE_END"
    draft.proposed_indicators[0].measurement_method = ("Synthetic long observation method. " * 250) + "METHOD_END"
    before = idea.model_dump_json(), draft.model_dump_json()
    monkeypatch.setattr(sqlite3, "connect", lambda *args, **kwargs: pytest.fail("Pure renderer opened SQLite"))
    package = word.render_idea_paper_docx(idea.title, idea, draft, approved_at=APPROVED_AT, language=language)
    text = texts(package)
    assert markup in text and "WORK_PACKAGE_END" in text and "METHOD_END" in text
    assert ("Ei kirjattu; vahvistettava." if language == "fi" else "Not recorded; requires confirmation.") in text
    document = Document(BytesIO(package))
    document.paragraphs[0].text = "Manually edited fictional title"
    document.tables[0].cell(1, 0).text = "Manually revised target group"
    document.add_comment(document.paragraphs[0].runs[0], text="Fictional colleague comment", author="Fictional reviewer", initials="FR")
    output = BytesIO()
    document.save(output)
    reopened = Document(BytesIO(output.getvalue()))
    assert reopened.paragraphs[0].text == "Manually edited fictional title"
    assert reopened.tables[0].cell(1, 0).text == "Manually revised target group"
    assert next(iter(reopened.comments)).text == "Fictional colleague comment"
    assert before == (idea.model_dump_json(), draft.model_dump_json())


@pytest.mark.parametrize("approval", [None, "", "  "])
def test_word_requires_recorded_approval_timestamp(approval):
    with pytest.raises(ValueError, match="approval timestamp"):
        word.render_idea_paper_docx("Fictional title", CASES[0]["idea"], CASES[0]["draft"], approved_at=approval)


def test_word_rejects_unknown_export_language_before_reading_database():
    class UnexpectedRepository:
        def load_for_export(self, _):
            pytest.fail("Unknown export language read the database")
    with pytest.raises(ValueError, match="language"):
        export_approved_idea_paper_word(UnexpectedRepository(), "fictional", language="invalid")



@pytest.mark.parametrize("language", ["en", "fi"])
@pytest.mark.parametrize("oversized", [False, True])
def test_original_source_table_keeps_short_appendix_together_and_allows_oversized_text(language, oversized):
    case = CASES[0]
    idea = ProjectIdea.model_validate(case["idea"])
    if oversized:
        idea.development_need = "Fictional audit detail. " * 180 + "SOURCE_END"
    draft = ApplicationDraft.model_validate(case["draft"])
    doc = Document(BytesIO(word.render_idea_paper_docx(idea.title, idea, draft, approved_at=APPROVED_AT, language=language)))
    rows = doc.tables[-1].rows
    assert rows[0]._tr.find(".//" + W + "tblHeader") is not None
    assert len(rows) == 8
    assert doc.paragraphs[-1].paragraph_format.keep_with_next
    assert [row.cells[0].paragraphs[0].paragraph_format.keep_with_next for row in rows[1:]] == [
        not oversized, not oversized, not oversized, not oversized, not oversized, not oversized, False,
    ]
    assert rows[2].cells[1].text == idea.development_need
    assert (rows[2]._tr.find(".//" + W + "cantSplit") is None) == oversized

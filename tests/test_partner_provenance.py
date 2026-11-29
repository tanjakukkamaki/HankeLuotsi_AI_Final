"""Fictional FI/EN partner provenance, rollback, legacy approval and export controls."""

from copy import deepcopy
from datetime import date
from io import BytesIO
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from zipfile import ZipFile
from xml.etree import ElementTree as ET

import pytest
from reportlab.platypus import Paragraph
from streamlit.testing.v1 import AppTest

from hankeluotsi.draft_checks import check_draft_consistency
from hankeluotsi.draft_exporter import (
    _text, export_approved_markdown, export_approved_idea_paper_pdf, export_approved_idea_paper_word,
)
from hankeluotsi.draft_schemas import ApplicationDraft, ReviewReport
from hankeluotsi.draft_workflow import WorkflowError, WorkflowService, draft_input, review_input
from hankeluotsi.i18n import localize
from hankeluotsi.partner_provenance import (
    PARTNER_NOTICE, SOURCE_NOTE, check_partner_provenance, partner_status_label,
)
from hankeluotsi.repository import ApprovedProjectLocked, ProjectRepository, ProjectState
from hankeluotsi.schemas import ConceptPaper, ProjectIdea

ROOT = Path(__file__).resolve().parents[1]
CASES = json.loads((ROOT / "tests/fixtures/planning_quality_cases_v1.json").read_text(encoding="utf-8"))["cases"]


def source(language, status="proposed"):
    case = deepcopy(next(c for c in CASES if c["language"] == language))
    names = (["Fiktiivinen Lapin yliopisto", "Fiktiivinen ammattikorkeakoulu"] if language == "fi" else
        ["Fictional Lapland University", "Fictional Applied Sciences College"])
    case["idea"]["partners"] = names
    role = "Työpajan vahvistettu järjestäjä" if language == "fi" else "Confirmed workshop organiser"
    case["draft"]["partner_roles"] = [{"partner": name, "role": role, "status": status} for name in names]
    case["draft"]["activities"][0]["description"] = ("Työpajan järjestävät " if language == "fi" else "The workshop is organised by ") + " / ".join(names)
    return case


def review_for(draft):
    activity = draft.activities[0]
    return ReviewReport(strengths=["Fictional linked plan."], findings=[dict(reference=activity.id,
        evidence_quote=activity.description, observation="Named partners require confirmation.",
        suggestion="Confirm proposed responsibilities and resources.", severity="question")],
        missing_information=["Partner commitments."], overall_assessment="Fictional draft needs human review.",
        uncertainties=["Partner information is not independently verified."])


def reviewed(repo, case):
    project = repo.create_project(case["idea"], operation_id="idea")
    repo.save_concept(project.project_id, case["concept"], operation_id="concept")
    draft = ApplicationDraft.model_validate(case["draft"])
    findings = [f.to_dict() for f in check_draft_consistency(draft)]
    assert not findings
    repo.save_draft(project.project_id, draft, model_type=ApplicationDraft, operation_id="draft")
    return repo.save_review(project.project_id, review_for(draft), model_type=ReviewReport,
        deterministic_findings=findings, operation_id="review")


@pytest.mark.parametrize("language", ["fi", "en"])
@pytest.mark.parametrize("status", ["provided", "proposed", "unknown"])
def test_structured_provenance_flags_definite_narrative_even_with_proposed_status(language, status):
    case = source(language, status)
    idea, draft = ProjectIdea.model_validate(case["idea"]), ApplicationDraft.model_validate(case["draft"])
    before = idea.model_dump_json(), draft.model_dump_json()
    for wording in (draft.activities[0].description, "zqxv neutral text without commitment keywords"):
        candidate = draft.model_copy(deep=True)
        candidate.activities[0].description = wording
        findings = check_partner_provenance(idea, candidate)
        assert [f.code for f in findings] == ["PARTNER_COMMITMENTS_UNCONFIRMED"]
        assert findings[0].message == PARTNER_NOTICE and findings[0].severity.value == "warning"
        assert check_draft_consistency(candidate) == []  # provenance is separate from structural validity
    assert (idea.model_dump_json(), draft.model_dump_json()) == before


@pytest.mark.parametrize("names,roles,expected", [(True, False, True), (False, True, True), (False, False, False)])
def test_confirmation_depends_on_structured_source_not_name_or_keyword_matching(names, roles, expected):
    case = source("en")
    if not names: case["idea"]["partners"] = None
    if not roles: case["draft"]["partner_roles"] = []
    assert bool(check_partner_provenance(ProjectIdea.model_validate(case["idea"]), ApplicationDraft.model_validate(case["draft"]))) is expected


@pytest.mark.parametrize("language", ["fi", "en"])
def test_generation_and_review_packets_do_not_treat_user_fields_or_partner_names_as_verification(language):
    case = source(language)
    idea, draft = ProjectIdea.model_validate(case["idea"]), ApplicationDraft.model_validate(case["draft"])
    text = draft_input(idea, ConceptPaper.model_validate(case["concept"]), language, reference_date=date(2026, 11, 15))
    assert "draft_workflow_v5" in text and "Use only proposed or unknown" in text
    assert "throughout summaries" in text
    text, _ = review_input(idea, draft, language, reference_date=date(2026, 11, 15))
    packet = json.loads(text.split("\nSOURCE_PACKET:\n")[1])
    assert "review_workflow_v6" in text
    assert packet["original_idea"] == case["idea"]
    assert packet["source_provenance"]["user_input"] == "user_supplied_not_independently_verified"
    assert packet["source_provenance"]["partners"] == "potential_names_only"
    assert packet["source_provenance"]["partner_role_confirmation_recorded"] is False
    assert packet["partner_confirmation_findings"][0]["code"] == "PARTNER_COMMITMENTS_UNCONFIRMED"
    assert packet["deterministic_findings"] == []


@pytest.mark.parametrize("language", ["fi", "en"])
@pytest.mark.parametrize("known_name", [True, False])
def test_unsupported_provided_role_rejected_without_losing_last_reviewed_draft(tmp_path, language, known_name):
    case = source(language)
    repo = ProjectRepository(tmp_path / "rollback.sqlite3")
    before = reviewed(repo, case)
    raw = repo.database_path.read_bytes()
    generated = ApplicationDraft.model_validate(case["draft"])
    generated.partner_roles[0].status = "provided"
    if not known_name: generated.partner_roles[0].partner = "Another fictional organisation"
    client = Mock()
    client.generate.return_value = SimpleNamespace(data=generated, finish_reason="stop", model="fictional-qwen",
        prompt_version="draft_workflow_v4", incomplete_output=False)
    workflow = WorkflowService(repo, lambda provider, consent: client)
    with pytest.raises(WorkflowError, match="only potential partner names" if known_name else "unknown partner"):
        workflow.generate_draft(before.project_id, language=language, operation_id="blocked")
    client.generate.assert_called_once()
    assert client.generate.call_args.kwargs["max_attempts"] == 1
    assert repo.load_project(before.project_id) == before and repo.database_path.read_bytes() == raw


@pytest.mark.parametrize("language", ["fi", "en"])
@pytest.mark.parametrize("status", ["proposed", "unknown"])
def test_useful_suggestions_are_saved_as_proposals_and_existing_invalidation_still_works(tmp_path, language, status):
    case = source(language, status)
    repo = ProjectRepository(tmp_path / "suggestion.sqlite3")
    before = reviewed(repo, case)
    client = Mock()
    client.generate.return_value = SimpleNamespace(data=case["draft"], finish_reason="stop", model="fictional-qwen",
        prompt_version="draft_workflow_v4", incomplete_output=False)
    saved = WorkflowService(repo, lambda provider, consent: client).generate_draft(before.project_id,
        language=language, operation_id="replacement", expected_source=repo.source_fingerprint(before.project_id))
    assert saved.project_id == before.project_id and saved.state == ProjectState.DRAFT_READY
    assert saved.review is None and saved.approved_at is None
    assert all(role["status"] == status for role in saved.draft["partner_roles"])
    assert saved.draft["activities"] == case["draft"]["activities"]  # no silent prose rewriting
    assert check_partner_provenance(saved.idea, ApplicationDraft.model_validate(saved.draft))


@pytest.mark.parametrize("language", ["fi", "en"])
@pytest.mark.parametrize("legacy_status", ["provided", "proposed", "unknown"])
def test_legacy_approved_snapshots_keep_all_exports_with_visible_caveats_without_mutation(tmp_path, monkeypatch, language, legacy_status):
    case = source(language, legacy_status)
    repo = ProjectRepository(tmp_path / "legacy.sqlite3")
    project = reviewed(repo, case)
    workflow = WorkflowService(repo)
    approved = workflow.approve(project.project_id, operation_id="approval", expected_source=repo.source_fingerprint(project.project_id))
    before = repo.database_path.read_bytes()
    paragraph_texts = []
    original = Paragraph.drawOn
    def trace(paragraph, *args, **kwargs):
        paragraph_texts.append(paragraph.getPlainText())
        return original(paragraph, *args, **kwargs)
    monkeypatch.setattr(Paragraph, "drawOn", trace)
    with patch("hankeluotsi.draft_workflow.StageClient") as model:
        markdown = export_approved_markdown(repo, project.project_id, language=language)
        pdf = export_approved_idea_paper_pdf(repo, project.project_id, language=language)
        word = export_approved_idea_paper_word(repo, project.project_id, language=language)
        model.assert_not_called()
    warning = localize(PARTNER_NOTICE, language)
    assert _text(warning) in markdown and pdf.startswith(b"%PDF")
    assert warning in paragraph_texts
    assert paragraph_texts.index(warning) < paragraph_texts.index(case["draft"]["project_summary"])
    with ZipFile(BytesIO(word)) as package:
        values = [x.text or "" for x in ET.fromstring(package.read("word/document.xml")).iter("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}t")]
    assert warning in values and values.index(warning) < values.index(case["draft"]["project_summary"])
    assert partner_status_label(legacy_status, language) in values
    assert repo.load_project(project.project_id) == approved and repo.database_path.read_bytes() == before
    assert all(role["status"] == legacy_status for role in approved.draft["partner_roles"])
    with pytest.raises(ApprovedProjectLocked):
        workflow.generate_draft(project.project_id, operation_id="cannot-change-approved")


@pytest.mark.parametrize("language", ["fi", "en"])
def test_ui_shows_partner_warning_before_approval_and_preserves_record(tmp_path, monkeypatch, language):
    case = source(language, "provided")  # legacy row remains readable with explicit caution
    repo = ProjectRepository(tmp_path / "ui.sqlite3")
    project = reviewed(repo, case)
    monkeypatch.setenv("HANKELUOTSI_DB_PATH", str(repo.database_path))
    with patch("hankeluotsi.draft_workflow.StageClient.generate") as model:
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=10).run()
        app.selectbox(key="ui_language").select(language).run()
        app.selectbox(key="open_project_id" + ("_fi" if language == "fi" else "")).select(project.project_id).run()
        assert not app.exception
        assert any(x.value == localize(PARTNER_NOTICE, language) for x in app.tabs[3].warning)
        assert any(x.value == localize(SOURCE_NOTE, language) for x in app.caption)
        assert any(partner_status_label("provided", language) in x.value for x in app.tabs[3].text)
        texts = [x.value for x in app.tabs[3].text]
        status = localize("Status", language) + ": " + partner_status_label("provided", language)
        role = localize("Recorded role text", language) + ": " + case["draft"]["partner_roles"][0]["role"]
        assert texts.index(status) < texts.index(role)
        assert app.button(key="workflow-" + project.project_id + "-approve").disabled
        assert repo.load_project(project.project_id) == project
        model.assert_not_called()

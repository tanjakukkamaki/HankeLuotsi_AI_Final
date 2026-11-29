"""First-time journey, review overview and safe actions on fictional temporary data."""

import json
from datetime import date
from pathlib import Path
from unittest.mock import patch

import pytest
from streamlit.testing.v1 import AppTest

from hankeluotsi.draft_schemas import ApplicationDraft, ReviewReport
from hankeluotsi.draft_ui import review_priorities
from hankeluotsi.i18n import APPROVAL_SCOPE, localize
from hankeluotsi.repository import ProjectRepository, ProjectState
from hankeluotsi.workflow_navigation import stage_statuses

ROOT = Path(__file__).resolve().parents[1]


def fixture(name):
    return json.loads((ROOT / "tests/fixtures" / name).read_text(encoding="utf-8"))


def saved(repo, state, *, review=None, broken=False):
    project = repo.create_project(fixture("project_idea.json"), operation_id="idea")
    if state == "created":
        return project
    repo.save_concept(project.project_id, fixture("concept_paper.json"), operation_id="concept")
    if state == "concept_ready":
        return repo.load_project(project.project_id)
    draft = fixture("application_draft.json")
    if broken:
        draft["activities"][0]["objective_ids"] = ["O99"]
        draft["timeline"][0]["period"] = "January to June 2025 (fictional outdated test timeline)"
    repo.save_draft(project.project_id, draft, model_type=ApplicationDraft, operation_id="draft")
    if state != "draft_ready":
        repo.save_review(project.project_id, review or fixture("review_report.json"), model_type=ReviewReport,
            deterministic_findings=[], operation_id="review")
    if state == "approved":
        repo.approve_project(project.project_id, operation_id="approve")
    return repo.load_project(project.project_id)


def open_app(monkeypatch, repo, project, language):
    monkeypatch.setenv("HANKELUOTSI_DB_PATH", str(repo.database_path))
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=10).run()
    app.selectbox(key="ui_language").select(language).run()
    app.selectbox(key="document_language").select(language).run()
    if project:
        app.selectbox(key="open_project_id" + ("_fi" if language == "fi" else "")).select(project.project_id).run()
        assert any(option.startswith(project.project_id[:8] + " · ") for option in app.selectbox(
            key="open_project_id" + ("_fi" if language == "fi" else "")).options)
    assert not app.exception
    return app


@pytest.mark.parametrize("language", ["fi", "en"])
@pytest.mark.parametrize("state, final_status, primary", [
    (None, "Not started", "draft-open-idea"),
    ("created", "Waiting for concept", "draft-open-idea"),
    ("concept_ready", "Next: generate draft", "-draft"),
    ("draft_ready", "Next: review draft", "-review"),
    ("reviewed", "Awaiting human approval", "-approve"),
    ("approved", "Approved · downloads ready", "-idea-paper-word"),
])
def test_progress_and_one_primary_draft_action_without_generation(tmp_path, monkeypatch, language, state, final_status, primary):
    repo = ProjectRepository(tmp_path / "ux.sqlite3")
    project = saved(repo, state) if state else None
    before = repo.list_projects()
    with patch("hankeluotsi.llm_client.LLMClient.generate") as model:
        app = open_app(monkeypatch, repo, project, language)
        assert len(app.tabs) == 4
        assert app.tabs[3].label.split("\n")[-1] == localize(final_status, language)
        panel = app.tabs[3]
        buttons = [b for b in panel.button if b.proto.type == "primary"]
        downloads = [b for b in panel.get("download_button") if b.proto.type == "primary"]
        assert len(buttons) + len(downloads) == 1
        assert (buttons + downloads)[0].key == ("workflow-" + project.project_id + primary if primary.startswith("-") else primary)
        if state == "reviewed":
            advanced = next(x for x in panel.expander if x.label == localize("Advanced options", language))
            assert not advanced.proto.expanded
            assert advanced.button(key="workflow-" + project.project_id + "-review").label == localize("Replace AI review", language)
            assert not any(b.label == localize("Review draft", language) for b in panel.button)
            assert any(x.value == localize("AI review completed", language) for x in panel.success)
        if state == "approved":
            assert {b.label for b in panel.get("download_button")} == {localize(label, language) for label in ("Download Word", "Download PDF", "Download Markdown")}
        else:
            assert not panel.get("download_button")
        assert repo.list_projects() == before
        model.assert_not_called()


@pytest.mark.parametrize("language", ["fi", "en"])
def test_forward_navigation_keeps_saved_source(tmp_path, monkeypatch, language):
    repo = ProjectRepository(tmp_path / "next.sqlite3")
    project = saved(repo, "concept_ready")
    app = open_app(monkeypatch, repo, project, language)
    # A browser retains unsent form values locally. AppTest 1.66+ does not
    # simulate that pending state; tests/manual/smoke_browser.py checks it
    # across the same forward stages without re-entering the value.
    with patch("hankeluotsi.llm_client.LLMClient.generate") as model:
        for key, stage, index in (("idea-view-concept", "concept", 1), ("concept-next", "explore", 2), ("explore-next", "draft", 3)):
            app.button(key=key).click().run()
            assert not app.exception and app.session_state["workflow_stage"] == stage
            assert app.get("tab_container")[0].proto.tab_container.default_tab_index == index
            assert len([b for b in app.tabs[index].button if b.proto.type == "primary"]) == 1
            assert repo.load_project(project.project_id) == project
        model.assert_not_called()
    assert len(repo.list_projects()) == 1


def test_review_priority_order_is_bounded_stable_and_preserves_original():
    review = ReviewReport.model_validate(fixture("review_report.json"))
    base = review.findings[0]
    review = review.model_copy(update={"findings": [base.model_copy(update={"severity": severity, "observation": str(index)})
        for index, severity in enumerate(("minor", "major", "question", "major", "major", "major"))]})
    original = review.model_dump_json()
    assert [f.observation for f in review_priorities(review)] == ["1", "3", "4"]
    assert review.model_dump_json() == original and len(review.findings) == 6


@pytest.mark.parametrize("language", ["fi", "en"])
@pytest.mark.parametrize("major_count", [1, 5])
def test_material_findings_are_open_for_inspection_before_approval(tmp_path, monkeypatch, language, major_count):
    report = ReviewReport.model_validate(fixture("review_report.json"))
    base = report.findings[0]
    report = report.model_copy(update={"findings": [base.model_copy(update={"severity": "major", "observation": "Fictional critical observation " + str(i),
        "suggestion": "Fictional next step " + str(i)}) for i in range(major_count)]})
    repo = ProjectRepository(tmp_path / "major.sqlite3")
    project = saved(repo, "reviewed", review=report)
    before = repo.database_path.read_bytes()
    app = open_app(monkeypatch, repo, project, language)
    details = next(x for x in app.tabs[3].expander if x.label == localize("View all AI review findings and evidence", language))
    assert details.proto.expanded
    assert all(any(x.value == finding.observation for x in details.text) for finding in report.findings)
    assert all(any(x.value == finding.evidence_quote for x in details.text) for finding in report.findings)
    assert set(report.missing_information + report.uncertainties) <= {x.value for x in details.text}
    panel = app.tabs[3]
    assert any(x.value == localize(APPROVAL_SCOPE, language) for x in panel.info)
    assert any(x.value == localize("Before approving, review the checks and open the full AI review for all findings, missing information and uncertainties.", language)
               for x in panel.caption)
    confirmation = next(x for x in panel.checkbox if "-approve-consent-" in str(x.key))
    assert confirmation.label == localize("I reviewed this draft, the findings and uncertainties. I approve the planning draft for export.", language)
    assert not confirmation.value
    approve = panel.button(key="workflow-" + project.project_id + "-approve")
    assert approve.label == localize("Approve draft for export", language) and approve.disabled
    assert any(x.value == localize("Human confirmation required. AI suggestions have not changed the saved draft.", language) for x in app.info)
    for heading in ("Main strengths", "Highest-priority AI observations", "Recommended next steps"):
        assert any(x.value == "#### " + localize(heading, language) for x in app.markdown)
    assert repo.database_path.read_bytes() == before
    assert repo.load_project(project.project_id) == project


@pytest.mark.parametrize("language", ["fi", "en"])
def test_structural_errors_remain_visible_and_block_approval_despite_review(tmp_path, monkeypatch, language):
    repo = ProjectRepository(tmp_path / "errors.sqlite3")
    project = saved(repo, "reviewed", broken=True)
    with patch("hankeluotsi.draft_ui.date") as reference_date:
        reference_date.today.return_value = date(2026, 11, 15)
        app = open_app(monkeypatch, repo, project, language)
    prefix = "workflow-" + project.project_id
    assert app.button(key=prefix + "-approve").disabled
    details = next(x for x in app.expander if x.label == localize("Structural check details", language))
    assert details.proto.expanded and details.error
    assert any("UNRESOLVED_OBJECTIVE_REFERENCE" in x.value for x in details.error)
    assert any(x.label == localize("Planning observations (advisory)", language) for x in app.expander)
    assert any(x.value == localize("AI review completed", language) for x in app.success)
    assert repo.load_project(project.project_id).state == ProjectState.REVIEWED


def test_concept_check_status_does_not_claim_quality_or_completed_funding_research(tmp_path):
    repo = ProjectRepository(tmp_path / "concept-check.sqlite3")
    project = saved(repo, "concept_ready")
    assert stage_statuses(project)[2] == "Concept checks complete"
    changed = project.concept.model_copy(update={"expected_results": [
        project.concept.expected_results[0].model_copy(update={"activity_ids": ["A99"]})]})
    project = repo.save_concept(project.project_id, changed, operation_id="broken-concept")
    assert stage_statuses(project)[2] == "Checks need attention"


@pytest.mark.parametrize("language", ["fi", "en"])
def test_empty_ai_findings_still_show_missing_information_and_require_human_confirmation(tmp_path, monkeypatch, language):
    report = fixture("review_report.json")
    report["findings"] = []
    repo = ProjectRepository(tmp_path / "empty-review.sqlite3")
    project = saved(repo, "reviewed", review=report)
    app = open_app(monkeypatch, repo, project, language)
    assert any(x.value == localize("No AI findings were recorded. Missing information and uncertainties still need human review.", language) for x in app.text)
    assert any(x.value == report["missing_information"][0] for x in app.text)
    assert any(x.value == report["uncertainties"][0] for x in app.text)
    assert app.button(key="workflow-" + project.project_id + "-approve").disabled
    assert repo.load_project(project.project_id) == project

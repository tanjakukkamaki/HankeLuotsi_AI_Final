"""All destructive cases use new temporary fictional SQLite databases only."""

import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from streamlit.testing.v1 import AppTest

from hankeluotsi.draft_schemas import ApplicationDraft, ReviewReport
from hankeluotsi.draft_workflow import WorkflowBusyError, WorkflowService, project_operation_guard
from hankeluotsi.i18n import localize
from hankeluotsi.repository import (
    DeletionConfirmationRequired, ProjectNotFound, ProjectRepository, ProjectState, StaleProjectError,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIRM = "I confirm deletion of the project with the title and full ID shown above."
APPROVED_CONFIRM = "I also confirm permanently deleting this approved project and its approval record."


def fixture(name):
    return json.loads((ROOT / "tests/fixtures" / name).read_text(encoding="utf-8"))


@pytest.fixture
def records(tmp_path):
    repo = ProjectRepository(tmp_path / "fictional-deletion.sqlite3")
    idea = fixture("project_idea.json")
    idea["title"] = "LuovaAI — same fictional title"
    first = repo.create_project(idea, operation_id="create-first")
    second = repo.create_project(idea, operation_id="create-second")
    return repo, first, second


def approve(repo, project):
    repo.save_concept(project.project_id, fixture("concept_paper.json"), operation_id="approved-concept")
    repo.save_draft(project.project_id, fixture("application_draft.json"), model_type=ApplicationDraft,
        operation_id="approved-draft")
    repo.save_review(project.project_id, fixture("review_report.json"), model_type=ReviewReport,
        deterministic_findings=[], operation_id="approved-review")
    return repo.approve_project(project.project_id, operation_id="approved-approval")


def integrity(repo):
    with repo._connection() as connection:
        assert connection.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        assert connection.execute("PRAGMA foreign_key_check").fetchall() == []
        return [tuple(row) for row in connection.execute("SELECT * FROM operations ORDER BY operation_id")]


@pytest.mark.parametrize("approved", [False, True])
def test_delete_exact_id_and_associated_records_keeps_duplicate_and_files(records, approved, tmp_path):
    repo, first, other = records
    if approved:
        first = approve(repo, first)
    other_operations = [row for row in integrity(repo) if row[1] == other.project_id]
    export = tmp_path / "previously-downloaded.md"
    export.write_text("Fictional exported copy", encoding="utf-8")
    deleted = WorkflowService(repo).delete_project(first.project_id,
        expected_source=repo.source_fingerprint(first.project_id), confirmed=True, approved_confirmed=approved)
    assert deleted == first
    with pytest.raises(ProjectNotFound):
        repo.load_project(first.project_id)
    assert repo.list_projects() == [other]
    assert repo.load_project(other.project_id) == other
    assert integrity(repo) == other_operations
    assert export.read_text(encoding="utf-8") == "Fictional exported copy"
    # Repeating the same ID must not delete the remaining same-name project.
    with pytest.raises(ProjectNotFound):
        WorkflowService(repo).delete_project(first.project_id, expected_source="old", confirmed=True, approved_confirmed=True)
    assert repo.list_projects() == [other]


@pytest.mark.parametrize("confirmation", [False, None, "yes", 1])
def test_explicit_boolean_confirmation_is_required(records, confirmation):
    repo, first, other = records
    before = repo.database_path.read_bytes()
    with pytest.raises(DeletionConfirmationRequired):
        repo.delete_project(first.project_id, expected_source=repo.source_fingerprint(first.project_id),
            confirmed=confirmation, approved_confirmed=True)
    assert repo.database_path.read_bytes() == before
    assert {p.project_id for p in repo.list_projects()} == {first.project_id, other.project_id}
    integrity(repo)


@pytest.mark.parametrize("confirmation", [False, None, "yes", 1])
def test_approved_project_needs_a_second_explicit_boolean(records, confirmation):
    repo, first, other = records
    first = approve(repo, first)
    before = repo.database_path.read_bytes()
    with pytest.raises(DeletionConfirmationRequired):
        WorkflowService(repo).delete_project(first.project_id, expected_source=repo.source_fingerprint(first.project_id),
            confirmed=True, approved_confirmed=confirmation)
    assert repo.database_path.read_bytes() == before
    assert repo.load_project(first.project_id) == first and repo.load_project(other.project_id) == other
    integrity(repo)


@pytest.mark.parametrize("change", ["idea", "approval"])
def test_stale_confirmation_cannot_delete_a_changed_or_newly_approved_project(records, change):
    repo, first, other = records
    source = repo.source_fingerprint(first.project_id)
    if change == "approval":
        newer = approve(repo, first)
    else:
        newer = repo.save_idea(first.project_id, first.idea.model_copy(update={"title": "A revised title"}),
            operation_id="changed-source")
    with pytest.raises(StaleProjectError):
        WorkflowService(repo).delete_project(first.project_id, expected_source=source, confirmed=True)
    assert repo.load_project(first.project_id) == newer and repo.load_project(other.project_id) == other
    integrity(repo)


def test_missing_snapshot_and_sql_like_id_do_not_delete_anything(records):
    repo, first, other = records
    with pytest.raises(StaleProjectError):
        repo.delete_project(first.project_id, expected_source="", confirmed=True)
    with pytest.raises(ProjectNotFound):
        repo.delete_project("' OR 1=1 --", expected_source="not-a-snapshot", confirmed=True, approved_confirmed=True)
    assert {p.project_id for p in repo.list_projects()} == {first.project_id, other.project_id}
    integrity(repo)


def test_failure_after_child_deletion_rolls_back_the_entire_transaction(records):
    repo, first, other = records
    before_operations = integrity(repo)
    with repo._transaction() as connection:
        connection.execute("CREATE TRIGGER block_test_delete BEFORE DELETE ON projects "
            "BEGIN SELECT RAISE(ABORT, 'offline injected failure'); END")
    with pytest.raises(sqlite3.IntegrityError):
        repo.delete_project(first.project_id, expected_source=repo.source_fingerprint(first.project_id), confirmed=True)
    assert repo.load_project(first.project_id) == first and repo.load_project(other.project_id) == other
    assert integrity(repo) == before_operations


def test_generation_lock_prevents_deletion_of_that_project_only(records):
    repo, first, other = records
    workflow = WorkflowService(repo, concept_client_factory=Mock(side_effect=AssertionError("No model client")))
    with project_operation_guard(repo, first.project_id):
        with pytest.raises(WorkflowBusyError):
            workflow.delete_project(first.project_id, expected_source=repo.source_fingerprint(first.project_id), confirmed=True)
        workflow.delete_project(other.project_id, expected_source=repo.source_fingerprint(other.project_id), confirmed=True)
    assert repo.list_projects() == [first]
    integrity(repo)


def open_saved(monkeypatch, repo, project_id, language):
    monkeypatch.setenv("HANKELUOTSI_DB_PATH", str(repo.database_path))
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=10).run()
    app.selectbox(key="ui_language").select(language).run()
    selector = "open_project_id" + ("_fi" if language == "fi" else "")
    app.selectbox(key=selector).select(project_id).run()
    assert not app.exception
    return app, selector


def checkbox(app, label, language):
    return next(item for item in app.checkbox if item.label == localize(label, language))


@pytest.mark.parametrize("language", ["en", "fi"])
@pytest.mark.parametrize("approved", [False, True])
def test_ui_details_cancellation_double_confirmation_deletion_and_session_cleanup(records, monkeypatch, language, approved):
    repo, first, other = records
    if approved:
        first = approve(repo, first)
    tr = lambda value: localize(value, language)
    with patch("hankeluotsi.llm_client.LLMClient.generate") as model:
        app, selector = open_saved(monkeypatch, repo, first.project_id, language)
        assert any(item.label == tr("Delete project") for item in app.expander)
        assert any(item.value == tr("Project title") + ": " + first.idea.title for item in app.text)
        assert any(item.value == tr("Project ID") + ": " + first.project_id for item in app.text)
        assert any(item.value == tr("Approval status") + ": " + tr("approved" if approved else "Not approved") for item in app.text)
        submit = "project-delete-submit-" + first.project_id
        assert app.button(key=submit).disabled
        app.run()  # Merely rendering or refreshing must never delete a record.
        assert len(repo.list_projects()) == 2
        checkbox(app, CONFIRM, language).check().run()
        if approved:
            assert app.button(key=submit).disabled
            assert any("approved" in value.value.lower() or "hyväksytty" in value.value.lower() for value in app.warning)
            checkbox(app, APPROVED_CONFIRM, language).check().run()
        assert not app.button(key=submit).disabled
        next(b for b in app.button if b.label == tr("Cancel deletion")).click().run()
        assert repo.load_project(first.project_id) == first
        assert not checkbox(app, CONFIRM, language).value and app.button(key=submit).disabled
        if approved:
            assert not checkbox(app, APPROVED_CONFIRM, language).value
        assert any(item.value == tr("Deletion cancelled. No project was deleted.") for item in app.info)
        checkbox(app, CONFIRM, language).check().run()
        if approved:
            checkbox(app, APPROVED_CONFIRM, language).check().run()
        app.session_state["workflow-" + first.project_id + "-sentinel"] = "discard selected only"
        app.session_state["workflow-" + other.project_id + "-sentinel"] = "keep other"
        app.session_state["saved-concept-operation-" + first.project_id + "-sentinel"] = "old operation"
        app.session_state["live_funding_result"] = (first.project_id, "source", [], "time")
        app.session_state["funding_research_result"] = (first.project_id, "source", [])
        app.button(key=submit).click().run()
        assert not app.exception and repo.list_projects() == [other]
        assert app.selectbox(key=selector).value is None
        assert app.session_state["pr5_selected_project_id"] is None
        assert "workflow-" + first.project_id + "-sentinel" not in app.session_state
        assert "saved-concept-operation-" + first.project_id + "-sentinel" not in app.session_state
        assert app.session_state["workflow-" + other.project_id + "-sentinel"] == "keep other"
        assert "live_funding_result" not in app.session_state and "funding_research_result" not in app.session_state
        assert any(value.value == tr("Project deleted.") for value in app.success)
        assert first.project_id not in app.selectbox(key=selector).options
        app.run()
        assert repo.list_projects() == [other] and model.call_count == 0
    integrity(repo)


def test_selection_and_language_changes_never_transfer_confirmation(records, monkeypatch):
    repo, first, other = records
    app, _ = open_saved(monkeypatch, repo, first.project_id, "en")
    checkbox(app, CONFIRM, "en").check().run()
    app.selectbox(key="open_project_id").select(other.project_id).run()
    assert not checkbox(app, CONFIRM, "en").value
    assert len(repo.list_projects()) == 2
    app.selectbox(key="open_project_id").select(first.project_id).run()
    assert not checkbox(app, CONFIRM, "en").value
    checkbox(app, CONFIRM, "en").check().run()
    app.selectbox(key="ui_language").select("fi").run()
    assert not checkbox(app, CONFIRM, "fi").value
    assert app.button(key="project-delete-submit-" + first.project_id).disabled
    assert {p.project_id for p in repo.list_projects()} == {first.project_id, other.project_id}


def test_ui_failed_delete_preserves_project_and_requires_fresh_confirmation(records, monkeypatch):
    repo, first, other = records
    app, selector = open_saved(monkeypatch, repo, first.project_id, "fi")
    checkbox(app, CONFIRM, "fi").check().run()
    with patch("hankeluotsi.draft_workflow.WorkflowService.delete_project", side_effect=RuntimeError("private diagnostic details")):
        app.button(key="project-delete-submit-" + first.project_id).click().run()
    assert not app.exception and repo.load_project(first.project_id) == first
    assert app.selectbox(key=selector).value == first.project_id
    assert not checkbox(app, CONFIRM, "fi").value
    assert app.button(key="project-delete-submit-" + first.project_id).disabled
    assert any(value.value == localize("Project could not be deleted. Refresh the saved-project list and review the project before trying again.", "fi") for value in app.error)
    assert all("private diagnostic details" not in value.value for value in app.error)
    assert repo.load_project(other.project_id) == other


def test_project_removed_by_another_session_is_cleared_on_refresh(records, monkeypatch):
    repo, first, other = records
    app, selector = open_saved(monkeypatch, repo, first.project_id, "en")
    app.session_state["workflow-" + first.project_id + "-sentinel"] = "old"
    # This repository contains only disposable test records.
    repo.delete_project(first.project_id, expected_source=repo.source_fingerprint(first.project_id), confirmed=True)
    app.run()
    assert not app.exception and app.selectbox(key=selector).value is None
    assert "workflow-" + first.project_id + "-sentinel" not in app.session_state
    assert repo.list_projects() == [other]


def test_new_idea_generation_also_holds_the_deletion_lock(records, monkeypatch):
    repo, first, other = records
    monkeypatch.setenv("HANKELUOTSI_DB_PATH", str(repo.database_path))
    attempted = []

    def generate(*args, **kwargs):
        current = next(p for p in repo.list_projects() if p.idea.title == "A new guarded fictional idea")
        with pytest.raises(WorkflowBusyError):
            WorkflowService(repo).delete_project(current.project_id,
                expected_source=repo.source_fingerprint(current.project_id), confirmed=True)
        attempted.append(current.project_id)
        return SimpleNamespace(data=fixture("concept_paper.json"), model="fictional-qwen",
            prompt_version="concept_v2", response_time_seconds=0.01)

    with patch("hankeluotsi.llm_client.LLMClient.generate", side_effect=generate):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=10).run()
        app.text_input(key="idea_title").set_value("A new guarded fictional idea")
        app.text_input(key="idea_geography").set_value("Fictional Finland")
        for key, value in [("idea_development_need", "Fictional skill gap"),
                ("idea_target_groups", "Fictional artists"), ("idea_expected_change", "Demonstrate one skill")]:
            app.text_area(key=key).set_value(value)
        next(b for b in app.button if str(b.key).startswith("FormSubmitter:project_idea_form-")).click().run()
    assert not app.exception and len(attempted) == 1
    assert repo.load_project(attempted[0]).state == ProjectState.CONCEPT_READY
    assert repo.load_project(first.project_id) == first and repo.load_project(other.project_id) == other
    assert len(repo.list_projects()) == 3
    integrity(repo)

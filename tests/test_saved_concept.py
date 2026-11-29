"""Offline continuation tests: one durable project, explicit attempts and no cloud calls."""

import json
from pathlib import Path
from threading import Event, Thread
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from pydantic import ValidationError
from streamlit.testing.v1 import AppTest

from hankeluotsi.draft_schemas import ApplicationDraft, ReviewReport
from hankeluotsi.draft_workflow import WorkflowBusyError, WorkflowError, WorkflowService
from hankeluotsi.i18n import localize
from hankeluotsi.prompts import concept_generation_input
from hankeluotsi.repository import ApprovedProjectLocked, InvalidTransition, ProjectRepository, ProjectState, StaleProjectError
from hankeluotsi.schemas import ConceptPaper


ROOT = Path(__file__).resolve().parents[1]


def fixture(name):
    return json.loads((ROOT / "tests/fixtures" / name).read_text(encoding="utf-8"))


def result(**overrides):
    fields = dict(data=ConceptPaper.model_validate(fixture("concept_paper.json")),
        finish_reason="stop", truncated=False, model="fictional-qwen", prompt_version="concept_v2",
        response_time_seconds=0.01)
    fields.update(overrides)
    return SimpleNamespace(**fields)


@pytest.fixture
def created(tmp_path):
    repo = ProjectRepository(tmp_path / "saved-concept.sqlite3")
    idea = fixture("project_idea.json")
    idea.update(title="LuovaAI — kuvitteellinen jatkamistesti", partners=["Fictional A", "Kuvitteellinen B"],
        funding_context=None)
    return repo, repo.create_project(idea, operation_id="create-only-once")


def service(repo, client):
    factory = Mock(return_value=client)
    return WorkflowService(repo, concept_client_factory=factory), factory


def advance(repo, project_id, state):
    if state == ProjectState.CREATED:
        return repo.load_project(project_id)
    repo.save_concept(project_id, fixture("concept_paper.json"), operation_id="advance-concept")
    if state == ProjectState.CONCEPT_READY:
        return repo.load_project(project_id)
    repo.save_draft(project_id, fixture("application_draft.json"), model_type=ApplicationDraft, operation_id="advance-draft")
    if state == ProjectState.DRAFT_READY:
        return repo.load_project(project_id)
    repo.save_review(project_id, fixture("review_report.json"), model_type=ReviewReport,
        deterministic_findings=[], operation_id="advance-review")
    if state == ProjectState.REVIEWED:
        return repo.load_project(project_id)
    return repo.approve_project(project_id, operation_id="advance-approve")


@pytest.mark.parametrize("language", ["fi", "en"])
def test_continue_uses_exact_saved_input_same_record_and_durable_replay(created, language):
    repo, before = created
    client = SimpleNamespace(generate=Mock(return_value=result()))
    workflow, factory = service(repo, client)
    with patch.object(repo, "create_project", side_effect=AssertionError("Continuation must never create a record")):
        saved = workflow.generate_saved_concept(before.project_id, language=language, operation_id="continue",
            expected_source=repo.source_fingerprint(before.project_id))
    assert saved.project_id == before.project_id and saved.idea == before.idea
    assert saved.created_at == before.created_at and saved.state == ProjectState.CONCEPT_READY
    assert len(repo.list_projects()) == 1
    client.generate.assert_called_once_with("concept", concept_generation_input(before.idea, language),
        response_model=ConceptPaper, max_attempts=1)
    assert factory.call_count == 1
    restarted = ProjectRepository(repo.database_path)
    replay, no_client = service(restarted, client)
    assert replay.generate_saved_concept(before.project_id, operation_id="continue") == saved
    assert no_client.call_count == 0 and client.generate.call_count == 1


@pytest.mark.parametrize("failure", ["timeout", "length", "invalid_schema", "incomplete"])
def test_failure_preserves_source_and_can_be_retried_after_restart(created, failure):
    repo, before = created
    bad = {"timeout": TimeoutError("offline timeout"), "length": result(finish_reason="length"),
        "invalid_schema": result(data={}), "incomplete": result(finish_reason="content_filter")}[failure]
    client = SimpleNamespace(generate=Mock(side_effect=[bad, result()]))
    workflow, _ = service(repo, client)
    raw_before = repo.database_path.read_bytes()
    with pytest.raises((TimeoutError, WorkflowError, ValidationError)):
        workflow.generate_saved_concept(before.project_id, operation_id="retry-same-operation")
    assert repo.load_project(before.project_id) == before
    assert repo.database_path.read_bytes() == raw_before
    assert not repo.operation_completed(before.project_id, "retry-same-operation", "save_concept")
    restarted = ProjectRepository(repo.database_path)
    saved = service(restarted, client)[0].generate_saved_concept(before.project_id, operation_id="retry-same-operation")
    assert saved.project_id == before.project_id and saved.idea == before.idea
    assert saved.state == ProjectState.CONCEPT_READY and len(restarted.list_projects()) == 1
    assert client.generate.call_count == 2


def test_stale_display_is_rejected_before_a_model_call(created):
    repo, before = created
    source = repo.source_fingerprint(before.project_id)
    changed = before.idea.model_copy(update={"title": "A newly saved fictional title"})
    newer = repo.save_idea(before.project_id, changed, operation_id="change-source")
    workflow, factory = service(repo, SimpleNamespace(generate=Mock(return_value=result())))
    with pytest.raises(StaleProjectError):
        workflow.generate_saved_concept(before.project_id, operation_id="stale", expected_source=source)
    assert factory.call_count == 0 and repo.load_project(before.project_id) == newer


@pytest.mark.parametrize("change", ["idea", "concept"])
def test_source_change_during_generation_cannot_be_overwritten(created, change):
    repo, before = created
    changed_record = []

    def generation(*args, **kwargs):
        if change == "idea":
            changed_record.append(repo.save_idea(before.project_id,
                before.idea.model_copy(update={"expected_change": "A new source decision"}), operation_id="concurrent-idea"))
        else:
            changed_record.append(repo.save_concept(before.project_id, fixture("concept_paper.json"),
                operation_id="concurrent-concept"))
        return result()

    workflow, _ = service(repo, SimpleNamespace(generate=Mock(side_effect=generation)))
    with pytest.raises(StaleProjectError):
        workflow.generate_saved_concept(before.project_id, operation_id="old-response")
    assert repo.load_project(before.project_id) == changed_record[0]
    assert not repo.operation_completed(before.project_id, "old-response", "save_concept")
    assert len(repo.list_projects()) == 1


@pytest.mark.parametrize("state", [ProjectState.CONCEPT_READY, ProjectState.DRAFT_READY,
    ProjectState.REVIEWED, ProjectState.APPROVED])
def test_continuation_never_regenerates_later_or_approved_stages(created, state):
    repo, project = created
    before = advance(repo, project.project_id, state)
    workflow, factory = service(repo, SimpleNamespace(generate=Mock(return_value=result())))
    with pytest.raises(ApprovedProjectLocked if state == ProjectState.APPROVED else InvalidTransition):
        workflow.generate_saved_concept(project.project_id, operation_id="not-a-created-record")
    assert factory.call_count == 0 and repo.load_project(project.project_id) == before


def test_concurrent_continuation_is_rejected_without_a_second_request(created):
    repo, project = created
    entered, release = Event(), Event()
    errors = []

    def generation(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        return result()

    client = SimpleNamespace(generate=Mock(side_effect=generation))
    first = service(repo, client)[0]

    def run():
        try:
            first.generate_saved_concept(project.project_id, operation_id="first")
        except Exception as error:
            errors.append(error)

    thread = Thread(target=run)
    thread.start()
    try:
        assert entered.wait(3)
        second, factory = service(ProjectRepository(repo.database_path), client)
        with pytest.raises(WorkflowBusyError):
            second.generate_saved_concept(project.project_id, operation_id="second")
        assert factory.call_count == 0
    finally:
        release.set()
        thread.join(5)
    assert not thread.is_alive() and not errors
    assert client.generate.call_count == 1 and len(repo.list_projects()) == 1


def test_unsupported_language_does_not_generate(created):
    repo, project = created
    workflow, factory = service(repo, SimpleNamespace(generate=Mock(return_value=result())))
    with pytest.raises(WorkflowError):
        workflow.generate_saved_concept(project.project_id, operation_id="invalid-language", language="xx")
    assert factory.call_count == 0 and repo.load_project(project.project_id) == project


def open_saved(project_id, language):
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=10).run()
    app.selectbox(key="ui_language").select(language).run()
    app.selectbox(key="document_language").select(language).run()
    key = "open_project_id" + ("_fi" if language == "fi" else "")
    app.selectbox(key=key).select(project_id).run()
    assert not app.exception
    return app, key


@pytest.mark.parametrize("language", ["fi", "en"])
def test_ui_restart_failure_retry_and_navigation_keep_one_saved_record(created, monkeypatch, language):
    repo, before = created
    monkeypatch.setenv("HANKELUOTSI_DB_PATH", str(repo.database_path))
    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)
    monkeypatch.delenv("MISTRAL_MODEL", raising=False)
    tr = lambda value: localize(value, language)
    key = "saved-concept-" + before.project_id
    with patch("hankeluotsi.llm_client.LLMClient.generate", side_effect=[TimeoutError("offline timeout"), result()]) as generate:
        app, selector = open_saved(before.project_id, language)
        assert generate.call_count == 0 and app.text_input(key="idea_title").value == ""
        assert any(item.value == tr("Continue saved project") for item in app.subheader)
        assert any(item.label == tr("Start a separate new project") for item in app.expander)
        assert app.button(key=key).label == tr("Generate concept from saved idea")
        app.selectbox(key="generation_provider").select("mistral").run()
        assert not app.button(key=key).disabled  # New-form cloud settings never affect local continuation.
        assert next(b for b in app.button if str(b.key).startswith("FormSubmitter:project_idea_form-")).disabled
        # Unsubmitted new-project fields must never replace the durable saved source.
        app.text_input(key="idea_title").set_value("Unrelated new project")
        app.text_area(key="idea_development_need").set_value("Do not use this unsaved form")
        app.button(key=key).click().run()
        assert not app.exception and generate.call_count == 1
        assert any("offline timeout" in error.value for error in app.error)
        assert repo.load_project(before.project_id) == before and len(repo.list_projects()) == 1
        assert app.selectbox(key=selector).value == before.project_id
        app.run()
        assert generate.call_count == 1
        restarted, selector = open_saved(before.project_id, language)
        assert generate.call_count == 1
        restarted.button(key=key).click().run()
        assert not restarted.exception and generate.call_count == 2
        assert generate.call_args.args[1] == concept_generation_input(before.idea, language)
        assert generate.call_args.kwargs["max_attempts"] == 1
        saved = repo.load_project(before.project_id)
        assert saved.state == ProjectState.CONCEPT_READY and saved.idea == before.idea
        assert len(repo.list_projects()) == 1
        assert restarted.selectbox(key=selector).value == before.project_id
        assert not any(button.key == key for button in restarted.button)
        reopened, _ = open_saved(before.project_id, language)
        reopened.session_state["workflow_stage"] = "idea"
        reopened.run()
        assert not reopened.exception and generate.call_count == 2
        assert repo.load_project(before.project_id) == saved


@pytest.mark.parametrize("language", ["fi", "en"])
def test_approved_project_has_no_continuation_action(created, monkeypatch, language):
    repo, project = created
    approved = advance(repo, project.project_id, ProjectState.APPROVED)
    monkeypatch.setenv("HANKELUOTSI_DB_PATH", str(repo.database_path))
    with patch("hankeluotsi.llm_client.LLMClient.generate") as generate:
        app, _ = open_saved(project.project_id, language)
    assert not any(str(button.key).startswith("saved-concept-") for button in app.button)
    assert generate.call_count == 0 and repo.load_project(project.project_id) == approved


def test_separate_new_form_still_creates_a_separate_project(created, monkeypatch):
    repo, original = created
    monkeypatch.setenv("HANKELUOTSI_DB_PATH", str(repo.database_path))
    with patch("hankeluotsi.llm_client.LLMClient.generate", return_value=result()) as generate:
        app, _ = open_saved(original.project_id, "en")
        app.text_input(key="idea_title").set_value("A separate fictional idea")
        app.text_input(key="idea_geography").set_value("Fictional Finland")
        for key, value in [("idea_development_need", "A different development need"),
                ("idea_target_groups", "Fictional artists"), ("idea_expected_change", "Test a different skill")]:
            app.text_area(key=key).set_value(value)
        next(b for b in app.button if str(b.key).startswith("FormSubmitter:project_idea_form-")).click().run()
    assert not app.exception and generate.call_count == 1
    assert len(repo.list_projects()) == 2 and repo.load_project(original.project_id) == original
    other = next(p for p in repo.list_projects() if p.project_id != original.project_id)
    assert other.idea.title == "A separate fictional idea" and other.state == ProjectState.CONCEPT_READY

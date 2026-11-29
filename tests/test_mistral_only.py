"""Mistral-only prototype over mocked HTTP and disposable fictional databases."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
from pathlib import Path
from unittest.mock import Mock

import httpx2
import pytest
from streamlit.testing.v1 import AppTest

from hankeluotsi.application_mode import mistral_only_active, mistral_only_prototype, resolve_provider
from hankeluotsi.consistency import check_concept_consistency
from hankeluotsi.draft_checks import check_draft_consistency
from hankeluotsi.draft_exporter import export_approved_markdown, export_approved_idea_paper_pdf, export_approved_idea_paper_word
from hankeluotsi.draft_schemas import ApplicationDraft, ReviewReport
from hankeluotsi.draft_workflow import StageClient, WorkflowService
from hankeluotsi.i18n import localize
from hankeluotsi.llm_client import LLMClient
from hankeluotsi.mistral_client import CloudConsent, CloudError, select_client
from hankeluotsi.mistral_planning import MistralPlanningClient, application_profile_enabled
from hankeluotsi.repository import ApprovedProjectLocked, ProjectRepository, ProjectState
from hankeluotsi.schemas import ConceptPaper
from review_selection_fixture import selected_review_fixture


ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "mistral_app.py"
CASE = json.loads((ROOT / "tests/fixtures/arcticpaws_mistral_only_v1.json").read_text(encoding="utf-8"))
CONSENT = CloudConsent(True, True)


@pytest.fixture
def configured(tmp_path, monkeypatch):
    repo = ProjectRepository(tmp_path / "arcticpaws.sqlite3")
    monkeypatch.setenv("HANKELUOTSI_DB_PATH", str(repo.database_path))
    monkeypatch.setenv("MISTRAL_API_KEY", "fictional-mistral-only-test-key")
    monkeypatch.setenv("MISTRAL_MODEL", "mistral-large-4")
    monkeypatch.setenv("HANKELUOTSI_MISTRAL_PROFILE", "legacy")
    monkeypatch.setattr(LLMClient, "generate", Mock(side_effect=AssertionError("No Qwen fallback")))
    return repo


def mocked_http(monkeypatch):
    requests, outcomes = [], []
    original_client = httpx2.Client

    def handle(request):
        assert str(request.url) == "https://api.mistral.ai/v1/chat/completions"
        body = json.loads(request.content)
        requests.append(body)
        outcome = outcomes.pop(0) if outcomes else {}
        if outcome.get("timeout"):
            raise httpx2.ReadTimeout("Fictional timeout", request=request)
        if outcome.get("connection"):
            raise httpx2.ConnectError("Fictional connection error", request=request)
        if outcome.get("status", 200) != 200:
            return httpx2.Response(outcome["status"], json={"error": {"message": "Fictional provider failure"}})
        name = body["response_format"]["json_schema"]["name"]
        if name == "conceptpaper":
            content = CASE["concept"]
        elif name == "applicationdraft":
            content = CASE["draft"]
        else:
            assert name == "reviewselection"
            content = selected_review_fixture(CASE["review"], body["messages"][1]["content"])
        content = outcome.get("payload", content)
        text = outcome.get("raw_text", json.dumps(content, ensure_ascii=False))
        reply = {"model": outcome.get("reported_model", "mistral-large-4"),
            "choices": [{"finish_reason": outcome.get("finish", "stop"), "message": {"content": text}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 200, "total_tokens": 300}}
        return httpx2.Response(200, json=reply)

    def factory(**kwargs):
        transport = kwargs.pop("transport", None)
        if transport is not None:
            transport.close()
        return original_client(transport=httpx2.MockTransport(handle), **kwargs)

    monkeypatch.setattr(httpx2, "Client", factory)
    return requests, outcomes


def open_app(language="en", project_id=None):
    app = AppTest.from_file(str(APP), default_timeout=10).run()
    app.selectbox(key="ui_language").select(language).run()
    app.selectbox(key="document_language").select(language).run()
    if project_id:
        app.selectbox(key="open_project_id" + ("_fi" if language == "fi" else "")).select(project_id).run()
    assert not app.exception
    return app


def fill(app):
    idea = CASE["idea"]
    for key, value in (("idea_title", idea["title"]), ("idea_geography", idea["geography"]), ("idea_funding_context", idea["funding_context"])):
        app.text_input(key=key).set_value(value)
    for key, value in (("idea_development_need", idea["development_need"]), ("idea_target_groups", ", ".join(idea["target_groups"])),
            ("idea_expected_change", idea["expected_change"]), ("idea_partners", ", ".join(idea["partners"]))):
        app.text_area(key=key).set_value(value)


def submit(app, language):
    return app.button(key="FormSubmitter:project_idea_form-" + localize("Generate concept", language)).click().run()


def stage_consent(app, project_id):
    return next(c for c in app.checkbox if str(c.key).startswith("workflow-" + project_id + "-cloud-consent-"))


def new_consent(app):
    return next(c for c in app.checkbox if str(c.key).startswith("mistral-new-consent-"))


def existing(repo, state="created", *, legacy=False):
    project = repo.create_project(CASE["idea"], operation_id="fixture-idea")
    if state == "created":
        return project
    repo.save_concept(project.project_id, CASE["concept"], operation_id="fixture-concept")
    if state == "concept_ready":
        return repo.load_project(project.project_id)
    draft = deepcopy(CASE["draft"])
    review = deepcopy(CASE["review"])
    if legacy:
        metadata = dict(provider="local", model="qwen3.5-4b", prompt_version="historical-test", finish_reason="stop", incomplete_output=False)
        draft["generation_metadata"] = metadata
        review["generation_metadata"] = metadata
    repo.save_draft(project.project_id, draft, model_type=ApplicationDraft, operation_id="fixture-draft")
    if state in {"reviewed", "approved"}:
        repo.save_review(project.project_id, review, model_type=ReviewReport, deterministic_findings=[], operation_id="fixture-review")
    if state == "approved":
        repo.approve_project(project.project_id, operation_id="fixture-approval")
    return repo.load_project(project.project_id)


@pytest.mark.parametrize("language", ["fi", "en"])
def test_arcticpaws_complete_real_mistral_adapter_path_uses_one_provider(configured, monkeypatch, language):
    requests, _ = mocked_http(monkeypatch)
    app = open_app(language)
    assert not any(s.key == "generation_provider" or str(s.key).endswith("-provider") for s in app.selectbox)
    assert len(app.tabs) == 4 and requests == []
    fill(app)
    new_consent(app).check()
    submit(app, language)
    assert not app.exception and len(requests) == 1
    project = configured.list_projects()[0]
    assert project.state == ProjectState.CONCEPT_READY and project.idea.title == CASE["idea"]["title"]
    assert project.idea.development_need == CASE["idea"]["development_need"] and project.idea.partners == CASE["idea"]["partners"]
    assert not check_concept_consistency(project.concept)
    assert json.loads(requests[0]["messages"][1]["content"])["original_idea"] == project.idea.model_dump(mode="json")
    app.button(key="idea-view-concept").click().run()
    app.button(key="concept-next").click().run()
    assert app.session_state["workflow_stage"] == "explore"
    app.button(key="explore-next").click().run()
    prefix = "workflow-" + project.project_id
    assert app.button(key=prefix + "-draft").disabled
    stage_consent(app, project.project_id).check().run()
    app.button(key=prefix + "-draft").click().run()
    assert not app.exception and configured.load_project(project.project_id).state == ProjectState.DRAFT_READY
    assert app.button(key=prefix + "-review").disabled
    stage_consent(app, project.project_id).check().run()
    app.button(key=prefix + "-review").click().run()
    reviewed = configured.load_project(project.project_id)
    assert not app.exception and reviewed.state == ProjectState.REVIEWED
    assert not check_draft_consistency(ApplicationDraft.model_validate(reviewed.draft))
    assert reviewed.draft["generation_metadata"]["provider"] == reviewed.review["generation_metadata"]["provider"] == "mistral"
    assert [r["max_tokens"] for r in requests] == [16384, 32768, 24576]
    assert all(r["model"] == "mistral-large-4" and r["reasoning_effort"] == "high" for r in requests)
    assert json.loads(requests[0]["messages"][1]["content"])["output_language"] == language
    assert json.loads(requests[1]["messages"][1]["content"])["output_language"] == language
    assert app.button(key=prefix + "-approve").disabled
    next(c for c in app.checkbox if str(c.key).startswith(prefix + "-approve-consent-")).check().run()
    app.button(key=prefix + "-approve").click().run()
    approved = configured.load_project(project.project_id)
    assert not app.exception and approved.state == ProjectState.APPROVED
    assert approved.draft == reviewed.draft and approved.review == reviewed.review
    assert {b.label for b in app.tabs[3].get("download_button")} == {localize(x, language) for x in ("Download Word", "Download PDF", "Download Markdown")}
    assert export_approved_idea_paper_pdf(configured, project.project_id, language=language).startswith(b"%PDF")
    assert export_approved_idea_paper_word(configured, project.project_id, language=language).startswith(b"PK")
    assert "ArcticPaws" in export_approved_markdown(configured, project.project_id, language=language)
    app.run()
    assert len(requests) == 3 and len(configured.list_projects()) == 1
    assert not mistral_only_active() and not application_profile_enabled()  # no environment/session leak
    LLMClient.generate.assert_not_called()


@pytest.mark.parametrize("language", ["fi", "en"])
def test_configuration_and_missing_key_are_local_checks(configured, monkeypatch, language):
    requests, _ = mocked_http(monkeypatch)
    monkeypatch.delenv("MISTRAL_API_KEY")
    app = open_app(language)
    assert new_consent(app).disabled
    assert app.button(key="FormSubmitter:project_idea_form-" + localize("Generate concept", language)).disabled
    assert app.error and configured.list_projects() == [] and requests == []
    monkeypatch.setenv("MISTRAL_API_KEY", "fictional-key-present-at-request-time")
    app.run()
    assert not app.exception and not new_consent(app).disabled
    assert any(localize("Configuration is checked locally. This does not verify API authentication or make a model request. Each generation makes one request without automatic retries.", language) == c.value for c in app.caption)
    assert any(e.label == ("Tekniset tiedot" if language == "fi" else "Technical details") for e in app.expander)
    assert requests == [] and configured.list_projects() == []


@pytest.mark.parametrize("model", ["", "fictional-unsupported-model"])
def test_invalid_model_blocks_before_any_request(configured, monkeypatch, model):
    requests, _ = mocked_http(monkeypatch)
    monkeypatch.setenv("MISTRAL_MODEL", model)
    app = open_app()
    assert new_consent(app).disabled and app.error
    assert requests == [] and configured.list_projects() == []


def test_consent_is_required_even_with_complete_valid_form(configured, monkeypatch):
    requests, _ = mocked_http(monkeypatch)
    app = open_app()
    fill(app)
    submit(app, "en")
    assert not app.exception and app.error and requests == [] and configured.list_projects() == []


def test_mode_is_isolated_and_explicit_local_requests_are_rejected(configured):
    assert resolve_provider() == "local" and not application_profile_enabled()
    with mistral_only_prototype():
        assert resolve_provider() == "mistral" and application_profile_enabled()
        assert isinstance(select_client(consent=CONSENT), MistralPlanningClient)
        assert StageClient().provider == "mistral"
        with pytest.raises(ValueError, match="Mistral only"):
            select_client("local")
        with ThreadPoolExecutor(max_workers=1) as executor:
            assert executor.submit(mistral_only_active).result() is False
    assert resolve_provider() == "local" and not application_profile_enabled()


@pytest.mark.parametrize("language", ["fi", "en"])
def test_failed_new_idea_recovers_same_id_and_exact_input_without_retry(configured, monkeypatch, language):
    requests, outcomes = mocked_http(monkeypatch)
    outcomes.append({"status": 401})
    app = open_app(language)
    fill(app)
    new_consent(app).check()
    submit(app, language)
    assert not app.exception and len(requests) == 1 and app.error
    created = configured.list_projects()[0]
    assert created.state == ProjectState.CREATED
    selector = "open_project_id" + ("_fi" if language == "fi" else "")
    assert app.selectbox(key=selector).value == created.project_id
    button = "saved-concept-" + created.project_id
    assert app.button(key=button).disabled and any(c.value == "HTTP 401" for c in app.caption)
    app.run()
    assert len(requests) == 1 and len(configured.list_projects()) == 1
    next(c for c in app.checkbox if str(c.key).startswith("mistral-saved-consent-")).check().run()
    app.button(key=button).click().run()
    saved = configured.load_project(created.project_id)
    assert not app.exception and saved.state == ProjectState.CONCEPT_READY and saved.idea == created.idea
    assert len(configured.list_projects()) == 1 and len(requests) == 2
    assert json.loads(requests[1]["messages"][1]["content"])["original_idea"] == created.idea.model_dump(mode="json")


@pytest.mark.parametrize("stage", ["concept", "draft", "review"])
@pytest.mark.parametrize("failure", [
    {"status": 401}, {"status": 429}, {"finish": "length"}, {"finish": None},
    {"raw_text": "Fictional invalid JSON"}, {"payload": {}}, {"timeout": True},
    {"reported_model": "fictional-unexpected-model"},
])
def test_failures_keep_last_valid_state_without_fallback_or_second_request(configured, monkeypatch, stage, failure):
    state = {"concept": "created", "draft": "concept_ready", "review": "reviewed"}[stage]
    project = existing(configured, state)
    before = configured.database_path.read_bytes()
    requests, outcomes = mocked_http(monkeypatch)
    outcomes.append(failure)
    method = {"concept": "generate_saved_concept", "draft": "generate_draft", "review": "review_draft"}[stage]
    with mistral_only_prototype(), pytest.raises(CloudError):
        getattr(WorkflowService(configured), method)(project.project_id, operation_id="failed", consent=CONSENT)
    assert len(requests) == 1 and configured.load_project(project.project_id) == project
    assert configured.database_path.read_bytes() == before and len(configured.list_projects()) == 1
    LLMClient.generate.assert_not_called()


@pytest.mark.parametrize("language", ["fi", "en"])
def test_legacy_qwen_approved_project_remains_readable_exportable_without_key(configured, monkeypatch, language):
    project = existing(configured, "approved", legacy=True)
    before = configured.database_path.read_bytes()
    monkeypatch.delenv("MISTRAL_API_KEY")
    requests, _ = mocked_http(monkeypatch)
    app = open_app(language, project.project_id)
    app.session_state["workflow_stage"] = "draft"
    app.run()
    assert not app.exception and len(app.tabs[3].get("download_button")) == 3
    assert configured.load_project(project.project_id) == project and configured.database_path.read_bytes() == before
    expected = localize("Saved AI review provider: {provider}", language).format(provider=localize("Local model", language))
    assert any(c.value == expected for c in app.caption)  # never relabel old Qwen content as Mistral
    assert not any(str(s.key).endswith("-provider") for s in app.selectbox)
    assert requests == []


@pytest.mark.parametrize("language", ["fi", "en"])
def test_safe_draft_regeneration_preserves_review_on_failure_and_invalidates_on_success(configured, monkeypatch, language):
    project = existing(configured, "reviewed")
    requests, outcomes = mocked_http(monkeypatch)
    app = open_app(language, project.project_id)
    app.session_state["workflow_stage"] = "draft"
    app.run()
    prefix = "workflow-" + project.project_id
    assert app.button(key=prefix + "-draft").disabled
    stage_consent(app, project.project_id).check().run()
    next(c for c in app.checkbox if str(c.key).startswith(prefix + "-replace-")).check().run()
    outcomes.append({"status": 500})
    app.button(key=prefix + "-draft").click().run()
    assert not app.exception and configured.load_project(project.project_id) == project
    assert len(requests) == 1 and app.error
    assert not stage_consent(app, project.project_id).value
    stage_consent(app, project.project_id).check().run()
    app.button(key=prefix + "-draft").click().run()
    regenerated = configured.load_project(project.project_id)
    assert not app.exception and len(requests) == 2 and regenerated.state == ProjectState.DRAFT_READY
    assert regenerated.review is None and regenerated.approved_at is None and regenerated.concept == project.concept


def test_entry_point_refuses_missing_or_default_database_without_creating_it(tmp_path, monkeypatch):
    monkeypatch.delenv("HANKELUOTSI_DB_PATH", raising=False)
    app = AppTest.from_file(str(APP), default_timeout=10).run()
    assert not app.exception and app.error and not app.text_input
    monkeypatch.setenv("HANKELUOTSI_DB_PATH", str(ROOT / "hankeluotsi.sqlite3"))
    app.run()
    assert not app.exception and app.error and not app.text_input
    missing = tmp_path / "not-created.sqlite3"
    monkeypatch.setenv("HANKELUOTSI_DB_PATH", str(missing))
    app.run()
    assert not app.exception and app.error and not missing.exists()


@pytest.mark.parametrize("method", ["generate_saved_concept", "generate_draft", "review_draft"])
def test_approved_projects_are_locked_before_any_cloud_request(configured, monkeypatch, method):
    project = existing(configured, "approved", legacy=True)
    before = configured.database_path.read_bytes()
    requests, _ = mocked_http(monkeypatch)
    with mistral_only_prototype(), pytest.raises(ApprovedProjectLocked):
        getattr(WorkflowService(configured), method)(project.project_id, operation_id="must-not-run", consent=CONSENT)
    assert requests == [] and configured.database_path.read_bytes() == before


@pytest.mark.parametrize("stage", ["concept", "draft"])
def test_invalid_references_do_not_reach_persistence(configured, monkeypatch, stage):
    project = existing(configured, "created" if stage == "concept" else "concept_ready")
    payload = deepcopy(CASE[stage])
    payload["expected_results"][0]["activity_ids"] = ["A99"]
    requests, outcomes = mocked_http(monkeypatch)
    outcomes.append({"payload": payload})
    method = "generate_saved_concept" if stage == "concept" else "generate_draft"
    with mistral_only_prototype(), pytest.raises(CloudError, match="schema|validation|structure"):
        getattr(WorkflowService(configured), method)(project.project_id, operation_id="bad-graph", consent=CONSENT)
    assert len(requests) == 1 and configured.load_project(project.project_id) == project


def test_unconfirmed_partner_role_is_not_promoted_to_provided(configured, monkeypatch):
    project = existing(configured, "concept_ready")
    payload = deepcopy(CASE["draft"])
    payload["partner_roles"][0]["status"] = "provided"
    requests, outcomes = mocked_http(monkeypatch)
    outcomes.append({"payload": payload})
    with mistral_only_prototype(), pytest.raises(CloudError):
        WorkflowService(configured).generate_draft(project.project_id, operation_id="bad-role", consent=CONSENT)
    assert len(requests) == 1 and configured.load_project(project.project_id) == project


def test_review_replacement_keeps_draft_and_requires_fresh_human_confirmation(configured, monkeypatch):
    project = existing(configured, "reviewed")
    requests, _ = mocked_http(monkeypatch)
    app = open_app(project_id=project.project_id)
    app.session_state["workflow_stage"] = "draft"
    app.run()
    prefix = "workflow-" + project.project_id
    next(c for c in app.checkbox if str(c.key).startswith(prefix + "-approve-consent-")).check().run()
    stage_consent(app, project.project_id).check().run()
    next(c for c in app.checkbox if str(c.key).startswith(prefix + "-replace-review-")).check().run()
    app.button(key=prefix + "-review").click().run()
    assert not app.exception and len(requests) == 1
    current = configured.load_project(project.project_id)
    assert current.state == ProjectState.REVIEWED and current.draft == project.draft
    assert current.approved_at is None and app.button(key=prefix + "-approve").disabled


@pytest.mark.parametrize("language", ["fi", "en"])
def test_consumed_new_idea_consent_is_not_reused_for_another_submission(configured, monkeypatch, language):
    requests, _ = mocked_http(monkeypatch)
    app = open_app(language)
    fill(app)
    first_key = new_consent(app).key
    new_consent(app).check()
    submit(app, language)
    assert not app.exception and len(requests) == 1
    selector = "open_project_id" + ("_fi" if language == "fi" else "")
    app.selectbox(key=selector).select(None).run()
    assert new_consent(app).key != first_key and not new_consent(app).value
    submit(app, language)
    assert not app.exception and app.error and len(requests) == 1 and len(configured.list_projects()) == 1

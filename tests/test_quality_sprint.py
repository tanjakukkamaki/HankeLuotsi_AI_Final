"""Offline sprint regressions: observable diagnostics, saved-state safety and review context."""
from datetime import date
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import httpx2
import pytest
from streamlit.testing.v1 import AppTest

from hankeluotsi.draft_schemas import ApplicationDraft
from hankeluotsi.draft_ui import COMPLETION_NOTICE
from hankeluotsi.draft_workflow import StageClient, WorkflowError, WorkflowService, draft_input, review_input
from hankeluotsi.i18n import localize
from hankeluotsi.review_evidence import ReviewSelection, resolve_review_selection
from hankeluotsi.schemas import ConceptPaper, ProjectIdea


DATA = Path(__file__).parent / "fixtures"


def fixture(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def native_mock(monkeypatch, payload, status=200):
    original = httpx2.Client
    calls = []
    def handler(request):
        calls.append(json.loads(request.content))
        return httpx2.Response(status, json=payload)
    def client(**kwargs):
        return original(transport=httpx2.MockTransport(handler), **kwargs)
    monkeypatch.setattr(httpx2, "Client", client)
    return calls


def native_reply(data=None, **extra):
    return dict(output=[dict(type="message", content=json.dumps(data if data is not None else fixture("application_draft.json")))],
        stats=dict(input_tokens=120, total_output_tokens=300, reasoning_output_tokens=0), **extra)


@pytest.mark.parametrize("finish", [None, "stop"])
def test_native_completion_unknown_is_not_invented_and_usage_is_numeric(monkeypatch, finish):
    payload = native_reply(**({"finish_reason": finish} if finish is not None else {}))
    calls = native_mock(monkeypatch, payload)
    result = StageClient().generate("draft", "Fictional", ApplicationDraft)
    assert len(calls) == 1 and calls[0]["reasoning"] == "off" and calls[0]["store"] is False
    assert result.finish_reason == (finish or "unknown")
    assert result.incomplete_output is (finish is None)
    assert result.usage == dict(prompt_tokens=120, completion_tokens=300, total_tokens=420)
    assert result.diagnostics["schema_valid"] is True and result.diagnostics["http_status"] == 200


@pytest.mark.parametrize("payload,status,expected", [
    (native_reply({}), 200, "invalid_schema"),
    (dict(output=[dict(type="message", content="not JSON")], stats={}), 200, "invalid_json"),
    (native_reply(finish_reason="model_length"), 200, "incomplete"),
    (native_reply(finish_reason="length") | {"stats": {"total_output_tokens": 4096}}, 200, "output_limit"),
    (native_reply() | {"stats": {"reasoning_output_tokens": 5}}, 200, "thinking_active"),
    (native_reply() | {"stats": {"total_output_tokens": "fictional-secret-value"}}, 200, "invalid_response"),
    ({"message": "fictional-secret-value"}, 400, "http_error"),
])
def test_native_failures_keep_safe_precise_diagnostics_and_never_repeat(monkeypatch, payload, status, expected):
    calls = native_mock(monkeypatch, payload, status)
    with pytest.raises(WorkflowError) as failure:
        StageClient().generate("draft", "Fictional", ApplicationDraft)
    assert failure.value.code == expected and len(calls) == 1
    assert failure.value.http_status == status
    assert failure.value.response_time_seconds is not None
    if payload.get("finish_reason") in {"length", "model_length"}:
        assert failure.value.finish_reason == payload["finish_reason"]
    assert "fictional-secret-value" not in str(failure.value)
    assert "fictional-secret-value" not in json.dumps(failure.value.diagnostics)


@pytest.mark.parametrize("language", ["fi", "en"])
def test_review_source_coverage_notice_differentiates_full_source_from_truncated_catalogue(language):
    case = fixture("planning_quality_cases_v1.json")["cases"][0]
    idea, draft = ProjectIdea.model_validate(case["idea"]), ApplicationDraft.model_validate(case["draft"])
    draft.background_need = "Detailed fictional source. " * 30
    text, catalog = review_input(idea, draft, language, reference_date=date(2026, 11, 15), full_source=True)
    assert catalog["partial"] is True and catalog["full_source_supplied"] is True
    packet = json.loads(text.split("\nSOURCE_PACKET:\n")[1])
    assert packet["full_draft"]["background_need"] == draft.background_need
    selection = ReviewSelection(strengths=["Source traceability."], findings=[], missing_information=[],
        overall_assessment="Fictional review.", uncertainties=["Unverified."])
    resolved = resolve_review_selection(draft, selection, catalog, language=language)
    assert ("koko luonnos annettiin" if language == "fi" else "full draft was supplied") in resolved.uncertainties[-1]
    catalog.pop("full_source_supplied")
    legacy = resolve_review_selection(draft, selection, catalog, language=language)
    assert ("eikä välttämättä kata" if language == "fi" else "may not cover") in legacy.uncertainties[-1]


@pytest.mark.parametrize("language", ["fi", "en"])
def test_prompts_check_present_information_and_provisional_status_without_suggesting_a_duration(language):
    case = fixture("planning_quality_cases_v1.json")["cases"][0]
    idea, draft = ProjectIdea.model_validate(case["idea"]), ApplicationDraft.model_validate(case["draft"])
    text, _ = review_input(idea, draft, language, reference_date=date(2026, 11, 15))
    assert "A risk is a possible event, not proof it happened" in text
    assert "before/after is timing" in text and "counted entity and formula" in text
    assert "original user input" in text and "Use major only for a material flaw" in text
    assert "two-day workshop" not in text and "one-day workshop" not in text
    value = draft_input(idea, ConceptPaper.model_validate(case["concept"]), language, reference_date=date(2026, 11, 15))
    assert "observable change" in value and "a number of tools is not a number of businesses" in value


@pytest.mark.parametrize("language", ["fi", "en"])
def test_unknown_legacy_completion_notice_is_visible_without_changing_approved_export(tmp_path, monkeypatch, language):
    from test_partner_provenance import source, reviewed
    from hankeluotsi.repository import ProjectRepository
    from hankeluotsi.draft_exporter import export_approved_markdown
    path = tmp_path / "approved.sqlite3"
    case = source(language)
    case["draft"]["generation_metadata"] = dict(provider="local", model="fictional-local",
        prompt_version="historical-prompt", finish_reason="unknown", incomplete_output=True)
    repo = ProjectRepository(path)
    saved = reviewed(repo, case)
    _, token = repo.load_snapshot(saved.project_id)
    approved = WorkflowService(repo).approve(saved.project_id, operation_id="approve", expected_source=token)
    before = path.read_bytes()
    monkeypatch.setenv("HANKELUOTSI_DB_PATH", str(path))
    forbidden = Mock(side_effect=AssertionError("No model during rendering"))
    monkeypatch.setattr(StageClient, "generate", forbidden)
    app = AppTest.from_file(str(Path(__file__).parents[1] / "app.py"), default_timeout=10).run()
    app.selectbox(key="ui_language").select(language).run()
    selector = "open_project_id" + ("_fi" if language == "fi" else "")
    app.selectbox(key=selector).select(saved.project_id).run()
    app.session_state["workflow_stage"] = "draft"
    app.run()
    assert not app.exception
    assert any(localize(COMPLETION_NOTICE, language) in warning.value for warning in app.warning)
    assert repo.load_project(saved.project_id) == approved and path.read_bytes() == before
    assert "Draft approved for export" in export_approved_markdown(repo, saved.project_id)
    forbidden.assert_not_called()


def test_sdk_usage_is_preserved_and_schema_errors_do_not_echo_model_content(monkeypatch):
    from hankeluotsi.llm_client import LLMClient, GenerationError
    client = LLMClient()
    create = Mock(return_value=SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop",
        message=SimpleNamespace(content=json.dumps(fixture("concept_paper.json"))))],
        usage=SimpleNamespace(prompt_tokens=120, completion_tokens=180, total_tokens=300)))
    monkeypatch.setattr(client, "_openai_client", lambda: SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))))
    result = client.generate("concept", "Fictional", response_model=ConceptPaper, max_attempts=1)
    assert result.usage == dict(prompt_tokens=120, completion_tokens=180, total_tokens=300)
    create.return_value.choices[0].message.content = '{"unexpected":"fictional-secret-value"}'
    with pytest.raises(GenerationError) as error:
        client.generate("concept", "Fictional", response_model=ConceptPaper, max_attempts=1)
    assert "fictional-secret-value" not in str(error.value)
    assert error.value.usage == result.usage

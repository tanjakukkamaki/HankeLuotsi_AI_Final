"""Budgeted live-test tooling over offline HTTP mocks; never uses real credentials."""
from decimal import Decimal
import json
from pathlib import Path

import httpx2
import pytest

from hankeluotsi import arcticpaws_live as live
from hankeluotsi.draft_schemas import ApplicationDraft
from hankeluotsi.mistral_client import CloudError
from hankeluotsi.professional_evaluation import BudgetLedger
from hankeluotsi.repository import ProjectRepository
from review_selection_fixture import selected_review_fixture


CASE = json.loads((Path(__file__).parent / "fixtures/arcticpaws_mistral_only_v1.json").read_text(encoding="utf-8"))


@pytest.fixture
def configured(tmp_path, monkeypatch):
    private = tmp_path / "private"
    private.mkdir()
    monkeypatch.setattr(live, "PRIVATE", private)
    monkeypatch.setattr(live, "LEDGER", private / "task-budget.jsonl")
    monkeypatch.setenv("MISTRAL_API_KEY", "fictional-arcticpaws-live-test-key")
    monkeypatch.setenv("MISTRAL_MODEL", "mistral-large-4")
    return private / "run"


def mock_http(monkeypatch, outcome=None):
    calls = []
    original = httpx2.Client
    def handle(request):
        body = json.loads(request.content)
        calls.append(body)
        if outcome == "timeout":
            raise httpx2.ReadTimeout("Fictional timeout", request=request)
        if outcome == "401":
            return httpx2.Response(401, json={"error": {"message": "Fictional invalid api key"}})
        name = body["response_format"]["json_schema"]["name"]
        payload = (CASE["concept"] if name == "conceptpaper" else CASE["draft"] if name == "applicationdraft"
            else selected_review_fixture(CASE["review"], body["messages"][1]["content"]))
        reply = dict(model="mistral-large-4", choices=[dict(finish_reason="length" if outcome == "length" else "stop",
            message=dict(content="not json" if outcome == "invalid_json" else json.dumps(payload)))])
        if outcome != "unknown_usage":
            reply["usage"] = dict(prompt_tokens=2000, completion_tokens=4000, total_tokens=6000)
        return httpx2.Response(200, json=reply)
    def factory(**kwargs):
        transport = kwargs.pop("transport", None)
        if transport:
            transport.close()
        return original(transport=httpx2.MockTransport(handle), **kwargs)
    monkeypatch.setattr(httpx2, "Client", factory)
    return calls


def execute(output):
    return live.run(output, execute_cloud=True, fictional_only=True, accept_costs=True)


def test_complete_real_service_chain_then_explicit_offline_test_approval(configured, monkeypatch):
    calls = mock_http(monkeypatch)
    result = execute(configured)
    assert result["status"] == "reviewed" and result["paid_attempts"] == 3
    assert len(calls) == 3 and not result["owner_approval"] and not result["professionally_assessed"]
    assert [r["max_tokens"] for r in calls] == [16384, 32768, 24576]
    assert all(r["model"] == "mistral-large-4" for r in calls)
    assert all(json.loads(r["messages"][1]["content"])["output_language"] == "fi" for r in calls[:2])
    assert "Write observations and suggestions in Finnish" in calls[2]["messages"][1]["content"]
    assert json.loads(calls[2]["messages"][1]["content"].split("\nSOURCE_PACKET:\n")[1])["full_draft"]
    assert not (configured / "exports").exists()
    with pytest.raises(ValueError, match="confirmation"):
        live.finalize_test(configured)
    receipt = live.finalize_test(configured, confirmed=True)
    assert receipt["state"] == "approved" and receipt["qa_only"] and not receipt["owner_approval"]
    assert receipt["model_requests"] == 0 and receipt["sqlite_integrity"] == "ok" and not receipt["foreign_key_errors"]
    assert receipt["exports"] == ["en.docx", "en.md", "en.pdf", "fi.docx", "fi.md", "fi.pdf"]
    assert len(calls) == 3
    with pytest.raises(FileExistsError):
        execute(configured)
    with pytest.raises(FileExistsError):
        live.finalize_test(configured, confirmed=True)


@pytest.mark.parametrize("outcome,code,state", [("401", "authentication", "created"),
    ("timeout", "timeout", "created"), ("length", "incomplete", "created"),
    ("invalid_json", "invalid_json", "created"), ("unknown_usage", "workflow_or_checkpoint_failed", "concept_ready")])
def test_failure_stops_without_retry_and_preserves_durable_state(configured, monkeypatch, outcome, code, state):
    calls = mock_http(monkeypatch, outcome)
    result = execute(configured)
    assert result["status"] == "incomplete" and result["error_code"] == code
    assert result["paid_attempts"] == result["reserved_attempts"] == 1 and len(calls) == 1
    assert result["last_saved_state"] == state
    assert Decimal(result["conservative_budget_charge_eur"]) <= 5
    assert (configured/"concept-diagnostic.json").is_file()
    with pytest.raises(ValueError):
        live.finalize_test(configured, confirmed=True)
    assert len(calls) == 1


def test_missing_key_diagnose_and_execution_do_not_create_data_or_call(configured, monkeypatch):
    calls = mock_http(monkeypatch)
    monkeypatch.delenv("MISTRAL_API_KEY")
    diagnostic = live.diagnose()
    assert diagnostic["paid_requests"] == 0 and diagnostic["configuration"]["error_code"] == "missing_key"
    with pytest.raises(CloudError):
        execute(configured)
    assert not configured.exists() and not live.LEDGER.exists() and not calls


@pytest.mark.parametrize("flags", [{}, {"execute_cloud":True}, {"execute_cloud":True,"fictional_only":True}])
def test_all_live_flags_required(configured, flags):
    with pytest.raises(ValueError):
        live.run(configured, **flags)
    assert not configured.exists() and not live.LEDGER.exists()


def test_existing_or_outside_directory_never_opened(configured, tmp_path, monkeypatch):
    calls = mock_http(monkeypatch)
    configured.mkdir()
    marker = configured / "do-not-touch"
    marker.write_text("fictional existing data")
    with pytest.raises(FileExistsError):
        execute(configured)
    with pytest.raises(ValueError):
        execute(tmp_path / "outside")
    assert marker.read_text() == "fictional existing data" and not calls and not live.LEDGER.exists()


def test_task_ledger_survives_new_output_paths_and_request_cap(configured, monkeypatch):
    calls = mock_http(monkeypatch)
    assert execute(configured)["status"] == "reviewed"
    second = execute(configured.parent / "second")
    assert second["status"] == "incomplete" and second["paid_attempts"] == second["reserved_attempts"] == 0
    assert len(calls) == 3


def test_budget_refuses_request_before_http_and_keeps_pending_charge(configured, monkeypatch):
    calls = mock_http(monkeypatch)
    ledger = BudgetLedger(".01", ledger_path=live.LEDGER, max_requests=3)
    ledger._append(dict(kind="reservation", id="fictional-pending", ceiling_eur=".01", task_limit_eur=".01"))
    result = execute(configured)
    assert result["status"] == "incomplete" and result["reserved_attempts"] == 0 and not calls
    assert Decimal(result["conservative_budget_charge_eur"]) == Decimal(".01")


def test_original_task_ledger_untouched_and_new_task_worst_case_under_five(configured, tmp_path, monkeypatch):
    from hankeluotsi import professional_evaluation as evaluation
    old = tmp_path / "old-budget.jsonl"
    old.write_text('fictional earlier ledger evidence\n')
    monkeypatch.setattr(evaluation, "TASK_LEDGER", old)
    ledger = BudgetLedger("5", ledger_path=live.LEDGER, max_requests=3)
    total = Decimal(0)
    for stage, settings in live.SETTINGS.items():
        ledger.reserve(dict(stage=stage, max_tokens=settings.max_tokens))
        total += ledger.reservation
        ledger.settle(dict(stage=stage, max_tokens=settings.max_tokens, status="failed", usage=None))
    assert total == Decimal("4.7136768") and total < 5
    assert old.read_text() == 'fictional earlier ledger evidence\n'
    with pytest.raises(ValueError, match="request limit"):
        ledger.reserve(dict(stage="concept", max_tokens=16384))


def test_changed_reviewed_source_is_not_approved(configured, monkeypatch):
    mock_http(monkeypatch)
    result = execute(configured)
    repo = ProjectRepository(configured / "arcticpaws.sqlite3")
    project = repo.load_project(result["project_id"])
    repo.save_draft(project.project_id, project.draft, operation_id="new-test-draft",
        model_type=ApplicationDraft)
    with pytest.raises(ValueError, match="changed"):
        live.finalize_test(configured, confirmed=True)

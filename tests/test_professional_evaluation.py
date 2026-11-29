"""Offline contracts and fail-closed money/state/blinding controls, not model quality scores."""

from copy import deepcopy
from datetime import date
import json
from pathlib import Path
from types import SimpleNamespace

import httpx2
import pytest

from hankeluotsi import professional_evaluation as evaluation
from hankeluotsi.draft_workflow import review_input
from hankeluotsi.mistral_client import CloudConsent, CloudError, MistralTransport
from hankeluotsi.mistral_planning import (
    CONTRACTS, MODELS, SETTINGS, MistralPlanningClient, concept_input,
)
from hankeluotsi.review_evidence import ReviewSelection, build_evidence_catalog
from hankeluotsi.schemas import ProjectIdea


FIXTURES = Path(__file__).parent / "fixtures"
SECRET = "fictional-never-export-credential"


@pytest.fixture
def isolated(monkeypatch, tmp_path):
    monkeypatch.setenv("MISTRAL_API_KEY", SECRET)
    monkeypatch.setenv("MISTRAL_MODEL", "mistral-large-4")
    monkeypatch.setattr(evaluation, "PRIVATE", tmp_path)
    monkeypatch.setattr(evaluation, "TASK_LEDGER", tmp_path / "shared-task-ledger.jsonl")
    return tmp_path


def instance(stage):
    if stage == "concept":
        raw = json.loads((FIXTURES / "concept_paper.json").read_text(encoding="utf-8"))
    elif stage == "draft":
        raw = json.loads((FIXTURES / "application_draft.json").read_text(encoding="utf-8"))
    else:
        raw = dict(strengths=["A source is available."], findings=[], missing_information=[],
            overall_assessment="Fictional review, not expert evidence.", uncertainties=["Unverified suggestions."])
    return CONTRACTS[stage].model_validate(raw)


def mock_http(monkeypatch, content, *, finish="stop", completion=200, reported="mistral-large-4", details=None):
    seen = []
    original = httpx2.Client
    def handler(request):
        seen.append(json.loads(request.content))
        count = len(seen)
        generated = content(seen[-1]) if callable(content) else content
        completed = completion(count) if callable(completion) else completion
        reason = finish(count) if callable(finish) else finish
        return httpx2.Response(200, json={"model": reported, "usage": dict(prompt_tokens=100,
            completion_tokens=completed, total_tokens=100 + completed, **(details or {})),
            "choices": [{"finish_reason": reason, "message": {"content": generated}}]})
    def client(**kwargs):
        old = kwargs.pop("transport", None)
        if old:
            old.close()
        return original(transport=httpx2.MockTransport(handler), **kwargs)
    monkeypatch.setattr(httpx2, "Client", client)
    return seen


@pytest.mark.parametrize("stage", ["concept", "draft", "review"])
def test_professional_stage_has_separate_schema_explicit_reasoning_and_sufficient_ceiling(isolated, monkeypatch, stage):
    data = instance(stage)
    seen = mock_http(monkeypatch, data.model_dump_json())
    events = []
    client = MistralPlanningClient(CloudConsent(True, True), before_request=lambda row: events.append("reserve"),
        after_request=lambda row, reply: events.append(row))
    result = client.generate(stage, "Fictional source", response_model=CONTRACTS[stage])
    assert result.data == data and result.finish_reason == "stop" and len(seen) == 1
    assert seen[0]["max_tokens"] == SETTINGS[stage].max_tokens
    assert seen[0]["reasoning_effort"] == "high" and seen[0]["stream"] is False
    assert seen[0]["response_format"]["json_schema"]["schema"] == CONTRACTS[stage].model_json_schema()
    assert events[0] == "reserve" and events[1]["status"] == "valid"
    assert events[1]["http_status"] == 200 and events[1]["usage"]["completion_tokens"] == 200
    if stage == "review":
        assert "never a rewritten proposal" in seen[0]["messages"][0]["content"]


@pytest.mark.parametrize("finish,content,code", [
    ("length", "", "incomplete"), (None, "{}", "incomplete"),
    ("stop", "", "invalid_json"), ("stop", "{}", "invalid_schema"),
    ("stop", '{"value": NaN}', "invalid_json"),
])
def test_incomplete_or_invalid_is_logged_once_and_never_accepted(isolated, monkeypatch, finish, content, code):
    seen = mock_http(monkeypatch, content, finish=finish)
    records = []
    client = MistralPlanningClient(CloudConsent(True, True), after_request=lambda row, reply: records.append(row))
    with pytest.raises(CloudError) as error:
        client.generate("concept", "Fictional", CONTRACTS["concept"])
    assert error.value.code == code and len(seen) == len(records) == 1
    assert records[0]["status"] == "failed"


def test_reasoning_is_not_final_json_and_only_numeric_diagnostics_are_retained(isolated, monkeypatch):
    data = instance("concept")
    content = [{"type": "thinking", "thinking": SECRET}, {"type": "text", "text": data.model_dump_json()}]
    mock_http(monkeypatch, content, details={"completion_tokens_details": {"reasoning_tokens": 120},
        "prompt_tokens_details": {"cached_tokens": 8}, "untrusted_field": SECRET})
    client = MistralPlanningClient(CloudConsent(True, True))
    assert client.generate("concept", "Fictional", CONTRACTS["concept"]).data == data
    assert client.last_record["reasoning_tokens"] == 120 and client.last_record["cached_input_tokens"] == 8
    assert client.last_record["thinking_chunks_present"] is True
    assert SECRET not in json.dumps(client.last_record) and SECRET not in client.last_reply.model_dump_json()


def test_valid_json_at_reported_cap_still_fails_completion_safety(isolated, monkeypatch):
    mock_http(monkeypatch, instance("concept").model_dump_json(), completion=SETTINGS["concept"].max_tokens)
    with pytest.raises(CloudError, match="incomplete"):
        MistralPlanningClient(CloudConsent(True, True)).generate("concept", "Fictional", CONTRACTS["concept"])


def test_source_or_structural_promotions_do_not_pass_new_profile(isolated, monkeypatch):
    data = instance("draft")
    data.partner_roles[0].status = "provided"
    mock_http(monkeypatch, data.model_dump_json())
    client = MistralPlanningClient(CloudConsent(True, True))
    with pytest.raises(CloudError):
        client.generate("draft", "Fictional", CONTRACTS["draft"])
    assert client.last_record["unsupported_partner_role"] is True


@pytest.mark.parametrize("level", ["none", "minimal", "max", "xhigh", True])
def test_large4_unsupported_reasoning_rejected_before_http(isolated, level):
    with pytest.raises(ValueError):
        MistralTransport("mistral-large-4", CloudConsent(True, True)).complete([], {},
            temperature=.2, max_tokens=512, reasoning_effort=level)


@pytest.mark.parametrize("language", ["fi", "en"])
def test_input_preserves_every_user_field_without_forcing_one_chain_or_verified_status(language):
    source = evaluation.manifest()["dataset"]["cases"][0]["idea"]
    packet = json.loads(concept_input(ProjectIdea.model_validate(source), language))
    assert packet["original_idea"] == source and packet["output_language"] == language
    assert packet["source_provenance"]["partner_role_confirmation_recorded"] is False


@pytest.mark.parametrize("budget", ["0", "-1", "5.01", "NaN", "Infinity", "not-money", True])
def test_invalid_budget_rejected_without_any_file_or_call(isolated, budget):
    with pytest.raises(ValueError):
        evaluation.BudgetLedger(budget)
    assert not list(isolated.iterdir())


def test_budget_shared_between_runs_and_uncertain_charge_is_not_released(isolated):
    first = evaluation.BudgetLedger("5")
    record = dict(stage="draft", max_tokens=32768, status="failed", usage=None)
    first.reserve(record)
    paid = first.settle(record)
    assert paid["usage_known"] is False and paid["estimated_usd"] is None
    second = evaluation.BudgetLedger("5")
    second.reserve(record)
    third = evaluation.BudgetLedger("5")
    third.reserve(record)
    with pytest.raises(ValueError, match="Cumulative"):
        evaluation.BudgetLedger("5").reserve(record)
    assert first.balance(first._events()) <= 5


def test_usage_settles_accurately_including_failed_length_and_later_cannot_raise_lower_limit(isolated):
    ledger = evaluation.BudgetLedger("5", provider_limit="2")
    record = dict(stage="concept", max_tokens=16384, status="failed",
        usage=dict(prompt_tokens=3197, completion_tokens=4096, total_tokens=7293))
    ledger.reserve(record)
    result = ledger.settle(record)
    assert result["estimated_usd"] == "0.0108395"  # reasoning is already in completion; no double counting
    # A second oversized pending reservation plus the known charge cannot exceed earlier EUR2.
    more = evaluation.BudgetLedger("5")
    more.reserve(record)
    with pytest.raises(ValueError):
        evaluation.BudgetLedger("5").reserve(record)


def test_broken_ledger_fails_closed_and_keeps_evidence(isolated):
    evaluation.TASK_LEDGER.write_text('{"kind":"reservation"', encoding="utf-8")
    before = evaluation.TASK_LEDGER.read_bytes()
    with pytest.raises(ValueError):
        evaluation.BudgetLedger().reserve(dict(stage="draft", max_tokens=32768))
    assert evaluation.TASK_LEDGER.read_bytes() == before


def test_reservation_rejection_prevents_even_a_mock_request(isolated, monkeypatch):
    seen = mock_http(monkeypatch, instance("concept").model_dump_json())
    ledger = evaluation.BudgetLedger(".01")
    client = MistralPlanningClient(CloudConsent(True, True), before_request=ledger.reserve)
    with pytest.raises(ValueError, match="budget"):
        client.generate("concept", "Fictional", CONTRACTS["concept"])
    assert seen == []


def test_frozen_three_cases_rubric_and_no_api_preparation(isolated, monkeypatch):
    monkeypatch.delenv("MISTRAL_API_KEY")
    packet = evaluation.manifest()
    evaluation.verify(packet)
    assert len(packet["rubric"]["criteria"]) == 8
    assert [c["language"] for c in packet["dataset"]["cases"]] == ["fi", "en", "fi"]
    assert len(packet["dataset"]["cases"][1]["common_draft"]["work_packages"]) == 3
    assert packet["protocol"]["per_provider_nominal_requests"] == 12
    assert packet["protocol"]["model_default_change"] is False
    packet["dataset"]["cases"][0]["idea"]["partners"] = ["An injected partner"]
    with pytest.raises(ValueError):
        evaluation.verify(packet)
    assert not list(isolated.iterdir())


def test_no_existing_output_reused_and_outside_private_paths_rejected(isolated, monkeypatch):
    path = isolated / "existing"
    path.mkdir()
    with pytest.raises(FileExistsError):
        evaluation.Evaluator(evaluation.manifest(), path, "mistral")
    monkeypatch.delenv("MISTRAL_API_KEY")
    with pytest.raises(CloudError, match="unavailable"):
        evaluation.Evaluator(evaluation.manifest(), isolated / "new", "mistral")
    assert not (isolated / "new").exists()
    with pytest.raises(ValueError):
        evaluation.private_path(isolated.parent / "owner.sqlite3")


def test_blinded_package_has_no_model_metadata_and_scores_start_unassessed(isolated):
    packet = evaluation.manifest()
    sample = instance("draft").model_dump(mode="json")
    sample["generation_metadata"] = dict(provider="mistral", model="mistral-large-4", prompt_version="internal", finish_reason="stop", incomplete_output=False)
    left = dict(provider="local", plan_sha256=packet["sha256"], outcomes=[dict(case_id="A", generated_plan=sample)])
    right = dict(provider="mistral", plan_sha256=packet["sha256"], outcomes=[dict(case_id="A", generated_plan=sample)])
    target = evaluation.blinded_package(packet, left, right, isolated / "blind")
    raw = "\n".join(p.read_text(encoding="utf-8") for p in target.rglob("*.json"))
    assert "generation_metadata" not in raw and "mistral-large-4" not in raw
    assert "qwen3.5" not in raw and "provider" not in raw
    assert (isolated / "blind-PRIVATE-key.json").exists()
    forms = evaluation.load(target / "assessment-form.json")
    assert all(set(x["scores"]) == set(evaluation.CRITERIA) and set(x["scores"].values()) == {None} for x in forms)
    assert all(x["critical_failure"] is None for x in forms)


def test_common_review_prompt_excludes_expected_issues_and_other_models_answers():
    packet = evaluation.manifest()
    for case in packet["dataset"]["cases"]:
        idea = ProjectIdea.model_validate(case["idea"])
        draft = CONTRACTS["draft"].model_validate(case["common_draft"])
        text, _ = review_input(idea, draft, case["language"], reference_date=date(2026, 11, 15))
        assert "expected_checks" not in text and "correctly_identified" not in text
        assert "source_provenance" in text and "partner_confirmation_findings" in text


def test_only_one_identifiable_length_repair_is_allowed_and_both_attempts_are_charged(isolated, monkeypatch):
    seen = mock_http(monkeypatch, instance("concept").model_dump_json(),
        finish=lambda n: "length" if n == 1 else "stop",
        completion=lambda n: SETTINGS["concept"].max_tokens if n == 1 else 200)
    evaluator = evaluation.Evaluator(evaluation.manifest(), isolated / "repair", "mistral", allow_repair=True)
    result = evaluator.generate("A", "concept", "Fictional input")
    assert result == instance("concept") and len(seen) == 2
    assert [r["max_tokens"] for r in seen] == [16384, 32768]
    assert [r["status"] for r in evaluator.attempts] == ["failed", "valid"]
    assert all(row["budget"]["usage_known"] for row in evaluator.attempts)
    assert len(evaluator.ledger._events()) == 4


def test_twice_truncated_job_stops_and_never_runs_third_attempt(isolated, monkeypatch):
    seen = mock_http(monkeypatch, "", finish="length", completion=16384)
    evaluator = evaluation.Evaluator(evaluation.manifest(), isolated / "failed-repair", "mistral", allow_repair=True)
    with pytest.raises(CloudError):
        evaluator.generate("A", "concept", "Fictional input")
    assert len(seen) == len(evaluator.attempts) == 2


def test_complete_mock_workflow_leaves_all_projects_unapproved_and_no_automatic_export(isolated, monkeypatch):
    import sqlite3
    by_name = {model.__name__.lower(): stage for stage, model in CONTRACTS.items()}
    seen = mock_http(monkeypatch, lambda request: instance(by_name[request["response_format"]["json_schema"]["name"]]).model_dump_json())
    runner = evaluation.Evaluator(evaluation.manifest(), isolated / "complete", "mistral")
    result = runner.run()
    assert len(seen) == 12 and len(result["outcomes"]) == 3
    assert all(row["generated_plan"] and row["own_review"] and row["common_review"] and not row["errors"] for row in result["outcomes"])
    assert result["human_approval_performed"] is False and result["reliability_gate_met"] is False
    with sqlite3.connect(runner.output / "fictional-evaluation.sqlite3") as connection:
        assert connection.execute("select distinct state from projects").fetchall() == [("reviewed",)]
        assert connection.execute("pragma foreign_key_check").fetchall() == []
        inputs = [json.loads(row[0]) for row in connection.execute("select idea_json from projects")]
        assert sorted(x["title"] for x in inputs) == sorted(x["idea"]["title"] for x in runner.packet["dataset"]["cases"])
    assert all(row["professional_quality"] == "not_yet_assessed" for row in result["outcomes"])
    assert not list(runner.output.rglob("*.pdf")) and not list(runner.output.rglob("*.docx"))
    assert SECRET not in "\n".join(p.read_text(encoding="utf-8") for p in runner.output.rglob("*.json"))


def test_provider_quota_failure_stops_entire_run_without_retries(isolated, monkeypatch):
    original = httpx2.Client
    calls = []
    def denied(request):
        calls.append(1)
        return httpx2.Response(402, json={"message": SECRET})
    def factory(**kwargs):
        old = kwargs.pop("transport", None)
        if old:
            old.close()
        return original(transport=httpx2.MockTransport(denied), **kwargs)
    monkeypatch.setattr(httpx2, "Client", factory)
    runner = evaluation.Evaluator(evaluation.manifest(), isolated / "quota", "mistral", allow_repair=True)
    result = runner.run()
    assert len(calls) == len(result["attempts"]) == 1
    assert result["outcomes"][0]["errors"][0]["code"] == "billing_required"
    assert result["attempts"][0]["budget"]["usage_known"] is False


def test_application_opt_in_keeps_qwen_and_legacy_default_and_one_cloud_request(isolated, monkeypatch):
    from hankeluotsi.mistral_client import MistralClient, select_client
    from hankeluotsi.draft_workflow import StageClient
    from hankeluotsi.llm_client import LLMClient
    monkeypatch.delenv("HANKELUOTSI_MISTRAL_PROFILE", raising=False)
    assert isinstance(select_client("mistral", consent=CloudConsent(True, True)), MistralClient)
    monkeypatch.setenv("HANKELUOTSI_MISTRAL_PROFILE", "professional-v1")
    assert isinstance(select_client("mistral", consent=CloudConsent(True, True)), MistralPlanningClient)
    assert isinstance(select_client("local"), LLMClient)
    seen = mock_http(monkeypatch, instance("draft").model_dump_json())
    result = StageClient("mistral", CloudConsent(True, True)).generate("draft", "Fictional", CONTRACTS["draft"])
    assert len(seen) == 1 and seen[0]["max_tokens"] == 32768
    assert result.prompt_version == "mistral_professional_draft_v5"


def test_unknown_local_finish_keeps_actual_candidate_for_inspection_but_is_not_success(isolated):
    from hankeluotsi.llm_client import GenerationResult
    client = SimpleNamespace(generate=lambda *args, **kwargs: GenerationResult(stage="draft", model="fictional-local",
        prompt_version="draft_workflow_v4", data=instance("draft"), finish_reason="unknown", incomplete_output=True))
    runner = evaluation.Evaluator(evaluation.manifest(), isolated / "unknown", "local", client=client)
    with pytest.raises(ValueError, match="Unknown or incomplete"):
        runner.generate("A", "draft", "Fictional idea and concept")
    saved = evaluation.load(runner.output / "unaccepted-candidates/A-draft.json")
    assert saved["completion_verified"] is False and saved["accepted"] is False
    assert runner.attempts[0]["first_attempt_success"] is False
    assert runner.last_candidate == instance("draft").model_dump(mode="json")


def test_server520_after_valid_draft_preserves_case_checkpoint_and_marks_partial(isolated, monkeypatch):
    original = httpx2.Client
    calls = []
    by_name = {model.__name__.lower(): stage for stage, model in CONTRACTS.items()}
    def handler(request):
        body = json.loads(request.content)
        calls.append(body)
        if len(calls) == 7:
            return httpx2.Response(520, json={"message": SECRET})
        stage = by_name[body["response_format"]["json_schema"]["name"]]
        return httpx2.Response(200, json={"model": "mistral-large-4", "usage": dict(prompt_tokens=100, completion_tokens=200, total_tokens=300),
            "choices": [{"finish_reason": "stop", "message": {"content": instance(stage).model_dump_json()}}]})
    def factory(**kwargs):
        previous = kwargs.pop("transport", None)
        if previous:
            previous.close()
        return original(transport=httpx2.MockTransport(handler), **kwargs)
    monkeypatch.setattr(httpx2, "Client", factory)
    runner = evaluation.Evaluator(evaluation.manifest(), isolated / "server520", "mistral", allow_repair=True)
    result = runner.run()
    assert len(calls) == 7 and result["status"] == "partial"
    assert result["completed_workflow_cases"] == ["A"] and result["not_started_case_ids"] == ["C"]
    checkpoint = evaluation.load(runner.output / "B-outcome.json")
    assert checkpoint["generated_plan"] is not None and checkpoint["own_review"] is None
    assert checkpoint["errors"] == [{"path": "generated_workflow", "code": "service_unavailable"}]
    diagnostic = result["attempts"][-1]
    assert diagnostic["provider_diagnostic"]["http_status"] == 520
    assert diagnostic["budget"]["usage_known"] is False
    assert SECRET not in json.dumps(diagnostic)
    assert not (runner.output / "C-outcome.json").exists()


def test_partial_cli_is_explicit_and_returns_failure_status_without_model_calls(isolated, monkeypatch, capsys):
    plan = isolated / "plan.json"
    evaluation.write_new(plan, evaluation.manifest())
    monkeypatch.setattr(evaluation, "Evaluator", lambda *args, **kwargs: SimpleNamespace(run=lambda: {
        "status": "partial", "completed_workflow_cases": ["A"]}))
    with pytest.raises(SystemExit) as ended:
        evaluation.main(["run", "--plan", str(plan), "--output", str(isolated / "output"), "--provider", "local", "--fictional-only"])
    assert ended.value.code == 1
    assert "partial: 1/3 cases completed" in capsys.readouterr().out

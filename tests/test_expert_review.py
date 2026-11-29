"""No model calls: exercise the expert experiment with frozen fictional controls."""

from copy import deepcopy
from datetime import date, datetime
import json
from pathlib import Path
import sqlite3
import tempfile
from unittest.mock import Mock

import httpx2 as httpx
import pytest

from hankeluotsi import expert_review as e, mistral_client as m
from hankeluotsi.model_quality import Reply, Usage


KEY = "fictional-expert-credential-never-real"
DATE = date(2026, 11, 14)


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv("MISTRAL_API_KEY", KEY)
    monkeypatch.setenv("MISTRAL_MODEL", e.MODEL)
    monkeypatch.setattr(sqlite3, "connect", Mock(side_effect=AssertionError("Expert evaluator must never open SQLite")))


@pytest.fixture
def artifacts():
    # New ignored test evidence only; do not remove/replace earlier experiments.
    private_root = e.ROOT / ".benchmark-private"
    private_root.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix="expert-offline-test-", dir=private_root))


@pytest.fixture
def plan():
    return e.build_plan("S2", "en", DATE)


def response():
    return json.loads((e.ROOT / "tests/fixtures/expert_review_response_v1.json").read_text(encoding="utf-8"))["response"]


def reply(payload=None, **kwargs):
    return Reply(text=json.dumps(response() if payload is None else payload), reported_model=e.MODEL,
        finish_reason=kwargs.pop("finish_reason", "stop"), **kwargs)


def wire(monkeypatch, payload=None, *, finish="stop", status=200, exception=None):
    requests = []
    def handle(request):
        requests.append(request)
        if exception:
            raise exception
        body = {"model": e.MODEL, "choices": [{"finish_reason": finish,
            "message": {"content": json.dumps(response() if payload is None else payload)}}],
            "usage": {"prompt_tokens": 400, "completion_tokens": 500, "total_tokens": 900}}
        return httpx.Response(status, json=body if status == 200 else {"error": KEY})
    monkeypatch.setattr(m.httpx, "HTTPTransport", lambda **kwargs: httpx.MockTransport(handle))
    return requests


def run(plan, output):
    return e.run_mistral(plan, output, authorize_one_paid_call=True, confirm_fictional=True, accept_unknown_cost=True)


@pytest.mark.parametrize("case_id", ["S1", "S2", "S3"])
@pytest.mark.parametrize("language", ["fi", "en"])
def test_frozen_plan_preparation_is_offline_identical_for_comparison_and_bounded(case_id, language, artifacts, monkeypatch):
    monkeypatch.delenv("MISTRAL_API_KEY")
    monkeypatch.delenv("MISTRAL_MODEL")
    send = Mock(side_effect=AssertionError("No network during preparation"))
    monkeypatch.setattr(httpx.Client, "send", send)
    plan = e.prepare(case_id, language, DATE, artifacts / "plan.json")
    e.verify_plan(plan)
    assert plan["status"] == "not_run" and plan["qwen_comparison"]["status"] == "not_run"
    assert plan["request"]["model"] == "mistral-large-4" and plan["request_count_limit"] == 1
    assert plan["request"]["max_tokens"] == 8192 and plan["automatic_retries"] == 0
    assert plan["request_bytes"] <= e.MAX_REQUEST_BYTES
    assert plan["input_tokens"] is None and plan["estimated_cost"] is None
    assert plan["request"]["response_format"]["json_schema"]["schema"] == e.ExpertResponse.model_json_schema()
    assert KEY not in json.dumps(plan) and "headers" not in plan["request"]
    assert "human_confirmation" in e.INSTRUCTIONS and "one WP".lower() in e.INSTRUCTIONS.lower()
    send.assert_not_called()
    before = (artifacts / "plan.json").read_bytes()
    with pytest.raises(ValueError, match="exists"):
        e.prepare(case_id, language, DATE, artifacts / "plan.json")
    assert (artifacts / "plan.json").read_bytes() == before


def test_successful_mocked_single_request_copies_source_retains_evidence_and_never_approves(plan, artifacts, monkeypatch):
    requests = wire(monkeypatch)
    original = deepcopy(plan)
    result = run(plan, artifacts / "result")
    assert len(requests) == 1
    assert str(requests[0].url) == m.ENDPOINT
    assert requests[0].headers["Authorization"] == "Bearer " + KEY
    assert json.loads(requests[0].content) == plan["request"]
    assert result["status"] == "candidate_ready" and result["first_attempt_success"]
    assert result["usage"] == {"prompt_tokens": 400, "completion_tokens": 500, "total_tokens": 900}
    assert result["reported_model"] == e.MODEL and result["response_complete"]
    assert result["human_quality_scores"] is None and result["estimated_cost"] is None
    evaluation = result["evaluation"]
    assert evaluation["original_idea"] == original["source"]["original_idea"]
    assert evaluation["original_draft"] == original["source"]["original_draft"]
    assert evaluation["candidate_status"] == "unapproved_proposal"
    assert len(evaluation["proposed_draft"]["work_packages"]) == 1
    assert all(role["status"] in ("proposed", "unknown") for role in evaluation["proposed_draft"]["partner_roles"])
    assert evaluation["review"]["findings"][0]["evidence_quote"] in e.evidence_text(
        e.ApplicationDraft.model_validate(original["source"]["original_draft"]), "longer_term_impact")
    assert KEY not in json.dumps(result)
    assert (artifacts / "result/unapproved-candidate.json").is_file()
    assert plan == original


@pytest.mark.parametrize("finish", ["length", "model_length", None, "tool_calls", "error"])
def test_incomplete_outputs_retain_usage_but_no_candidate_or_automatic_retry(plan, artifacts, monkeypatch, finish):
    requests = wire(monkeypatch, finish=finish)
    result = run(plan, artifacts / "run")
    assert result["status"] == "incomplete" and not result["first_attempt_success"]
    assert result["finish_reason"] == (finish or "unknown") and result["usage"]["completion_tokens"] == 500
    assert len(requests) == 1 and not (artifacts / "run/unapproved-candidate.json").exists()


@pytest.mark.parametrize("kind", ["missing_domain", "duplicate_domain", "provided_role", "invented_metadata",
    "wrong_domain_evidence", "wrong_review_evidence", "missing_change", "extra_change", "unknown_field", "broken_reference",
    "invented_date", "invented_budget"])
def test_invalid_schema_evidence_changes_and_reference_contracts_are_rejected(plan, artifacts, monkeypatch, kind):
    payload = response()
    if kind == "missing_domain": payload["domains"].pop()
    elif kind == "duplicate_domain": payload["domains"][-1] = payload["domains"][0]
    elif kind == "provided_role": payload["candidate"]["partner_roles"][0]["status"] = "provided"
    elif kind == "invented_metadata":
        payload["candidate"]["generation_metadata"] = dict(provider="invented", model="invented", prompt_version="invented")
    elif kind == "wrong_domain_evidence": payload["domains"][0]["evidence_ids"] = ["E9999"]
    elif kind == "wrong_review_evidence": payload["review"]["findings"][0]["evidence_id"] = "E9999"
    elif kind == "missing_change": payload["changes"] = []
    elif kind == "extra_change": payload["changes"][0]["fields"].append("activities")
    elif kind == "unknown_field": payload["changes"][0]["fields"].append("budget")
    elif kind == "invented_date": payload["candidate"]["timeline"][0]["period"] = "2027-05-01"
    elif kind == "invented_budget": payload["candidate"]["project_summary"] = "Proposed budget EUR 100000"
    else:
        payload["candidate"]["activities"][0]["work_package_id"] = "WP99"
        payload["changes"][0]["fields"].append("activities")
    requests = wire(monkeypatch, payload)
    result = run(plan, artifacts / "run")
    assert result["status"] in {"invalid_schema", "invalid_source_or_changes", "invalid_candidate_structure"}
    assert result["human_quality_scores"] is None and not result["first_attempt_success"]
    assert len(requests) == 1 and "evaluation" not in result
    assert not (artifacts / "run/unapproved-candidate.json").exists()


@pytest.mark.parametrize("text", ["", "{", "NaN", "[]", '{"candidate": "wrong"}'])
def test_bad_json_and_invalid_response_never_form_proposals(plan, text):
    result = e.assess_reply(plan, Reply(text=text, finish_reason="stop"), provider="mistral", provenance="mock")
    assert result["status"] in ("invalid_json", "invalid_schema") and not result["first_attempt_success"]


@pytest.mark.parametrize("failure", ["timeout", "http400", "connection", "unexpected"])
def test_failures_are_sanitized_and_never_retried(plan, artifacts, monkeypatch, capsys, failure):
    if failure == "http400":
        requests = wire(monkeypatch, status=400)
    elif failure == "unexpected":
        call = Mock(side_effect=RuntimeError(KEY))
        monkeypatch.setattr(e.MistralTransport, "complete", call)
    else:
        exception = httpx.ReadTimeout(KEY) if failure == "timeout" else httpx.ConnectError(KEY)
        requests = wire(monkeypatch, exception=exception)
    result = run(plan, artifacts / "run")
    assert result["status"] == "request_failed" and result["usage"] is None
    assert KEY not in json.dumps(result) and KEY not in capsys.readouterr().out
    assert len(requests) == 1 if failure != "unexpected" else call.call_count == 1
    assert not (artifacts / "run/unapproved-candidate.json").exists()


@pytest.mark.parametrize("problem", ["consent", "fictional", "cost", "model", "key", "existing_path", "outside_path", "tampered_plan"])
def test_preconditions_fail_before_transport_or_file_replacement(plan, artifacts, monkeypatch, problem):
    call = Mock(side_effect=AssertionError("Preconditions must prevent paid request"))
    monkeypatch.setattr(e.MistralTransport, "complete", call)
    flags = dict(authorize_one_paid_call=True, confirm_fictional=True, accept_unknown_cost=True)
    output = artifacts / "run"
    if problem == "consent": flags["authorize_one_paid_call"] = False
    elif problem == "fictional": flags["confirm_fictional"] = False
    elif problem == "cost": flags["accept_unknown_cost"] = False
    elif problem == "model": monkeypatch.setenv("MISTRAL_MODEL", "mistral-large-latest")
    elif problem == "key": monkeypatch.delenv("MISTRAL_API_KEY")
    elif problem == "existing_path":
        output.mkdir()
        (output / "prior-evidence.txt").write_text("Keep this evidence", encoding="utf-8")
    elif problem == "outside_path": output = e.ROOT / "forbidden-expert-output"
    else: plan["request"]["max_tokens"] = 1
    with pytest.raises((ValueError, e.CloudError)):
        e.run_mistral(plan, output, **flags)
    call.assert_not_called()
    if problem == "existing_path": assert (output / "prior-evidence.txt").read_text() == "Keep this evidence"


def test_offline_qwen_import_uses_same_frozen_contract_and_does_not_claim_live_observation(plan, artifacts, monkeypatch):
    monkeypatch.setattr(e.MistralTransport, "complete", Mock(side_effect=AssertionError("Offline import sent a request")))
    path = artifacts / "qwen-reply.json"
    path.write_text(json.dumps(dict(text=json.dumps(response()), reported_model="fictional-qwen-instance", finish_reason="stop")), encoding="utf-8")
    result = e.import_reply(plan, path, artifacts / "import", "qwen")
    assert result["status"] == "candidate_ready" and result["requested_model"] == "qwen3.5-4b"
    assert result["provenance"] == "owner_import_unverified" and result["latency_seconds"] is None
    assert result["human_quality_scores"] is None and result["first_attempt_success"] is None
    assert result["attempt_count"] is None and (artifacts / "import/comparison.md").is_file()


def test_cli_prepare_needs_no_credentials_and_missing_live_authorization_cannot_run(artifacts, monkeypatch, capsys):
    monkeypatch.delenv("MISTRAL_API_KEY")
    path = artifacts / "plan.json"
    assert e.main(["prepare", "--case", "S2", "--language", "fi", "--reference-date", "2026-11-14", "--output", str(path)]) == 0
    assert "No call made" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        e.main(["run-mistral", "--plan", str(path), "--output", str(artifacts / "run")])
    assert not (artifacts / "run").exists()


def test_nonfictional_input_unknown_language_and_implicit_date_are_not_accepted():
    for args in [("custom-project", "en", DATE), ("S2", "sv", DATE), ("S2", "fi", datetime.now())]:
        with pytest.raises(ValueError): e.build_plan(*args)


def test_import_rejects_headers_and_invalid_usage(plan, artifacts):
    path = artifacts / "bad.json"
    path.write_text(json.dumps({"text": KEY, "headers": {"Authorization": KEY}}), encoding="utf-8")
    with pytest.raises(ValueError): e.import_reply(plan, path, artifacts / "headers", "mistral")
    path = artifacts / "usage.json"
    path.write_text(json.dumps({"text": json.dumps(response()), "finish_reason": "stop", "usage": {"completion_tokens": -1}}), encoding="utf-8")
    with pytest.raises(ValueError): e.import_reply(plan, path, artifacts / "bad-usage", "mistral")
    result = e.assess_reply(plan, reply(usage=Usage(completion_tokens=9000)), provider="mistral", provenance="mock")
    assert result["status"] == "invalid_usage"

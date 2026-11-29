"""Offline review-only controls; historical counters reproduced without live files."""

from copy import deepcopy
from datetime import date
import json
from pathlib import Path
import sqlite3
import tempfile
from unittest.mock import Mock

import httpx2 as httpx
import pytest

from hankeluotsi import expert_review as old, expert_review_compact as c, mistral_client as m
from hankeluotsi.model_quality import Reply, Usage, digest


DATE = date(2026, 11, 14)
KEY = "fictional-compact-test-secret-never-real"


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv("MISTRAL_API_KEY", KEY)
    monkeypatch.setenv("MISTRAL_MODEL", old.MODEL)
    monkeypatch.setattr(sqlite3, "connect", Mock(side_effect=AssertionError("Review-only tool must never access SQLite")))


@pytest.fixture
def artifacts():
    private_root = old.ROOT / ".benchmark-private"
    private_root.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix="compact-expert-offline-test-", dir=private_root))


@pytest.fixture
def plan():
    return c.build_plan("S2", "fi", DATE)


def response(plan):
    evidence = next(e for e in plan["source"]["evidence_catalogue"]["entries"] if e["reference"] == "longer_term_impact")
    return {"schema_version": "expert_review_compact_response_v1",
        "summary": "Hand-authored offline control, not a model-quality result.",
        "considered_domains": list(old.DOMAINS), "not_assessed": [], "findings": [{
            "domain": "impact_proportionality", "evidence_ids": [evidence["evidence_id"]],
            "weakness": "The economic promise lacks a recorded pathway beyond the short workshop.",
            "why_it_matters": "Delivery may not support the claimed scale.",
            "recommendation": "Narrow the pilot claim or identify an evidenced support and follow-up mechanism.",
            "human_confirmation": "Confirm reach, delivery resources and follow-up ownership.", "severity": "major"}],
        "uncertainties": ["Supplied fictional statements were not independently verified."]}


def reply(plan, *, text=None, finish="stop", tokens=1000):
    return Reply(text=json.dumps(response(plan)) if text is None else text,
        reported_model=old.MODEL, finish_reason=finish,
        usage=Usage(prompt_tokens=2000, completion_tokens=tokens, total_tokens=2000 + tokens))


def wire(monkeypatch, plan, *, finish="stop", tokens=1000, status=200, exception=None):
    calls = []
    def handle(request):
        calls.append(request)
        if exception: raise exception
        body = {"model": old.MODEL, "choices": [{"finish_reason": finish,
            "message": {"content": json.dumps(response(plan))}}],
            "usage": {"prompt_tokens": 2000, "completion_tokens": tokens, "total_tokens": 2000 + tokens}}
        return httpx.Response(status, json=body if status == 200 else {"error": KEY})
    monkeypatch.setattr(m.httpx, "HTTPTransport", lambda **kwargs: httpx.MockTransport(handle))
    return calls


def run(plan, output):
    return c.run_mistral(plan, output, authorize_one_paid_call=True, confirm_fictional=True, accept_unknown_cost=True)


def test_historical_live_length_receipt_is_diagnosed_without_parsing_or_rewriting_missing_text(artifacts, monkeypatch):
    plan = old.build_plan("S2", "fi", DATE)
    receipt = {"version": old.VERSION, "plan_sha256": plan["plan_sha256"],
        "provenance": "single_live_transport_reply", "status": "incomplete",
        "requested_model": old.MODEL, "reported_model": old.MODEL, "finish_reason": "length",
        "usage": {"prompt_tokens": 6987, "completion_tokens": 8192, "total_tokens": 15179},
        "json_valid": None, "pydantic_valid": None, "latency_seconds": 149.92924519997905}
    result_path, plan_path = artifacts / "original-result.json", artifacts / "original-plan.json"
    old._write_new(result_path, receipt)
    old._write_new(plan_path, plan)
    before = result_path.read_bytes(), plan_path.read_bytes()
    monkeypatch.setattr(c, "MistralTransport", Mock(side_effect=AssertionError("Offline diagnosis sent a request")))
    diagnosis = c.diagnose_saved(result_path, plan_path)
    assert diagnosis["api_request_succeeded"] is True and diagnosis["likely_cause"] == "output_token_limit"
    assert diagnosis["output_token_limit_reached"] is True
    assert diagnosis["usage"] == receipt["usage"] and diagnosis["reported_model"] == old.MODEL
    assert not diagnosis["json_validation_attempted"] and not diagnosis["schema_validation_attempted"]
    assert not diagnosis["raw_response_available"]
    assert before == (result_path.read_bytes(), plan_path.read_bytes())
    receipt["plan_sha256"] = "wrong"
    other = artifacts / "mismatch.json"
    old._write_new(other, receipt)
    with pytest.raises(ValueError): c.diagnose_saved(other, plan_path)


@pytest.mark.parametrize("case", ["S1", "S2", "S3"])
@pytest.mark.parametrize("language", ["fi", "en"])
def test_compact_plan_is_smaller_review_only_and_does_not_read_configuration_or_call_models(case, language, monkeypatch):
    monkeypatch.setattr(c, "check_configuration", Mock(side_effect=AssertionError("Offline preparation read credentials")))
    monkeypatch.setattr(c, "MistralTransport", Mock(side_effect=AssertionError("Offline preparation sent a request")))
    plan = c.build_plan(case, language, DATE)
    c.verify_plan(plan)
    previous = old.build_plan(case, language, DATE)
    assert plan["request_bytes"] < previous["request_bytes"]
    assert plan["request"]["max_tokens"] == 4096 and plan["request_count_limit"] == 1
    assert plan["automatic_retries"] == 0 and plan["estimated_cost"] is None
    schema = plan["request"]["response_format"]["json_schema"]["schema"]
    assert "ApplicationDraft" not in schema.get("$defs", {}) and "candidate" not in schema["properties"]
    assert plan["source"]["original_idea"] == previous["source"]["original_idea"]
    assert plan["source"]["original_draft"] == previous["source"]["original_draft"]
    assert "SOURCE_PACKET" in plan["request"]["messages"][1]["content"]


@pytest.mark.parametrize("language", ["fi", "en"])
def test_frozen_saved_source_uses_exact_original_input_draft_and_partner_statuses(artifacts, language, monkeypatch):
    original = old.build_plan("S2", language, DATE)["source"]
    snapshot = {"fictional_only": True, "cases": [{"case_id": "FICTIONAL-LUOVAAI",
        "idea": original["original_idea"], "draft": original["original_draft"]}],
        "qwen_review": "DO NOT SEND THE OTHER MODEL ANSWER"}
    path = artifacts / "frozen.json"
    old._write_new(path, snapshot)
    before = path.read_bytes()
    monkeypatch.setattr(c, "check_configuration", Mock(side_effect=AssertionError("Preparation must not read credentials")))
    monkeypatch.setattr(c, "MistralTransport", Mock(side_effect=AssertionError("Preparation must not call a model")))
    plan = c.build_plan("FICTIONAL-LUOVAAI", language, DATE, source_snapshot=path)
    c.verify_plan(plan)
    assert plan["source"]["original_idea"] == snapshot["cases"][0]["idea"]
    assert plan["source"]["original_draft"] == snapshot["cases"][0]["draft"]
    text = plan["request"]["messages"][1]["content"]
    packet = json.loads(text.split("\nSOURCE_PACKET:\n")[1])
    assert packet["partner_statuses"] == [{"partner": p["partner"], "status": p["status"]}
        for p in snapshot["cases"][0]["draft"]["partner_roles"]]
    assert packet["source_packet_version"] == "compact_source_v2"
    assert "DO NOT SEND THE OTHER MODEL ANSWER" not in text
    assert path.read_bytes() == before and plan["request_count_limit"] == 1
    assert plan["request"]["max_tokens"] == 4096 and plan["automatic_retries"] == 0
    snapshot["cases"][0]["idea"]["title"] = "Changed frozen source"
    path.write_text(json.dumps(snapshot), encoding="utf-8")  # only this newly created test file
    with pytest.raises(ValueError, match="frozen plan changed"):
        c.verify_plan(plan)


@pytest.mark.parametrize("confirmation", [False, None, "yes", 1])
def test_saved_snapshot_requires_an_explicit_fictional_boolean(artifacts, confirmation):
    source = old.build_plan("S2", "fi", DATE)["source"]
    path = artifacts / "unconfirmed.json"
    old._write_new(path, {"fictional_only": confirmation, "cases": [{"case_id": "TEST",
        "idea": source["original_idea"], "draft": source["original_draft"]}]})
    with pytest.raises(ValueError, match="explicitly fictional"):
        c.build_plan("TEST", "fi", DATE, source_snapshot=path)


def test_snapshot_plan_runs_only_once_through_existing_transport_without_database_access(artifacts, monkeypatch):
    source = old.build_plan("S2", "fi", DATE)["source"]
    path = artifacts / "source.json"
    old._write_new(path, {"fictional_only": True, "cases": [{"case_id": "TEST",
        "idea": source["original_idea"], "draft": source["original_draft"]}]})
    plan = c.build_plan("TEST", "fi", DATE, source_snapshot=path)
    calls = wire(monkeypatch, plan)
    result = run(plan, artifacts / "mock-live-result")
    assert result["status"] == "review_ready" and len(calls) == 1
    assert result["attempt_count"] == 1 and result["automatic_retries"] == 0


@pytest.mark.parametrize("payload", [[], {"fictional_only": True, "cases": []},
    {"fictional_only": True, "cases": [{"case_id": "WRONG"}]}])
def test_malformed_or_mismatched_frozen_sources_cannot_prepare_a_request(artifacts, payload):
    path = artifacts / "invalid.json"
    old._write_new(path, payload)
    with pytest.raises(ValueError):
        c.build_plan("TEST", "fi", DATE, source_snapshot=path)


@pytest.mark.parametrize("finish,tokens", [("length", 4096), ("length", 1000), ("model_length", 4096), (None, 1000)])
def test_incomplete_finish_never_passes_even_when_json_and_schema_are_complete(plan, finish, tokens):
    result = c.assess_reply(plan, reply(plan, finish=finish, tokens=tokens), from_live_transport=True)
    assert result["status"] == "incomplete" and not result["first_attempt_success"]
    assert result["api_request_succeeded"] is True
    assert result["json_validation_attempted"] and result["schema_validation_attempted"]
    assert result["json_valid"] and result["pydantic_valid"] and result["source_evidence_valid"]
    assert "review" not in result and result["usage"]["completion_tokens"] == tokens
    assert result["completeness_cause"] == ("output_token_limit" if finish == "length" and tokens == 4096
        else "model_context_limit_reported" if finish == "model_length" else "finish_not_stop")


def test_partial_json_at_cap_records_safe_error_position_and_skipped_schema(plan):
    result = c.assess_reply(plan, reply(plan, finish="length", tokens=4096, text='{"summary":"' + KEY), from_live_transport=True)
    assert result["status"] == "incomplete" and result["output_token_limit_reached"]
    assert result["json_valid"] is False and not result["schema_validation_attempted"]
    assert result["pydantic_valid"] is None and set(result["json_error"]) == {"position", "line", "column"}
    assert result["final_text_characters"] > 0 and len(result["final_text_sha256"]) == 64
    assert KEY not in json.dumps(result)


def test_schema_failure_has_types_and_whitelisted_locations_but_no_provider_text_or_secret(plan):
    payload = response(plan)
    payload[KEY] = KEY
    result = c.assess_reply(plan, reply(plan, text=json.dumps(payload)), from_live_transport=True)
    assert result["status"] == "invalid_schema" and result["json_valid"]
    assert result["schema_validation_attempted"] and result["schema_error_count"] >= 1
    assert result["schema_errors"][0]["location"] == ["unknown_field"]
    assert KEY not in json.dumps(result)


@pytest.mark.parametrize("tokens,expected", [(1000, "review_ready"), (4096, "review_ready"), (4097, "invalid_usage")])
def test_stop_at_cap_can_be_complete_but_over_cap_usage_is_rejected(plan, tokens, expected):
    result = c.assess_reply(plan, reply(plan, tokens=tokens), from_live_transport=True)
    assert result["status"] == expected
    if expected == "review_ready":
        assert result["first_attempt_success"] and not result["truncated"]
        assert result["human_quality_scores"] is None and result["review_status"] == "advisory_unapproved"
        assert result["evidence"][0][0]["quote"] in plan["source"]["original_draft"]["longer_term_impact"]


@pytest.mark.parametrize("mutation", ["too_many_findings", "long_prose", "missing_domain", "duplicate_domain", "duplicate_finding", "wrong_evidence"])
def test_compact_output_limits_coverage_and_source_gates(plan, mutation):
    payload = response(plan)
    if mutation == "too_many_findings": payload["findings"] *= 4
    elif mutation == "long_prose": payload["findings"][0]["weakness"] = "x" * 161
    elif mutation == "missing_domain": payload["considered_domains"].pop()
    elif mutation == "duplicate_domain": payload["considered_domains"][-1] = payload["considered_domains"][0]
    elif mutation == "duplicate_finding": payload["findings"] *= 2
    else: payload["findings"][0]["evidence_ids"] = ["E9999"]
    result = c.assess_reply(plan, reply(plan, text=json.dumps(payload)), from_live_transport=True)
    assert result["status"] == ("invalid_source_evidence" if mutation == "wrong_evidence" else "invalid_schema")
    assert not result["first_attempt_success"] and "review" not in result


@pytest.mark.parametrize("text", ["", "{", "NaN", "null", "[]"])
def test_invalid_responses_are_safely_diagnosed(plan, text):
    result = c.assess_reply(plan, reply(plan, text=text), from_live_transport=True)
    assert result["status"] in ("invalid_json", "invalid_schema") and "review" not in result


def test_invalid_unicode_is_rejected_by_existing_transport_reply_contract(plan):
    with pytest.raises(ValueError): reply(plan, text="\ud800")


def test_actual_existing_transport_wire_contract_is_one_review_only_call(plan, artifacts, monkeypatch):
    calls = wire(monkeypatch, plan)
    before = deepcopy(plan)
    result = run(plan, artifacts / "run")
    assert len(calls) == 1 and json.loads(calls[0].content) == plan["request"]
    assert result["status"] == "review_ready" and result["exact_http_status"] is None
    assert KEY not in json.dumps(result)
    assert [p.name for p in (artifacts / "run").iterdir()] == ["result.json"]
    assert before == plan


@pytest.mark.parametrize("failure", ["timeout", "http400", "unexpected"])
def test_failed_requests_never_retry_or_expose_raw_errors(plan, artifacts, monkeypatch, failure):
    if failure == "unexpected":
        call = Mock(side_effect=RuntimeError(KEY))
        monkeypatch.setattr(c.MistralTransport, "complete", call)
    else:
        calls = wire(monkeypatch, plan, status=400 if failure == "http400" else 200,
            exception=httpx.ReadTimeout(KEY) if failure == "timeout" else None)
    result = run(plan, artifacts / "run")
    assert result["status"] in ("request_failed", "operation_failed")
    assert KEY not in json.dumps(result)
    assert len(calls) == 1 if failure != "unexpected" else call.call_count == 1
    assert result["usage"] is None and not result["first_attempt_success"]


def test_post_response_diagnostic_failure_retains_api_success_and_usage(plan, artifacts, monkeypatch):
    calls = wire(monkeypatch, plan)
    monkeypatch.setattr(c, "assess_reply", Mock(side_effect=RuntimeError(KEY)))
    result = run(plan, artifacts / "run")
    assert result["status"] == "operation_failed" and result["api_request_succeeded"] is True
    assert result["usage"]["completion_tokens"] == 1000 and result["finish_reason"] == "stop"
    assert len(calls) == 1 and KEY not in json.dumps(result)


@pytest.mark.parametrize("condition", ["consent", "fictional", "cost", "wrong_model", "old_plan", "existing_output", "outside_output"])
def test_live_preconditions_prevent_transport_and_artifact_overwrite(plan, artifacts, monkeypatch, condition):
    call = Mock(side_effect=AssertionError("Precondition failed to prevent live request"))
    monkeypatch.setattr(c.MistralTransport, "complete", call)
    args = dict(authorize_one_paid_call=True, confirm_fictional=True, accept_unknown_cost=True)
    output = artifacts / "run"
    if condition == "consent": args["authorize_one_paid_call"] = False
    elif condition == "fictional": args["confirm_fictional"] = False
    elif condition == "cost": args["accept_unknown_cost"] = False
    elif condition == "wrong_model": monkeypatch.setenv("MISTRAL_MODEL", "mistral-large-latest")
    elif condition == "old_plan": plan = old.build_plan("S2", "fi", DATE)
    elif condition == "existing_output": output.mkdir()
    else: output = old.ROOT / "forbidden-compact-output"
    with pytest.raises(ValueError): c.run_mistral(plan, output, **args)
    call.assert_not_called()


def test_cli_prepares_offline_and_requires_new_live_flags(artifacts, monkeypatch, capsys):
    monkeypatch.setattr(c, "check_configuration", Mock(side_effect=AssertionError("No config access in preparation")))
    path = artifacts / "plan.json"
    assert c.main(["prepare", "--case", "S2", "--language", "fi", "--reference-date", "2026-11-14", "--output", str(path)]) == 0
    assert "No call made" in capsys.readouterr().out
    assert c.main(["prepare", "--reference-date", "2026-11-14", "--output", str(path)]) == 2
    with pytest.raises(SystemExit): c.main(["run-mistral", "--plan", str(path), "--output", str(artifacts / "run")])

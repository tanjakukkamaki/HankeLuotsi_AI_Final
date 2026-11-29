"""Offline controls only. They are not Mistral output or model-quality evidence."""

from copy import deepcopy
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from hankeluotsi.expert_review_focus import FocusedReview, TOPICS, build_preview, validate_reply
from hankeluotsi.model_quality import digest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def snapshot():
    read = lambda name: json.loads((ROOT / "tests/fixtures" / name).read_text(encoding="utf-8"))
    return {"fictional_only": True, "cases": [{"case_id": "FICTIONAL-CONTROL",
        "idea": read("project_idea.json"), "draft": read("application_draft.json")}],
        "qwen_review": "OTHER MODEL ANSWER MUST NOT BE INCLUDED"}


def control(preview):
    evidence_id = preview["source_packet"]["evidence_catalogue"]["entries"][0]["evidence_id"]
    return {topic: {"evidence_id": evidence_id, "issue": "Hand-authored offline shape control, not a factual model assessment.",
        "next_step": "Human: verify this fictional source before making any planning decision."} for topic in TOPICS}


@pytest.mark.parametrize("language", ["en", "fi"])
def test_three_topic_preview_is_short_complete_advisory_and_does_not_change_source(snapshot, language):
    before = deepcopy(snapshot)
    preview = build_preview(snapshot, language=language)
    assert snapshot == before
    assert not preview["live_execution_available"] and preview["model_calls_made"] == 0
    assert preview["new_live_approval_required"] and preview["max_human_text_characters"] == 720
    assert preview["source_packet"]["original_idea"] == snapshot["cases"][0]["idea"]
    assert preview["source_hashes"]["draft"] == digest(snapshot["cases"][0]["draft"])
    assert not preview["source_packet"]["evidence_catalogue"]["partial"]
    assert set(preview["response_schema"]["properties"]) == set(TOPICS)
    assert preview["source_packet"]["partner_statuses"] == [{"partner": p["partner"], "status": p["status"]}
        for p in snapshot["cases"][0]["draft"]["partner_roles"]]
    assert "OTHER MODEL ANSWER" not in json.dumps(preview)
    result = validate_reply(preview, json.dumps(control(preview)), finish_reason="stop")
    assert isinstance(result, FocusedReview) and result.model_dump() == control(preview)


@pytest.mark.parametrize("finish", ["length", "model_length", "unknown", None, "tool_calls"])
def test_truncated_or_unknown_reply_rejected_even_when_json_is_valid(snapshot, finish):
    preview = build_preview(snapshot)
    with pytest.raises(ValueError, match="Incomplete"):
        validate_reply(preview, control(preview), finish_reason=finish)


@pytest.mark.parametrize("change", ["long_issue", "long_action", "empty", "multiline", "extra_summary", "missing_topic", "rewritten_draft", "unknown_evidence"])
def test_response_cannot_grow_into_a_full_report_or_lose_required_topics(snapshot, change):
    preview = build_preview(snapshot)
    payload = control(preview)
    if change == "long_issue": payload["partners"]["issue"] = "x" * 101
    elif change == "long_action": payload["scope"]["next_step"] = "x" * 141
    elif change == "empty": payload["ai_learning"]["issue"] = " "
    elif change == "multiline": payload["partners"]["issue"] = "First\nSecond"
    elif change == "extra_summary": payload["summary"] = "Not part of this format"
    elif change == "missing_topic": payload.pop("ai_learning")
    elif change == "rewritten_draft": payload["scope"]["candidate"] = snapshot["cases"][0]["draft"]
    else: payload["partners"]["evidence_id"] = "E99"
    with pytest.raises((ValueError, ValidationError)):
        validate_reply(preview, payload, finish_reason="stop")


def test_exact_text_bound_and_tampered_preview(snapshot):
    preview = build_preview(snapshot)
    payload = control(preview)
    for row in payload.values():
        row.update(issue="x" * 100, next_step="y" * 140)
    result = validate_reply(preview, payload, finish_reason="stop")
    assert sum(len(row.issue) + len(row.next_step) for row in (result.partners, result.scope, result.ai_learning)) == 720
    preview["instructions"] = "Tampered"
    with pytest.raises(ValueError, match="design changed"):
        validate_reply(preview, payload, finish_reason="stop")


@pytest.mark.parametrize("confirmation", [False, None, "yes", 1])
def test_fictional_confirmation_must_be_boolean_true(snapshot, confirmation):
    snapshot["fictional_only"] = confirmation
    with pytest.raises(ValueError, match="fictional"):
        build_preview(snapshot)


def test_partial_source_is_refused_instead_of_implying_missing_content(snapshot):
    snapshot["cases"][0]["draft"]["project_summary"] = "Fictional long source sentence. " * 12
    with pytest.raises(ValueError, match="complete source excerpts"):
        build_preview(snapshot)

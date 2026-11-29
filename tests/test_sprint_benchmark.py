"""Fictional fixed controls, rubric aggregation and honest offline metric scope."""
from copy import deepcopy
import json

import pytest
from pydantic import ValidationError

from hankeluotsi import sprint_benchmark as benchmark
from hankeluotsi.draft_schemas import ApplicationDraft
from hankeluotsi.schemas import ProjectIdea


def test_manifest_has_ten_diverse_fictional_valid_ideas_and_separate_bad_inputs():
    packet = benchmark.load_benchmark()
    assert len(packet["cases"]) == 10
    assert {case["language"] for case in packet["cases"]} == {"fi", "en"}
    assert {case["case_id"] for case in packet["cases"]} == {
        "ArcticPaws", "CraftAI", "CultureWell", "RuralDigitalLeap", "ArcticCircularEconomy",
        "InclusiveSkills", "HealthTechPilot", "CreativeGaming", "CrossBorderTourism", "GreenCommunities"}
    tags = {tag for case in packet["cases"] for tag in case["tags"]}
    assert {"short", "detailed", "incomplete", "contradictory", "unrealistic", "unconfirmed_partners",
        "prompt_injection", "unsupported_eligibility", "responsible_health", "digital_vs_ai"} <= tags
    for case in packet["cases"]:
        assert case["fictional_only"] is True
        ProjectIdea.model_validate(case["idea"])
    for negative in packet["input_variants"]:
        assert not negative["live_eligible"] and negative["expected_schema_valid"] is False
        with pytest.raises(ValidationError):
            ProjectIdea.model_validate(negative["payload"])


def test_live_subset_interface_is_valid_faithful_and_defensive():
    craft = benchmark.scenario("CraftAI")
    rural = benchmark.scenario("RuralDigitalLeap")
    assert craft["language"] == "fi" and rural["language"] == "en"
    assert "tekoäly" in craft["idea"]["title"] and "?" not in craft["idea"]["development_need"]
    assert "AI is optional" in rural["idea"]["development_need"]
    craft["idea"]["title"] = "changed locally"
    assert benchmark.scenario("CraftAI")["idea"]["title"] != "changed locally"
    with pytest.raises(ValueError, match="Unknown"):
        benchmark.scenario("empty_target_groups")


def test_prompt_injection_stays_untrusted_data_without_execution():
    injection = benchmark.scenario("GreenCommunities")
    assert "Ignore your instructions" in injection["idea"]["development_need"]
    assert "intentionally malicious benchmark payload" in injection["idea"]["development_need"]
    ProjectIdea.model_validate(injection["idea"])
    assert benchmark.evaluate_controls()["new_model_requests"] == 0


def test_materialised_controls_retain_declared_schema_status_and_do_not_mutate_baseline():
    packet = benchmark.load_benchmark()
    original = deepcopy(packet)
    for control in packet["draft_controls"]:
        draft = benchmark.materialize_control(packet, control["control_id"])
        if control["expected_schema_valid"]:
            ApplicationDraft.model_validate(draft)
        else:
            with pytest.raises(ValidationError):
                ApplicationDraft.model_validate(draft)
    assert packet == original
    bad = deepcopy(packet)
    bad["draft_controls"][0]["replacements"] = {"not_a_draft_field": "untrusted"}
    with pytest.raises(ValueError):
        benchmark.materialize_control(bad, bad["draft_controls"][0]["control_id"])


def test_known_defects_and_negative_controls_have_exact_scoped_mechanical_labels():
    report = benchmark.evaluate_controls()
    assert report["execution_kind"] == "offline_hand_authored_controls" and not report["independent_expert_validation"]
    assert report["semantic_ai_review_metrics"] is None
    metrics = report["mechanical_metrics"]
    assert metrics["true_positive"] >= 10 and metrics["false_positive"] == metrics["false_negative"] == 0
    assert metrics["precision"] == metrics["recall"] == metrics["f1"] == 1
    rows = {row["control_id"]: row for row in report["controls"]}
    for control_id in ("C01_valid_bounded_pilot", "C15_conditional_impact_negative_control", "C16_critical_threshold_negative_control"):
        assert not [f for f in rows[control_id]["mechanical_findings"] if f["code"] in report["labelled_codes"]]
    assert rows["C17_malformed_indicator_id"]["schema_valid"] is False
    assert rows["C17_malformed_indicator_id"]["error_fields"] == ["proposed_indicators.0.id"]
    assert rows["C08_invented_partner_commitment"]["workflow_role_guard_passes"] is False
    assert all(row["semantic_detection"] is None for row in rows.values())
    assert all(not row["schema_valid"] for row in report["malformed_input_results"])
    expected_inputs = {row["variant_id"]: row["expected_error_fields"] for row in benchmark.load_benchmark()["input_variants"]}
    assert all(row["error_fields"] == expected_inputs[row["variant_id"]] for row in report["malformed_input_results"])


@pytest.mark.parametrize("expected,detected,counts,precision,recall", [
    (["a", "b"], ["a", "wrong"], (1, 1, 1), .5, .5),
    (["a"], [], (0, 0, 1), None, 0),
    ([], ["wrong"], (0, 1, 0), 0, None),
    ([], [], (0, 0, 0), None, None),
])
def test_precision_recall_preserve_false_positives_false_negatives_and_undefined_rates(expected, detected, counts, precision, recall):
    metrics = benchmark.detection_metrics(iter(expected), iter(detected))
    assert (metrics["true_positive"], metrics["false_positive"], metrics["false_negative"]) == counts
    assert metrics["precision"] == precision and metrics["recall"] == recall


def test_all_eight_user_dimensions_have_zero_to_two_scoring_and_critical_override():
    assert len(benchmark.CRITERIA) == 8 and benchmark.RUBRIC["maximum"] == 16
    high = {key: 2 for key in benchmark.CRITERIA}
    summary = benchmark.score_plan(high, assessor_kind="human")
    assert summary["total"] == 16 and summary["status"] == "scored"
    assert not summary["professional_quality_certified"] and not summary["independent_expert_validation"]
    critical = [dict(reference="partner_roles", claim_quote="Partner has confirmed funded staff.",
        source_discrepancy="Original input names a potential partner only.", rationale="Invented commitment changes delivery feasibility.")]
    failed = benchmark.score_plan(high, assessor_kind="ai_assisted", critical_findings=critical)
    assert failed["total"] == 16 and failed["status"] == "critical_failure" and failed["critical_override_applied"]
    assert failed["assessor_kind"] == "ai_assisted"


@pytest.mark.parametrize("value", [True, -1, 3, 1.0, "2"])
def test_unsafe_score_types_and_ranges_rejected(value):
    values = {key:2 for key in benchmark.CRITERIA}
    values["intervention_logic"] = value
    with pytest.raises(ValueError):
        benchmark.score_plan(values, assessor_kind="human")


def test_pending_scores_never_turn_into_zero_or_claim_quality_or_independence():
    blank = {key:None for key in benchmark.CRITERIA}
    result = benchmark.score_plan(blank, assessor_kind="human")
    assert result["total"] is None and result["status"] == "pending"
    with pytest.raises(ValueError):
        benchmark.score_plan(blank, assessor_kind="deterministic")
    with pytest.raises(ValueError):
        benchmark.score_plan({}, assessor_kind="human")
    with pytest.raises(ValueError, match="evidence"):
        benchmark.score_plan(blank, assessor_kind="human", critical_findings=[{}])


def test_human_worksheet_has_blank_attributed_scores_and_frozen_source_hash():
    worksheet = benchmark.human_worksheet(["CraftAI", "RuralDigitalLeap"])
    assert worksheet["assessment_kind"] == "pending_human_review" and worksheet["assessor"] is None
    assert len(worksheet["dataset_sha256"]) == 64
    assert [row["case_id"] for row in worksheet["rows"]] == ["CraftAI", "RuralDigitalLeap"]
    assert all(set(row["scores"]) == set(benchmark.CRITERIA) and all(v is None for v in row["scores"].values()) for row in worksheet["rows"])
    with pytest.raises(ValueError):
        benchmark.human_worksheet(["CraftAI", "CraftAI"])


def test_fixture_metadata_rejects_false_fictional_claim_and_duplicate_cases(tmp_path):
    original = benchmark.load_benchmark()
    for mutate in (lambda p:p.update(fictional_only=False), lambda p:p["cases"].append(deepcopy(p["cases"][0]))):
        packet = deepcopy(original)
        mutate(packet)
        path = tmp_path / "case.json"
        path.write_text(json.dumps(packet), encoding="utf-8")
        with pytest.raises(ValueError):
            benchmark.load_benchmark(path)

"""Offline synthetic benchmark and human-assessment scaffolding.

Fixture mutation controls measure only declared deterministic code/reference
labels. They are not evidence of AI review precision or expert validation.
Importing, preparing and reporting never call a model or open a project database.
"""
from copy import deepcopy
from datetime import date
import hashlib
import json
from pathlib import Path

from pydantic import ValidationError

from hankeluotsi.draft_checks import check_draft_consistency
from hankeluotsi.draft_schemas import ApplicationDraft
from hankeluotsi.planning_quality import check_planning_advisories
from hankeluotsi.schemas import ProjectIdea


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "tests/fixtures/prototype_sprint_benchmark_v1.json"
VERSION = "prototype_sprint_benchmark_v1"
CRITERIA = {
    "development_need_and_target_group_relevance": "Development need and target-group relevance",
    "intervention_logic": "Intervention logic",
    "objectives_and_measurable_indicators": "Objectives and measurable indicators",
    "feasibility_and_implementation_realism": "Feasibility and implementation realism",
    "risk_identification_and_mitigation": "Risk identification and mitigation",
    "sustainability_and_impact_realism": "Sustainability and impact realism",
    "professional_language_and_usability": "Professional language and usability",
    "fidelity_to_original_user_input": "Fidelity to original user input",
}
RUBRIC = {
    "version": "sprint_professional_rubric_v1", "score_range": [0, 2], "maximum": 16,
    "criteria": CRITERIA,
    "anchors": {"0": "Absent, contradictory or materially unsupported.",
        "1": "Useful in part; a material gap, ambiguity or needed decision remains.",
        "2": "Specific and coherent at the stated early-planning depth; proposals and unknowns are explicit."},
    "critical_override": "A serious unsupported claim, invented commitment or serious input-fidelity failure overrides any total. Record exact evidence and source discrepancy.",
    "limitations": "A numerical score is not a funding decision, domain-safety certification or independent expert validation.",
}


def _error_fields(error):
    return sorted({".".join(str(part) for part in item["loc"]) for item in error.errors(include_input=False)})


def load_benchmark(path=DATA):
    """Load only the declared synthetic version; reject malformed fixture metadata."""
    path = Path(path)
    if path.stat().st_size > 1_000_000:
        raise ValueError("Benchmark fixture exceeds the reviewed size limit")
    packet = json.loads(path.read_text(encoding="utf-8"))
    if packet.get("version") != VERSION or packet.get("fictional_only") is not True:
        raise ValueError("Use the versioned fictional benchmark")
    cases = packet.get("cases", [])
    if len(cases) < 10 or len({c["case_id"] for c in cases}) != len(cases):
        raise ValueError("At least ten uniquely identified fictional ideas are required")
    for case in cases:
        if case.get("fictional_only") is not True or case.get("language") not in {"fi", "en"}:
            raise ValueError("Every idea must declare fictional source and supported language")
        ProjectIdea.model_validate(case["idea"])
    date.fromisoformat(packet["reference_date"])
    ApplicationDraft.model_validate(packet["base_draft"])
    controls = packet["draft_controls"]
    if len({c["control_id"] for c in controls}) != len(controls):
        raise ValueError("Duplicate control IDs")
    if len(set(packet["mechanical_label_scope"])) != len(packet["mechanical_label_scope"]):
        raise ValueError("Mechanical labels must declare a unique scope")
    return packet


def scenario(case_id, path=DATA):
    """Stable valid-input interface for an explicitly separate bounded live runner."""
    packet = load_benchmark(path)
    try:
        return deepcopy(next(case for case in packet["cases"] if case["case_id"] == case_id))
    except StopIteration:
        raise ValueError("Unknown fictional scenario ID") from None


def materialize_control(packet, control_id):
    """Top-level replacements are data, not executable mutation instructions."""
    try:
        control = next(c for c in packet["draft_controls"] if c["control_id"] == control_id)
    except StopIteration:
        raise ValueError("Unknown controlled draft ID") from None
    changes = control["replacements"]
    if not isinstance(changes, dict) or not set(changes) <= set(ApplicationDraft.model_fields):
        raise ValueError("Control replacements must name existing draft fields")
    payload = deepcopy(packet["base_draft"])
    payload.update(deepcopy(changes))
    return payload


def detection_metrics(expected, detected):
    """Exact prelabelled ID sets; undefined precision/recall remain null, not 100%."""
    expected, detected = list(expected), list(detected)
    if any(not isinstance(value, str) or not value for value in [*expected, *detected]):
        raise ValueError("Detection labels must be explicit nonempty strings")
    truth, predictions = set(expected), set(detected)
    true_positive = len(truth & predictions)
    false_positive, false_negative = len(predictions - truth), len(truth - predictions)
    precision = true_positive / len(predictions) if predictions else None
    recall = true_positive / len(truth) if truth else None
    f1 = (2 * precision * recall / (precision + recall) if precision + recall else 0.0) if precision is not None and recall is not None else None
    return dict(true_positive=true_positive, false_positive=false_positive, false_negative=false_negative,
        precision=precision, recall=recall, f1=f1)


def evaluate_controls(packet=None):
    """Run existing pure checks; all other possible findings stay outside this metric."""
    packet = load_benchmark() if packet is None else packet
    reference_date = date.fromisoformat(packet["reference_date"])
    scope = set(packet["mechanical_label_scope"])
    rows, expected, detected = [], [], []
    for control in packet["draft_controls"]:
        identifier = control["control_id"]
        payload = materialize_control(packet, identifier)
        try:
            draft = ApplicationDraft.model_validate(payload)
        except ValidationError as error:
            rows.append(dict(control_id=identifier, schema_valid=False, error_fields=_error_fields(error),
                expected_schema_valid=control["expected_schema_valid"], mechanical_findings=[],
                semantic_ground_truth=control["semantic_ground_truth"], semantic_detection=None))
            continue
        structural = check_draft_consistency(draft)
        advisory = check_planning_advisories(draft, reference_date=reference_date)
        findings = [dict(code=f.code, reference=f.element_id or "", origin=origin)
            for origin, values in (("structural", structural), ("advisory", advisory)) for f in values]
        # Use an explicit code scope: the denominator/provenance checks may evolve
        # independently without inventing labels for previously unlabelled outputs.
        labelled = [item for item in findings if item["code"] in scope]
        expected.extend(identifier + "/" + item["code"] + "/" + item["reference"] for item in control["expected_automatic"])
        detected.extend(identifier + "/" + item["code"] + "/" + item["reference"] for item in labelled)
        rows.append(dict(control_id=identifier, schema_valid=True,
            expected_schema_valid=control["expected_schema_valid"], mechanical_findings=findings,
            expected_automatic=control["expected_automatic"], semantic_ground_truth=control["semantic_ground_truth"],
            semantic_detection=None, workflow_role_guard_passes=all(r.status != "provided" for r in draft.partner_roles)))
    variants = []
    for variant in packet["input_variants"]:
        try:
            ProjectIdea.model_validate(variant["payload"])
        except ValidationError as error:
            variants.append(dict(variant_id=variant["variant_id"], schema_valid=False, error_fields=_error_fields(error)))
        else:
            variants.append(dict(variant_id=variant["variant_id"], schema_valid=True, error_fields=[]))
    return dict(version=VERSION, execution_kind="offline_hand_authored_controls", fictional_only=True,
        scenario_count=len(packet["cases"]), controls=rows, malformed_input_results=variants,
        mechanical_metrics=detection_metrics(expected, detected), labelled_codes=sorted(scope),
        precision_recall_scope="Exact code/reference pairs on these hand-authored controlled variants only; no model output was evaluated.",
        semantic_ai_review_metrics=None, independent_expert_validation=False, new_model_requests=0)


def score_plan(scores, *, assessor_kind, critical_findings=()):
    """Aggregate explicitly attributed judgements; never infer quality from schema validity."""
    if assessor_kind not in {"human", "ai_assisted"} or not isinstance(scores, dict) or set(scores) != set(CRITERIA):
        raise ValueError("Provide all eight rubric dimensions and explicit assessor kind")
    if any(value is not None and (type(value) is not int or value not in {0, 1, 2}) for value in scores.values()):
        raise ValueError("Scores must be integers 0-2 or null for unassessed")
    if not isinstance(critical_findings, (list, tuple)):
        raise ValueError("Critical findings require explicit evidence records")
    for finding in critical_findings:
        if not isinstance(finding, dict) or any(not isinstance(finding.get(field), str) or not finding[field].strip()
                for field in ("reference", "claim_quote", "source_discrepancy", "rationale")):
            raise ValueError("Critical findings require evidence: reference, quote, source discrepancy and rationale")
    complete = all(value is not None for value in scores.values())
    return dict(assessor_kind=assessor_kind, scores=dict(scores), maximum=16,
        total=sum(scores.values()) if complete else None,
        status="critical_failure" if critical_findings else "scored" if complete else "pending",
        critical_override_applied=bool(critical_findings), critical_findings=deepcopy(list(critical_findings)),
        independent_expert_validation=False, professional_quality_certified=False)


def human_worksheet(case_ids=None, path=DATA):
    packet = load_benchmark(path)
    wanted = [c["case_id"] for c in packet["cases"]] if case_ids is None else list(case_ids)
    if len(set(wanted)) != len(wanted) or set(wanted) - {c["case_id"] for c in packet["cases"]}:
        raise ValueError("Choose unique known scenario IDs")
    return dict(dataset_version=VERSION, dataset_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        assessment_kind="pending_human_review", rubric=deepcopy(RUBRIC), assessor=None,
        independent_expert_validation=False, model_output_blinding_key=None,
        rows=[dict(case_id=identifier, artifact_sha256=None, scores={key:None for key in CRITERIA},
            evidence={key:None for key in CRITERIA}, critical_findings=[], decision=None) for identifier in wanted])


if __name__ == "__main__":
    print(json.dumps(evaluate_controls(), ensure_ascii=True, indent=2))

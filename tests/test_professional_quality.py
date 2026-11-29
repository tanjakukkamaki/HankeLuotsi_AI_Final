"""Fictional professional controls: heuristic observations are never approval rules."""

import json
from copy import deepcopy
from datetime import date
from pathlib import Path

import pytest
from pydantic import ValidationError

from hankeluotsi.draft_checks import check_draft_consistency, validate_review_evidence
from hankeluotsi.draft_exporter import export_approved_idea_paper_pdf, export_approved_markdown
from hankeluotsi.draft_schemas import ApplicationDraft, ReviewReport
from hankeluotsi.draft_workflow import draft_input, review_input
from hankeluotsi.i18n import localize
from hankeluotsi.planning_quality import check_planning_advisories
from hankeluotsi.repository import ProjectRepository
from hankeluotsi.review_evidence import ReviewSelection, resolve_review_selection
from hankeluotsi.schemas import ConceptPaper, ProjectIdea


FIXTURE = Path(__file__).parent / "fixtures/professional_quality_scenarios_v1.json"
CASES = json.loads(FIXTURE.read_text(encoding="utf-8"))["cases"]
AS_OF = date(2026, 11, 14)


def draft(index=0):
    return ApplicationDraft.model_validate(deepcopy(CASES[index]["draft"]))


def observations(model):
    before = model.model_dump_json()
    values = check_planning_advisories(model, reference_date=AS_OF)
    assert model.model_dump_json() == before
    assert all(item.severity.value == "warning" for item in values)
    assert all(localize(item.message, "fi") != item.message for item in values)
    return values


@pytest.mark.parametrize("case", CASES, ids=lambda item: item["case_id"])
def test_three_fictional_controls_distinguish_link_integrity_from_professional_quality(case):
    model = ApplicationDraft.model_validate(case["draft"])
    ProjectIdea.model_validate(case["idea"])
    ConceptPaper.model_validate(case["concept"])
    assert check_draft_consistency(model) == []
    codes = {item.code for item in observations(model)}
    if case["case_id"] == "S2":
        assert codes == {"TIMELINE_YEARS_IN_PAST", "PARTNER_RESPONSIBILITY_UNCLEAR",
            "OUTPUT_MAY_DESCRIBE_OUTCOME", "INDICATOR_DENOMINATOR_UNCLEAR", "SCOPE_DELIVERY_NEEDS_JUSTIFICATION"}
    else:
        assert codes == set()


@pytest.mark.parametrize("value,expected", [
    ("provided", True), ("Proposed.", True), ("unknown", True), ("TBD", True), ("?", True),
    ("vahvistamatta", True), ("ehdotettu", True), ("Support", True),
    ("Proposed WP1 facilitator: deliver exercises and record assessments; confirm capacity.", False),
    ("Unknown owner; confirm who prepares the workshop booklet before implementation.", False),
])
def test_role_status_is_not_a_task_but_explicit_unknowns_are_not_placeholder_errors(value, expected):
    model = draft()
    model.partner_roles[0].role = value
    assert ("PARTNER_RESPONSIBILITY_UNCLEAR" in {item.code for item in observations(model)}) is expected


@pytest.mark.parametrize("period,expected", [
    ("Q3-Q4 2025", "TIMELINE_YEARS_IN_PAST"), ("Q1–Q2 2026", "TIMELINE_QUARTERS_IN_PAST"),
    ("Q3 2026", "TIMELINE_QUARTERS_IN_PAST"), ("Q4 2026", None),
    ("Q1-Q2 2027", None), ("Proposed months 1-3", None),
    ("Q4-Q1 2026", None),
    ("2026-11-13", "TIMELINE_DATES_IN_PAST"), ("2026-11-14", None),
    ("2025-12-01 to 2027-01-01", None),
])
def test_past_periods_use_explicit_reference_date_and_do_not_infer_relative_schedules(period, expected):
    model = draft()
    model.timeline[0].period = period
    assert {item.code for item in observations(model)} == ({expected} if expected else set())


@pytest.mark.parametrize("description,expected", [
    ("Trained participants with practical AI skills", True),
    ("Adoption of at least one new responsible AI practice per participant", True),
    ("Participants implement a safe AI-assisted practice", True),
    ("Osallistujien osaaminen paranee", True),
    ("Workshop exercise booklet and completed demonstration checklists", False),
    ("A written adoption guide for participating organisations", False),
])
def test_outcome_wording_is_not_silently_reclassified(description, expected):
    model = draft()
    model.outputs = [description]
    assert ("OUTPUT_MAY_DESCRIBE_OUTCOME" in {item.code for item in observations(model)}) is expected


def test_broad_scope_is_a_contextual_comparison_not_a_work_package_minimum():
    model = draft()
    model.longer_term_impact = "Improved regional competitiveness through the creative economy."
    assert "SCOPE_DELIVERY_NEEDS_JUSTIFICATION" in {item.code for item in observations(model)}
    model.longer_term_impact = "Regional competitiveness may improve; this is an uncertain hypothesis."
    assert observations(model) == []
    model.longer_term_impact = "Improved regional competitiveness through the creative economy."
    model.activities.append(model.activities[0].model_copy(update={"id": "A2",
        "description": "Proposed six-month mentored trial and follow-up evaluation."}))
    assert "SCOPE_DELIVERY_NEEDS_JUSTIFICATION" not in {item.code for item in observations(model)}
    # Absence of this deliberately narrow heuristic is not proof of proportionate scope.
    assert len(model.work_packages) == 1


def test_placeholder_and_duplicate_checks_remain_separate_from_structural_errors():
    model = draft()
    model.sustainability = "TBD"
    model.outputs *= 2
    assert check_draft_consistency(model) == []
    assert {item.code for item in observations(model)} == {"PLACEHOLDER_PLANNING_TEXT", "DUPLICATE_PLANNING_TEXT"}


def test_missing_partner_tasks_are_advisory_and_do_not_become_structural_errors():
    model = draft()
    model.partner_roles = []
    assert {item.code for item in observations(model)} == {"PARTNER_RESPONSIBILITY_MISSING"}
    assert all(item.severity.value != "error" for item in check_draft_consistency(model))


@pytest.mark.parametrize("language", ["en", "fi"])
def test_review_packet_and_selected_schema_require_critical_advisory_content_without_migration(language):
    model = draft(1)
    idea = ProjectIdea.model_validate(CASES[1]["idea"])
    text, catalog = review_input(idea, model, language, reference_date=AS_OF)
    packet = json.loads(text.split("\nSOURCE_PACKET:\n", 1)[1])
    assert "review_workflow_v6" in text
    assert "why it matters" in text and "human must confirm" in text and "generic praise" in text
    assert packet["planning_observations_version"] == "planning_advisories_v11"
    assert packet["scope_comparison_evidence"]["responsibilities"]
    assert packet["scope_comparison_evidence"]["measurement"]
    assert packet["contract_limits"] and packet["evidence_catalogue"] == catalog
    selection = ReviewSelection(strengths=["O1 has a linked activity; this does not prove feasibility."], findings=[dict(
        evidence_id=next(e["evidence_id"] for e in catalog["entries"] if e["reference"] == "longer_term_impact"),
        observation="The economic promise exceeds the recorded short workshop; delivery evidence is insufficient to justify that scale.",
        suggestion="Narrow the promise to a bounded pilot. A human must confirm reach, follow-up ownership and resources before making a regional claim.",
        severity="major")], missing_information=[], overall_assessment="Major scope and responsibility uncertainties remain.",
        uncertainties=["No independent feasibility assessment."])
    review = resolve_review_selection(model, selection, catalog, language=language)
    validate_review_evidence(model, review)
    assert set(review.findings[0].model_dump()) == {"reference", "evidence_quote", "observation", "suggestion", "severity"}
    assert "draft_workflow_v5" in draft_input(idea, ConceptPaper.model_validate(CASES[1]["concept"]), language, reference_date=AS_OF)
    duplicate = selection.model_dump()
    duplicate["findings"] *= 2
    with pytest.raises(ValidationError, match="identical"):
        ReviewSelection.model_validate(duplicate)


def test_new_advisories_do_not_reapprove_or_mutate_legacy_approved_snapshots(tmp_path):
    case = CASES[1]
    repo = ProjectRepository(tmp_path / "fictional.sqlite3")
    project = repo.create_project(case["idea"], operation_id="idea")
    repo.save_concept(project.project_id, case["concept"], operation_id="concept")
    repo.save_draft(project.project_id, draft(1), model_type=ApplicationDraft, operation_id="draft")
    review = ReviewReport(strengths=["Linked IDs only."], findings=[], missing_information=[],
        overall_assessment="Fictional legacy review fixture; not model evaluation.", uncertainties=["Unverified plan."])
    repo.save_review(project.project_id, review, model_type=ReviewReport, deterministic_findings=[], operation_id="review")
    approved = repo.approve_project(project.project_id, operation_id="historical-approval")
    database_before = repo.database_path.read_bytes()
    for language in ("fi", "en"):
        assert observations(draft(1))
        assert export_approved_idea_paper_pdf(repo, project.project_id, language=language).startswith(b"%PDF-")
        assert r"Q3\-Q4 2025" in export_approved_markdown(repo, project.project_id, language=language)
    assert repo.load_project(project.project_id) == approved
    assert repo.database_path.read_bytes() == database_before

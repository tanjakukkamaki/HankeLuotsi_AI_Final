import json
from datetime import date
from pathlib import Path

import pytest

from hankeluotsi.draft_checks import check_draft_consistency
from hankeluotsi.draft_exporter import export_approved_markdown
from hankeluotsi.draft_schemas import ApplicationDraft, ReviewReport
from hankeluotsi.draft_workflow import draft_input, review_input
from hankeluotsi.i18n import localize
from hankeluotsi.planning_quality import check_planning_advisories
from hankeluotsi.repository import ProjectRepository
from hankeluotsi.schemas import ConceptPaper, ProjectIdea


DATA = Path(__file__).parent / "fixtures"
AS_OF = date(2026, 11, 13)


def cases():
    return json.loads((DATA / "planning_quality_cases_v1.json").read_text(encoding="utf-8"))["cases"]


@pytest.mark.parametrize("case", cases(), ids=lambda case: case["case_id"])
def test_fixed_planning_fixtures_and_actual_versioned_source_packets(case):
    idea, concept, draft = (ProjectIdea.model_validate(case["idea"]), ConceptPaper.model_validate(case["concept"]),
        ApplicationDraft.model_validate(case["draft"]))
    assert check_draft_consistency(draft) == []  # a linked graph can still be a poor plan
    text = draft_input(idea, concept, case["language"], reference_date=AS_OF)
    assert "draft_workflow_v5" in text and AS_OF.isoformat() in text
    text, catalog = review_input(idea, draft, case["language"], reference_date=AS_OF)
    packet = json.loads(text.split("\nSOURCE_PACKET:\n", 1)[1])
    assert "review_workflow_v6" in text and "Never invent a duration" in text
    assert packet["scope_comparison_evidence"]["claims"] and packet["scope_comparison_evidence"]["delivery"]
    assert packet["evidence_catalogue"] == catalog and packet["planning_reference_date"] == AS_OF.isoformat()
    codes = {item["code"] for item in packet["planning_observations"]}
    if case["case_id"] in ("P03", "P04"):
        assert {"PARTNER_NAME_HAS_LABEL", "DUPLICATE_PARTNER_NAME", "TIMELINE_DATES_IN_PAST"} <= codes
    else:
        assert not codes


@pytest.mark.parametrize("period,expected", [
    ("Proposed months 1–6", set()), ("2026", set()), ("2024–2027", set()),
    ("2027-05-01", set()), ("2024-05-01, extension through 2027", set()),
    ("2024-05-01 to 2024-05-02", {"TIMELINE_DATES_IN_PAST"}),
    ("Toukokuu 2024", {"TIMELINE_YEARS_IN_PAST"}),
    ("2024-99-99", {"TIMELINE_INVALID_DATE"}),
])
def test_timeline_advisory_is_explicit_and_does_not_infer_relative_or_future_dates(period, expected):
    model = ApplicationDraft.model_validate(cases()[0]["draft"])
    model.timeline[0].period = period
    before = model.model_dump_json()
    observations = check_planning_advisories(model, reference_date=AS_OF)
    assert {item.code for item in observations} == expected
    assert all(item.severity.value == "warning" and localize(item.message, "fi") != item.message for item in observations)
    assert model.model_dump_json() == before


def test_advisories_do_not_change_stored_structural_checks_or_break_old_approved_exports(tmp_path):
    case = cases()[0]
    model = ApplicationDraft.model_validate(case["draft"])
    model.timeline[0].period = "2024-05-01"
    repo = ProjectRepository(tmp_path / "fictional.sqlite3")
    project = repo.create_project(case["idea"], operation_id="idea")
    repo.save_concept(project.project_id, case["concept"], operation_id="concept")
    repo.save_draft(project.project_id, model, model_type=ApplicationDraft, operation_id="draft")
    review = ReviewReport.model_validate_json((DATA / "review_report.json").read_text())
    repo.save_review(project.project_id, review, model_type=ReviewReport, deterministic_findings=[], operation_id="review")
    before = repo.approve_project(project.project_id, operation_id="old-human-approval")
    original = export_approved_markdown(repo, project.project_id)
    assert check_planning_advisories(model, reference_date=AS_OF)
    assert export_approved_markdown(repo, project.project_id) == original
    assert repo.load_project(project.project_id) == before


def test_reference_date_is_explicit_and_not_an_implicit_time_dependent_approval_rule():
    model = ApplicationDraft.model_validate(cases()[0]["draft"])
    with pytest.raises(ValueError):
        check_planning_advisories(model, reference_date="today")


def _draft():
    return ApplicationDraft.model_validate(cases()[0]["draft"])


def _observations(draft):
    before = draft.model_dump_json()
    observations = check_planning_advisories(draft, reference_date=AS_OF)
    assert draft.model_dump_json() == before
    assert all(item.severity.value == "warning" for item in observations)
    return observations


@pytest.mark.parametrize("description", ["Work package 1", "Työpaketti 1", "Implementation", "Toteutus"])
def test_generic_work_package_wording_is_an_explicit_heuristic(description):
    draft = _draft()
    draft.work_packages[0].description = description
    findings = _observations(draft)
    assert [item.code for item in findings] == ["WORK_PACKAGE_DESCRIPTION_GENERIC"]
    assert findings[0].element_id == "WP1" and "heuristic" in findings[0].message


def test_one_concrete_short_work_package_is_not_automatically_weak():
    draft = _draft()
    draft.work_packages[0].description = "Survey design"
    assert _observations(draft) == []
    assert check_draft_consistency(draft) == []


@pytest.mark.parametrize("output", ["Report", "Raportti", "TBD", "Tarkennetaan"])
def test_generic_deliverables_are_flagged_without_inventing_their_content(output):
    draft = _draft()
    draft.outputs = [output]
    findings = _observations(draft)
    assert {item.code for item in findings} == ({"OUTPUT_DESCRIPTION_GENERIC", "PLACEHOLDER_PLANNING_TEXT"}
        if output in ("TBD", "Tarkennetaan") else {"OUTPUT_DESCRIPTION_GENERIC"})
    assert "heuristic" in findings[0].message and findings[0].element_id == "outputs"


@pytest.mark.parametrize("output", ["Baseline survey report with the agreed skills checklist",
    "Lähtötilanteen kyselyraportti ja yhteisesti sovittu osaamisen tarkistuslista"])
def test_specific_deliverable_is_not_flagged_just_because_it_is_a_report(output):
    draft = _draft()
    draft.outputs = [output]
    assert _observations(draft) == []


def test_duplicate_descriptions_are_scoped_and_do_not_change_linked_identifiers():
    draft = _draft()
    draft.activities.append(draft.activities[0].model_copy(update={
        "id": "A2", "description": "  " + draft.activities[0].description.upper().rstrip(".") + "!"}))
    draft.outputs.append("  " + draft.outputs[0].upper() + ".")
    findings = [item for item in _observations(draft) if item.code == "DUPLICATE_PLANNING_TEXT"]
    assert {item.element_id for item in findings} == {"activities", "outputs"}
    assert next(item.related_ids for item in findings if item.element_id == "activities") == ("A1", "A2")
    assert draft.activities[1].objective_ids == ["O1"]


def test_similar_but_distinct_outputs_and_necessary_summary_repetition_do_not_trigger_duplicates():
    draft = _draft()
    draft.project_summary = draft.background_need
    draft.outputs = ["Baseline skills checklist", "Final skills checklist"]
    assert _observations(draft) == []


def test_identical_output_and_result_wording_requires_context_not_automatic_rewrite():
    draft = _draft()
    draft.outputs = [draft.expected_results[0].description]
    findings = _observations(draft)
    assert [item.code for item in findings] == ["OUTPUT_RESULT_TEXT_OVERLAP"]
    assert findings[0].related_ids == ("R1",)


@pytest.mark.parametrize("connector", [" to ", " – ", "—", " until "])
def test_reversed_explicit_ranges_are_detected_without_correcting_the_dates(connector):
    draft = _draft()
    draft.timeline[0].period = "2027-06-01" + connector + "2027-05-01"
    findings = _observations(draft)
    assert [item.code for item in findings] == ["TIMELINE_RANGE_REVERSED"]
    assert findings[0].related_ids == ("WP1",)


@pytest.mark.parametrize("period", ["2027-05-01 to 2027-06-01", "Proposed months 1–6",
    "Milestones mentioned: 2027-06-01 and 2027-05-01; order not specified"])
def test_dates_without_an_explicit_reversed_range_are_not_declared_conflicting(period):
    draft = _draft()
    draft.timeline[0].period = period
    assert _observations(draft) == []


def test_distinct_bare_periods_are_ambiguity_advisory_and_not_declared_invalid_overlap():
    draft = _draft()
    draft.timeline[0].period = "2027-01-01 to 2027-03-31"
    draft.timeline.append(draft.timeline[0].model_copy(update={"period": "2027-04-01 to 2027-06-30"}))
    findings = _observations(draft)
    assert [item.code for item in findings] == ["TIMELINE_MULTIPLE_PERIODS"]
    assert "intentional phases" in findings[0].message and "overlap alone is not an error" in findings[0].message


def test_labelled_phases_and_duplicate_same_ranges_are_not_inferred_schedule_conflicts():
    draft = _draft()
    draft.timeline[0].period = "Baseline: 2027-01-01 to 2027-03-31"
    draft.timeline.append(draft.timeline[0].model_copy(update={"period": "Practice: 2027-04-01 to 2027-06-30"}))
    assert _observations(draft) == []
    draft.timeline[0].period = draft.timeline[1].period = "2027-01-01 to 2027-03-31"
    assert _observations(draft) == []


@pytest.mark.parametrize("claim", ["All regional businesses will achieve sustained growth and employment gains.",
    "Transform the entire regional economy permanently.",
    "Koko alueen yritysten tuottavuus ja työllisyys paranevat pysyvästi."])
def test_broad_unqualified_impact_wording_is_heuristic_not_a_false_fact_judgment(claim):
    draft = _draft()
    draft.longer_term_impact = claim
    findings = _observations(draft)
    assert [item.code for item in findings] == ["IMPACT_CLAIM_NEEDS_EVIDENCE"]
    assert "does not prove the claim false" in findings[0].message


@pytest.mark.parametrize("claim", ["All regional businesses may benefit; this is a hypothesis.",
    "Koko alueen muutos on mahdollinen hypoteesi, jota tämä pilotti ei osoita.",
    "Support participants in testing their service offers."])
def test_qualified_impact_and_bounded_goals_are_not_treated_as_unsupported_facts(claim):
    draft = _draft()
    draft.longer_term_impact = claim
    assert _observations(draft) == []

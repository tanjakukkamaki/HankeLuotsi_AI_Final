"""Conservative prose/ID-based advisories and Mistral source-fidelity contracts."""
from datetime import date
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from hankeluotsi.consistency import FindingSeverity
from hankeluotsi.draft_checks import check_draft_consistency
from hankeluotsi.draft_schemas import ApplicationDraft
from hankeluotsi.mistral_client import CloudConsent
from hankeluotsi.mistral_planning import COMMON, CONTRACTS, PROMPT_VERSIONS, SETTINGS, STAGE_INSTRUCTIONS, MistralPlanningClient
from hankeluotsi.model_quality import Reply, Usage
from hankeluotsi.planning_quality import VERSION, check_planning_advisories


REFERENCE = date(2026, 11, 17)
DATA = Path(__file__).parent / "fixtures"


def draft():
    return ApplicationDraft.model_validate(json.loads((DATA / "application_draft.json").read_text(encoding="utf-8")))


def observations(candidate):
    original = candidate.model_dump_json()
    findings = check_planning_advisories(candidate, reference_date=REFERENCE)
    assert candidate.model_dump_json() == original
    assert all(item.severity == FindingSeverity.WARNING for item in findings)
    assert check_draft_consistency(candidate) == []
    return findings


def indicator(candidate, description, method):
    candidate.proposed_indicators[0].description = description
    candidate.proposed_indicators[0].measurement_method = method
    return candidate


@pytest.mark.parametrize("description,method", [
    ("Osoitettu tekoälylukutaito käytännön tehtävässä.", "Yksikkö: suoriutuneiden osallistujien osuus (%). Laskentasääntö: osallistuja suorittaa arviointitehtävän. Kriteeri: vähintään 3/4 kohtaa oikein. Ajankohta: ennen ja jälkeen koulutuksen."),
    ("Demonstrated AI literacy in a practical exercise.", "Unit: successful participants (%). Counting rule: complete a practical assessment. Criterion: at least 3/4 items correct. Timing: before and after training."),
])
def test_explicit_percentage_unit_needs_population_not_just_task_pass_threshold(description, method):
    candidate = indicator(draft(), description, method)
    findings = observations(candidate)
    assert [(f.code, f.element_id) for f in findings] == [("INDICATOR_DENOMINATOR_UNCLEAR", "I1")]


@pytest.mark.parametrize("method", [
    "Yksikkö: osallistujien osuus (%). Nimittäjä: kaikki alussa arvioidut osallistujat; keskeyttäneet säilyvät joukossa. Laskentasääntö: läpäisseet / kaikki alussa arvioidut. Kriteeri: 3/4 kohtaa oikein.",
    "Unit: participant success rate (%). Denominator: all initially assessed participants, including dropouts. Counting rule: successful participants / all initially assessed participants. Criterion: 3/4 correct items.",
    "Unit: score points. Criterion: identify 3/4 risks. Method: checklist assessment.",
])
def test_defined_population_and_plain_task_score_are_not_missing_population_findings(method):
    findings = observations(indicator(draft(), "Demonstrated task competence.", method))
    assert not findings


@pytest.mark.parametrize("method", [
    "Unit: successful participants (%). Counting rule: before / after training. Criterion: 3/4 correct.",
    "Yksikkö: osallistujien osuus (%). Laskentasääntö: ennen / jälkeen koulutuksen. Kriteeri: 3/4 oikein.",
    "Unit: %. Counting rule: pre-test / post-test. Timing: before and after the course.",
])
def test_labelled_before_after_axes_do_not_define_population_denominators(method):
    findings = observations(indicator(draft(), "Demonstrated competence.", method))
    assert [(f.code, f.element_id) for f in findings] == [("INDICATOR_DENOMINATOR_UNCLEAR", "I1")]


@pytest.mark.parametrize("timeline,method", [
    ("Valmisteluvaihe (kuukaudet 3-6) ja toteutusvaihe (kuukaudet 7-15) suhteessa hankkeen käynnistymiseen", "Yksikkö: määrä. Laskentasääntö: dokumentoidut toimenpiteet. Ajankohta: 6 kuukautta ja 12 kuukautta hankkeen käynnistymisestä."),
    ("Proposed months 3-6 for preparation and months 7-15 for delivery from project start.", "Unit: count. Counting rule: documented practices. Timing: months 6 and 12 from project start."),
])
def test_measurement_end_is_compared_with_structurally_linked_relative_delivery(timeline, method):
    candidate = indicator(draft(), "Number of documented practices.", method)
    candidate.timeline[0].period = timeline
    findings = observations(candidate)
    assert [(f.code, f.element_id, f.related_ids) for f in findings] == [
        ("INDICATOR_MEASUREMENT_BEFORE_DELIVERY_END", "I1", ("WP1",))]


@pytest.mark.parametrize("timeline,timing", [
    ("Months 1-15 from project start.", "Months 6, 12 and 15 from project start."),
    ("Kuukaudet 1-15 hankkeen käynnistymisestä.", "Kuukaudet 6 ja 18 hankkeen käynnistymisestä."),
    ("Months 1-15 from project start.", "Every 6 months from project start."),
    ("Kuukaudet 1-15 hankkeen käynnistymisestä.", "Puolivuosittain hankkeen käynnistymisestä."),
    ("Months 1-15 from project start.", "Before and after training."),
    ("Months 1-15 from project start.", "Months 6 and 12 after training."),
    ("Proposed months 1-15.", "Months 6 and 12 from project start."),
    ("2027-01-01 to 2028-03-01", "Months 6 and 12 from project start."),
    ("Months 1-15 from project start, revised in 2027.", "Months 6 and 12 from project start."),
    ("Months 1-15 from project start.", "Months 6 and 1200 from project start."),
])
def test_endline_recurring_and_incomparable_measurements_do_not_invent_timing_conflicts(timeline, timing):
    candidate = indicator(draft(), "Count of documented practices.", "Unit: count. Timing: " + timing)
    candidate.timeline[0].period = timeline
    assert not any(f.code == "INDICATOR_MEASUREMENT_BEFORE_DELIVERY_END" for f in observations(candidate))


def test_measurement_comparison_does_not_use_unrelated_later_work_package():
    candidate = indicator(draft(), "Count of documented practices.", "Unit: count. Timing: months 6 and 12 from project start.")
    candidate.timeline[0].period = "Months 1-12 from project start."
    candidate.work_packages.append(candidate.work_packages[0].model_copy(update={"id": "WP2"}))
    candidate.activities.append(candidate.activities[0].model_copy(update={"id": "A2", "work_package_id": "WP2"}))
    candidate.expected_results.append(candidate.expected_results[0].model_copy(update={"id": "R2", "activity_ids": ["A2"]}))
    candidate.proposed_indicators.append(candidate.proposed_indicators[0].model_copy(update={
        "id": "I2", "result_ids": ["R2"], "measurement_method": "Count documented practices at delivery end."}))
    candidate.timeline.append(candidate.timeline[0].model_copy(update={"work_package_id": "WP2", "period": "Months 1-18 from project start."}))
    assert not any(f.code == "INDICATOR_MEASUREMENT_BEFORE_DELIVERY_END" for f in observations(candidate))


@pytest.mark.parametrize("period,timing,warns", [
    ("Months 4–9", "Month 18 (6 months after training completion in month 9)", True),
    ("Kuukaudet 4–9", "Kuukausi 18 (6 kuukautta koulutuksen päättymisen jälkeen, päättyminen kuukaudella 9)", True),
    ("Months 4–9", "Month 15 (6 months after training completion in month 9)", False),
    ("Months 4–9", "Month 18 (6 months after training completion in month 12)", False),
    ("Months 4–9", "Month 18 (6 months after training completion)", False),
    ("Months 4–9", "Month 18", False),
    ("Months 4–9", "Month 18 (6 months after project completion)", False),
    ("Months 4–9 or 10–12", "Month 18 (6 months after training completion)", False),
])
def test_follow_up_requires_an_explicit_training_completion_month(period, timing, warns):
    candidate = indicator(draft(), "Count of documented practices.", "Unit: count. Timing: " + timing)
    candidate.timeline[0].period = period
    before = candidate.model_dump()
    findings = [(f.element_id, f.related_ids) for f in observations(candidate)
                if f.code == "INDICATOR_FOLLOW_UP_MONTH_MISMATCH"]
    assert findings == ([("I1", ())] if warns else [])
    assert candidate.model_dump() == before


@pytest.mark.parametrize("period,warns", [
    ("Month 18 (6 months after training completion in month 9)", True),
    ("Month 18 (6 months after training completion in month 12)", False),
    ("Months 10-15 for coaching, with final measurement at Month 18 (6 months after training completion, proposed)", False),
])
def test_timeline_row_follow_up_uses_only_an_explicit_completion_anchor(period, warns):
    candidate = indicator(draft(), "Count of documented practices.",
                          "Unit: count. Timing: 6 months after training completion.")
    candidate.timeline[0].period = period
    findings = [(f.element_id, f.related_ids) for f in observations(candidate)
                if f.code == "INDICATOR_FOLLOW_UP_MONTH_MISMATCH"]
    assert findings == ([("timeline", ("WP1",))] if warns else [])


@pytest.mark.parametrize("impact", [
    "Koko alueen yritysten käytännöt voi kehittää hankkeen jälkeen, jos myöhempi näyttö tukee sitä.",
    "Koko alueen yritysten käytännöt voivat parantua; vaikutusnäyttö on avoin kysymys.",
    "All regional businesses may benefit later if transfer and resources are confirmed.",
])
def test_conditional_impact_is_not_promoted_to_absolute_guarantee(impact):
    candidate = draft()
    candidate.longer_term_impact = impact
    assert not any(f.code == "IMPACT_CLAIM_NEEDS_EVIDENCE" for f in observations(candidate))


def test_narrow_warning_does_not_suppress_an_unqualified_absolute_impact_claim():
    candidate = draft()
    candidate.longer_term_impact = "The pilot guarantees permanent growth for all regional businesses."
    assert any(f.code == "IMPACT_CLAIM_NEEDS_EVIDENCE" for f in observations(candidate))


def test_professional_prompt_contract_preserves_unknowns_modality_and_measurement_context():
    assert VERSION == "planning_advisories_v11"
    assert "not evidence of absence" in COMMON and "not supplied" in COMMON
    assert "Do not attribute" in COMMON and "interviews or research absent" in COMMON
    assert "3/4 task" in STAGE_INSTRUCTIONS["draft"] and "linked delivery period" in STAGE_INSTRUCTIONS["draft"]
    assert "early-stage" in STAGE_INSTRUCTIONS["review"] and "not a guarantee" in STAGE_INSTRUCTIONS["review"]
    assert PROMPT_VERSIONS["review"] == "mistral_professional_review_v7"
    assert "one to five uncertainties" in STAGE_INSTRUCTIONS["review"]
    assert "only once, even if you considered multiple severities" in STAGE_INSTRUCTIONS["review"]
    assert [settings.max_tokens for settings in SETTINGS.values()] == [16384, 32768, 24576]
    assert all(settings.reasoning_effort == "high" and settings.timeout_seconds == 600 for settings in SETTINGS.values())


def test_supported_reported_alias_is_recorded_as_actual_model_not_requested_alias(monkeypatch):
    monkeypatch.setenv("MISTRAL_API_KEY", "fictional-planning-model-alias-test")
    monkeypatch.setenv("MISTRAL_MODEL", "mistral-large-4")
    payload = json.loads((DATA / "concept_paper.json").read_text(encoding="utf-8"))
    reply = Reply(text=json.dumps(payload), reported_model="mistral-large-4-0", finish_reason="stop",
        usage=Usage(prompt_tokens=100, completion_tokens=200, total_tokens=300))
    transport = SimpleNamespace(last_diagnostic={"http_status": 200}, complete=Mock(return_value=reply))
    client = MistralPlanningClient(CloudConsent(True, True), transport_factory=lambda *args, **kwargs: transport)
    result = client.generate("concept", "Fictional input", response_model=CONTRACTS["concept"])
    assert result.model == result.reported_model == "mistral-large-4-0"
    assert client.last_record["requested_model"] == "mistral-large-4"
    assert client.last_record["reported_model"] == "mistral-large-4-0"
    assert transport.complete.call_count == 1


@pytest.mark.parametrize("defect,error_type", [
    ("duplicate", "value_error"),
    ("extra", "extra_forbidden"),
    ("uncertainties", "too_long"),
])
def test_review_schema_rejection_records_only_error_categories(monkeypatch, defect, error_type):
    from hankeluotsi.mistral_client import CloudError

    monkeypatch.setenv("MISTRAL_API_KEY", "fictional-review-schema-test")
    monkeypatch.setenv("MISTRAL_MODEL", "mistral-large-4")
    finding = dict(evidence_id="E1", observation="Fictional observation.",
                   suggestion="Check the source.", severity="question")
    payload = dict(strengths=["Fictional strength."], findings=[finding],
                   missing_information=[], overall_assessment="Fictional review.",
                   uncertainties=["Unconfirmed."])
    if defect == "duplicate":
        payload["findings"].append({**finding, "severity": "minor"})
    elif defect == "extra":
        finding["unexpected-response-field"] = "unexpected-response-content"
    else:
        payload["uncertainties"] *= 6
    reply = Reply(text=json.dumps(payload), reported_model="mistral-large-4", finish_reason="stop")
    transport = SimpleNamespace(last_diagnostic={}, complete=Mock(return_value=reply))
    client = MistralPlanningClient(CloudConsent(True, True), transport_factory=lambda *args, **kwargs: transport)
    with pytest.raises(CloudError) as failure:
        client.generate("review", "Fictional input", response_model=CONTRACTS["review"])
    assert failure.value.code == "invalid_schema"
    assert client.last_record["json_valid"] is True
    assert client.last_record["schema_valid"] is False
    assert client.last_record["schema_error_types"] == [error_type]
    assert "unexpected-response" not in str(client.last_record)
    transport.complete.assert_called_once()



@pytest.mark.parametrize("language", ["en", "fi"])
@pytest.mark.parametrize("case", [
    "unconfirmed_anchor", "consistent_overlap", "participant_dates", "specified_later_completion",
    "second_phase", "no_training_relationship", "multiple_endlines", "cohort_dates", "indicator_timing_anchor",
])
def test_final_training_follow_up_asks_for_anchor_only_when_the_link_is_unclear(language, case):
    from hankeluotsi.i18n import localize

    candidate = draft()
    training = candidate.work_packages[0]
    if language == "en":
        description = "Training delivery phase. The workshops have proposed staffing."
        period = "Months 4–9 (proposed phase, following needs assessment)"
        final = "Months 7–15 for peer coaching, with final measurement at Month 18 (6 months after training completion, proposed)"
        participant = "Follow-up is measured separately for each participant. Training ends at different times."
        later = "Training ends in month 12."
        phase_cue = "Another training phase."
        cohorts = "The spring cohort finishes in month 9 and the autumn cohort finishes in month 12."
        indicator_timing = "Unit: count. Timing: 6 months after each business completes training."
        removed = "Months 7–15 for peer coaching, with final measurement at Month 18 (proposed)"
    else:
        description = "Koulutuksen toteutusvaihe. Työpajojen henkilöstöä ei ole vahvistettu."
        period = "Kuukaudet 4–9 (ehdotettu vaihe)"
        final = "Kuukaudet 7–15 vertaistukeen, loppumittaus kuukaudella 18 (6 kuukautta koulutuksen päättymisen jälkeen, ehdotettu)"
        participant = "Seuranta on osallistujakohtainen ja koulutuksen päättymisajat vaihtelevat."
        later = "Koulutus päättyy kuukaudella 12."
        phase_cue = "Lisäkoulutus on suunniteltu."
        cohorts = "Ryhmät päättävät koulutuksen eri kuukausina."
        indicator_timing = "Yksikkö: lukumäärä. Ajankohta: yrityskohtainen seuranta kuuden kuukauden kuluttua."
        removed = "Kuukaudet 7–15 vertaistukeen, loppumittaus kuukaudella 18 (ehdotettu)"
    training.description = description
    candidate.timeline[0].period = period
    follow_up = training.model_copy(update={"id": "WP2", "description": "Peer coaching and follow-up."})
    candidate.work_packages.append(follow_up)
    candidate.activities.append(candidate.activities[0].model_copy(update={"id": "A2", "work_package_id": "WP2"}))
    candidate.expected_results[0].activity_ids.append("A2")
    candidate.timeline.append(candidate.timeline[0].model_copy(update={"work_package_id": "WP2", "period": final}))
    if case == "consistent_overlap":
        candidate.timeline[-1].period = final.replace("18", "15")
    elif case == "participant_dates":
        candidate.timeline[-1].period += " " + participant
    elif case == "specified_later_completion":
        training.description += " " + later
    elif case == "second_phase":
        follow_up.description += " " + phase_cue
    elif case == "cohort_dates":
        training.description += " " + cohorts
    elif case == "indicator_timing_anchor":
        candidate.proposed_indicators[0].measurement_method = indicator_timing
    elif case == "no_training_relationship":
        candidate.timeline[-1].period = removed
    elif case == "multiple_endlines":
        candidate.timeline[-1].period += "; " + final.replace("18", "20")
    matches = [item for item in observations(candidate) if item.code == "TRAINING_FOLLOW_UP_ANCHOR_UNCLEAR"]
    assert [(item.element_id, item.related_ids) for item in matches] == (
        [("timeline", ("WP1", "WP2"))] if case == "unconfirmed_anchor" else [])
    if matches:
        message = localize(matches[0].message, language)
        assert ("osallistujan" if language == "fi" else "each participant") in message

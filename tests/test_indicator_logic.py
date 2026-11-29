"""Conservative FI/EN count/unit/formula observations; no model or data mutation."""
from datetime import date
import json
from pathlib import Path

import pytest

from hankeluotsi.draft_checks import check_draft_consistency
from hankeluotsi.draft_schemas import ApplicationDraft
from hankeluotsi.planning_quality import check_planning_advisories


def draft():
    return ApplicationDraft.model_validate(json.loads((Path(__file__).parent / "fixtures/application_draft.json").read_text(encoding="utf-8")))


def codes(candidate, reference="I1"):
    return {f.code for f in check_planning_advisories(candidate, reference_date=date(2026, 11, 15)) if f.element_id == reference}


@pytest.mark.parametrize("description,method", [
    ("Osallistujien osuus, joka osoittaa sovitun taidon.", "Yksikkö: %. Laskentasääntö: läpäisseiden määrä / kaikki arvioidut osallistujat. Kriteeri: 3/5 tunnistettua virhettä. Ajankohta: lopussa."),
    ("Osallistujien osuus, jolla on käytäntö käytössä.", "Yksikkö: %. Laskentasääntö: dokumentin omaavien määrä / kaikki osallistujat. Menetelmä: tarkistus."),
    ("Proportion demonstrating the criterion.", "Unit: %. Counting rule: successful participants / all assessed participants. Criterion: identify 3/5 errors."),
    ("Percentage with a tested practice.", "Counting rule: documented businesses ÷ all participating businesses. Timing: after the pilot."),
    ("Osallistujien osuus.", "Laskentasääntö: onnistuneiden määrä jaettuna kaikkien arvioitujen määrällä. Ajankohta: pilotin lopussa."),
])
def test_explicit_population_division_is_recognised_without_denominator_keyword(description, method):
    candidate = draft()
    candidate.proposed_indicators[0].description = description
    candidate.proposed_indicators[0].measurement_method = method
    assert "INDICATOR_DENOMINATOR_UNCLEAR" not in codes(candidate)


@pytest.mark.parametrize("method", ["Recognise 3/5 pitfalls in an exercise.", "Compare confidence before / after the workshop.",
    "Self-report survey only.", "Laskentasääntö: vastaajien määrä / ?.", "Laskentasääntö: vastaajien määrä / N/A."])
def test_skill_threshold_before_after_and_unknown_population_do_not_define_a_denominator(method):
    candidate = draft()
    candidate.proposed_indicators[0].description = "Percentage showing the skill."
    candidate.proposed_indicators[0].measurement_method = method
    assert "INDICATOR_DENOMINATOR_UNCLEAR" in codes(candidate)


@pytest.mark.parametrize("method", ["Denominator: unknown.", "Denominator: 0.", "Nimittäjä: tarkennetaan.",
    "Nimittäjä: ?.", "Denominator: all recruited participants."])
def test_a_denominator_label_does_not_verify_an_unknown_or_empty_population(method):
    candidate = draft()
    candidate.proposed_indicators[0].description = "Percentage showing the skill."
    candidate.proposed_indicators[0].measurement_method = method
    assert ("INDICATOR_DENOMINATOR_UNCLEAR" in codes(candidate)) is ("all recruited" not in method)


@pytest.mark.parametrize("description,method", [
    ("Käyttöön otettujen sovellusten määrä osallistuvissa yrityksissä.", "Yksikkö: lukumäärä yrityksiä, joissa on testattu käytäntö. Laskentasääntö: onnistuneiden yritysten määrä / kaikki osallistuneet yritykset. Kriteeri: dokumentoitu testi."),
    ("Number of tested applications in participating businesses.", "Unit: count of businesses. Counting rule: successful businesses / all participating businesses. Method: records."),
])
def test_two_independent_explicit_count_conflicts_are_flagged_without_changing_data(description, method):
    candidate = draft()
    candidate.proposed_indicators[0].description = description
    candidate.proposed_indicators[0].measurement_method = method
    before = candidate.model_dump_json()
    assert {"INDICATOR_UNIT_FORMULA_MISMATCH", "INDICATOR_COUNTED_ENTITY_DIFFERS"} <= codes(candidate)
    assert candidate.model_dump_json() == before
    assert not any(f.severity.value == "error" for f in check_draft_consistency(candidate))


@pytest.mark.parametrize("method", [
    "Unit: count of businesses. Denominator: recruited cohort. Counting rule: one complete record per business. Criterion: 3/5 tasks passed.",
    "Yksikkö: lukumäärä yrityksiä. Laskentasääntö: yksi hyväksytty tietue per yritys. Kriteeri: 3/5 tehtävää.",
    "Unit: applications per company. Counting rule: tested applications / all companies.",
    "Unit: %. Counting rule: successful companies / all assessed companies.",
])
def test_counts_with_context_denominators_and_explicit_rates_are_not_called_unit_conflicts(method):
    candidate = draft()
    candidate.proposed_indicators[0].description = "Number of businesses with a complete record."
    candidate.proposed_indicators[0].measurement_method = method
    assert "INDICATOR_UNIT_FORMULA_MISMATCH" not in codes(candidate)


@pytest.mark.parametrize("method,expected", [
    ("Unit: count. Counting rule: exactly 15 businesses enroll. "
     "Target: 24 of these same 15 businesses complete the pilot. Timing: after delivery.", True),
    ("Unit: count. Target: 24 of the same 15 enrolled businesses complete the pilot.", True),
    ("Unit: count. Target: 12 of these same 15 businesses complete the pilot.", False),
    ("Unit: count. Target: 15 of these same 15 businesses complete the pilot.", False),
    ("Unit: count. Counting rule: 15 businesses enroll in the pilot. "
     "Target: 24 businesses complete training across all cohorts.", False),
    ("Unit: count. Target: 24 completions among the same 15 enrolled businesses.", False),
    ("Unit: count. Target: 24 of these same 15–30 businesses complete the pilot.", False),
    ("Unit: count. Target: 24 of these same 15 businesses complete the pilot if enrollment expands.", False),
    ("Unit: %. Target: 24 of these same 15 businesses complete the pilot.", False),
    ("Unit: count. Criterion: 24 of these same 15 businesses complete the pilot.", False),
])
def test_impossible_count_requires_an_explicit_same_population_target(method, expected):
    candidate = draft()
    indicator = candidate.proposed_indicators[0]
    indicator.description = "Number of enrolled businesses that complete the pilot."
    indicator.measurement_method = method
    before = candidate.model_dump_json()
    findings = [f for f in check_planning_advisories(candidate, reference_date=date(2026, 11, 15))
                if f.code == "INDICATOR_TARGET_EXCEEDS_ELIGIBLE_POPULATION"]
    assert [(f.element_id, f.severity.value) for f in findings] == ([("I1", "warning")] if expected else [])
    assert check_draft_consistency(candidate) == []
    assert candidate.model_dump_json() == before


@pytest.mark.parametrize("result,output,expected", [
    ("Completed material flow maps for participating manufacturers.", "Completed material flow maps for each manufacturer, reviewed together.", True),
    ("Kirjalliset tilannekartoitukset kaikista osallistuvista yrityksistä.", "Kirjalliset tilannekartoitukset kaikista osallistuvista yrityksistä ja jatkokysymykset.", True),
    ("Participants can interpret a material map and justify their next step.", "Completed material flow maps for participating manufacturers.", False),
])
def test_repeated_opening_observation_distinguishes_literal_overlap_from_a_claim_of_outcome_adequacy(result, output, expected):
    candidate = draft()
    candidate.expected_results[0].description = result
    candidate.outputs = [output]
    assert ("RESULT_MAY_REPEAT_OUTPUT" in codes(candidate, "R1")) is expected



@pytest.mark.parametrize("method", [
    "Unit: count of businesses. Counting rule: attendance register / sign-in sheet.",
    "Unit: count of businesses. Counting rule: participant register / company list.",
    "Yksikkö: yritysten lukumäärä. Laskentasääntö: läsnäololista / osallistujarekisteri.",
])
def test_alternative_record_sources_are_not_population_divisions(method):
    candidate = draft()
    candidate.proposed_indicators[0].measurement_method = method
    assert "INDICATOR_UNIT_FORMULA_MISMATCH" not in codes(candidate)


ARCTIC_FOLLOW_UP = {
    "en": {
        "unit": "count of companies",
        "denominator": "companies that completed experiments (target 12)",
        "method": ("Unit: count of companies. Denominator: companies that completed experiments (target 12). "
                   "Criterion: provisional, to be confirmed. Method: follow-up survey asking whether the tested "
                   "workflow is still in use. Timing: 3 months after pilot end (month 15, AI-proposed follow-up)."),
        "narrative": ("Sustained adoption will be assessed with a follow-up survey at month 15 (AI-proposed timing) "
                      "asking whether the tested workflow is still in use; the proportion of the 12 companies that "
                      "completed experiments and still use the workflow at that point will be reported."),
        "other_population": ("companies that completed experiments", "all companies enrolled in the pilot"),
        "other_date": ("month 15", "month 18"),
        "separate_measure": ("the proportion", "separately, the proportion"),
        "proportion_unit": "percentage of eligible companies",
    },
    "fi": {
        "unit": "yritysten lukumäärä",
        "denominator": "kokeilun päättäneet yritykset (tavoite 12)",
        "method": ("Yksikkö: yritysten lukumäärä. Nimittäjä: kokeilun päättäneet yritykset (tavoite 12). "
                   "Kriteeri: alustava. Menetelmä: seurantakysely, jossa selvitetään, jatkuuko käyttö ja "
                   "testatun työnkulun käyttö jatkuu. Ajankohta: kuukautena 15 (ehdotettu)."),
        "narrative": ("Seurantakysely tehdään kuukautena 15 (ehdotettu); raportoidaan osuus 12 kokeilun "
                      "päättäneestä yrityksestä, jotka käyttävät edelleen testattua työnkulkua."),
        "other_population": ("kokeilun päättäneet yritykset", "kaikki pilottiin ilmoittautuneet yritykset"),
        "other_date": ("kuukautena 15", "kuukautena 18"),
        "separate_measure": ("raportoidaan osuus", "raportoidaan erikseen osuus"),
        "proportion_unit": "prosenttiosuus kohdejoukosta",
    },
}


@pytest.mark.parametrize("language", ["en", "fi"])
@pytest.mark.parametrize("case", [
    "same_follow_up", "no_denominator", "different_population", "different_cohort_size",
    "different_month", "separate_measure", "explicit_second_indicator", "unit_already_proportion",
])
def test_arctic_i4_requires_the_same_follow_up_measure_and_eligible_population(language, case):
    source = ARCTIC_FOLLOW_UP[language]
    candidate = draft()
    indicator = candidate.proposed_indicators[0].model_copy(update={"id": "I4", "measurement_method": source["method"]})
    candidate.proposed_indicators = [indicator]
    candidate.longer_term_impact = candidate.sustainability = source["narrative"]
    if case == "no_denominator":
        indicator.measurement_method = indicator.measurement_method.replace(source["denominator"], "unknown")
    if case == "different_population":
        indicator.measurement_method = indicator.measurement_method.replace(*source["other_population"])
    if case == "different_cohort_size":
        indicator.measurement_method = indicator.measurement_method.replace("12", "15")
    if case == "different_month":
        indicator.measurement_method = indicator.measurement_method.replace(*source["other_date"])
    if case == "separate_measure":
        candidate.longer_term_impact = candidate.sustainability = source["narrative"].replace(*source["separate_measure"])
    if case in {"explicit_second_indicator", "unit_already_proportion"}:
        ratio_method = source["method"].replace(source["unit"], source["proportion_unit"])
        if case == "explicit_second_indicator":
            candidate.proposed_indicators.append(indicator.model_copy(update={"id": "I5", "measurement_method": ratio_method}))
        else:
            indicator.measurement_method = ratio_method
    before = candidate.model_dump_json()
    findings = [(item.element_id, item.severity.value) for item in check_planning_advisories(
        candidate, reference_date=date(2026, 11, 28)) if item.code == "INDICATOR_REPORTED_UNIT_MISMATCH"]
    assert findings == ([("I4", "warning")] if case == "same_follow_up" else [])
    assert not any(item.code == "INDICATOR_REPORTED_UNIT_MISMATCH" for item in check_draft_consistency(candidate))
    assert candidate.model_dump_json() == before

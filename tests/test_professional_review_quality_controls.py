"""Offline request-contract controls inspired by reported Arctic/Northern issues.

Inputs, drafts and mocked review selections are authored controls. They do not
reproduce saved projects or measure a model's review accuracy.
"""

from datetime import date
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from hankeluotsi import mistral_planning
from hankeluotsi.draft_checks import validate_review_evidence
from hankeluotsi.draft_schemas import ApplicationDraft
from hankeluotsi.draft_workflow import review_input
from hankeluotsi.mistral_client import CloudConsent
from hankeluotsi.model_quality import Reply
from hankeluotsi.review_evidence import ReviewSelection, resolve_review_selection
from hankeluotsi.schemas import ProjectIdea


DATA = Path(__file__).parent / "fixtures"
REFERENCE_DATE = date(2026, 11, 27)


def _indicator(identifier, result, description, method):
    return dict(id=identifier, result_ids=[result], description=description, measurement_method=method)


def _arctic_controls(draft):
    draft["activities"].append({
        **draft["activities"][0], "id": "A2",
        "description": "Facilitate the practical exercise and collect the endline questionnaire.",
    })
    draft["expected_results"] = [
        dict(id="R3", activity_ids=["A2"], description="Participants demonstrate practical tool use."),
        dict(id="R4", activity_ids=["A2"], description="Participants can apply the practice independently."),
    ]
    draft["proposed_indicators"] = [
        _indicator("I3", "R3", "Participants who demonstrate practical ability.",
                   "Unit: count. Counting rule: participants who report that they can use the tool."),
        _indicator("I4", "R3", "Number of participants who complete the exercise.",
                   "Unit: count. Counting rule: successful participants divided by all assessed participants."),
    ]


def _northern_controls(draft):
    draft["expected_results"] = [
        dict(id="R2", activity_ids=["A1"], description="Participants improve the quality of their work."),
        dict(id="R3", activity_ids=["A1"], description="Participants perform daily tasks more efficiently."),
        dict(id="R4", activity_ids=["A1"], description="Participants use the practice on a sustained weekly basis."),
    ]
    draft["longer_term_impact"] = "If uptake continues, the practice could improve efficiency for participating businesses."
    draft["timeline"][0]["period"] = ("Proposed training in months 4–9; follow-up in month 18. "
                                      "The training completion date is unconfirmed.")
    draft["proposed_indicators"] = [
        _indicator("I2", "R2", "Improvement in the quality of participants' work.",
                   "Unit: count. Method: endline assessment against a quality rubric."),
        _indicator("I3", "R3", "Efficiency gains in daily tasks.",
                   "Unit: count. Method: number of distinct task categories reported by users."),
        _indicator("I4", "R4", "Sustained weekly use.",
                   "Unit: count. Method: users reporting use in one follow-up week. "
                   "Timing: Month 18 (6 months after training completion)."),
    ]


@pytest.mark.parametrize("prepare,expected_links,expected_advisory,citation,observation", [
    pytest.param(
        _arctic_controls,
        {("ACTIVITY_WITHOUT_RESULT", "A1", "warning"), ("RESULT_WITHOUT_INDICATOR", "R4", "warning")},
        ("INDICATOR_UNIT_FORMULA_MISMATCH", "I4", "warning"),
        "I3", "The questionnaire records self-report. It does not establish demonstrated ability.",
        id="arctic-analogue",
    ),
    pytest.param(
        _northern_controls, set(), None, "I4",
        "One follow-up week offers a snapshot of use. Sustained weekly use needs repeated observations.",
        id="northern-analogue",
    ),
])
def test_professional_review_receives_measurement_controls_and_preserves_evidence_contract(
    monkeypatch, prepare, expected_links, expected_advisory, citation, observation,
):
    idea = ProjectIdea.model_validate_json((DATA / "project_idea.json").read_text(encoding="utf-8"))
    draft_payload = json.loads((DATA / "application_draft.json").read_text(encoding="utf-8"))
    prepare(draft_payload)
    draft = ApplicationDraft.model_validate(draft_payload)
    idea_before, draft_before = idea.model_dump_json(), draft.model_dump_json()
    user_input, catalogue = review_input(idea, draft, "en", reference_date=REFERENCE_DATE, full_source=True)
    entry = next(item for item in catalogue["entries"] if item["reference"] == citation
                 and item["location"].endswith(".measurement_method"))
    mocked_selection = {
        "findings": [{"evidence_id": entry["evidence_id"], "observation": observation,
                      "suggestion": "Agree an observation method and window before making this claim.",
                      "severity": "question"}],
        "strengths": ["A proposed practice activity is recorded."],
        "missing_information": [],
        "overall_assessment": "Measurement is provisional.",
        "uncertainties": ["No independent assessment was performed."],
    }
    reply = Reply(text=json.dumps(mocked_selection), reported_model="mistral-large-4", finish_reason="stop")
    transport = SimpleNamespace(last_diagnostic={}, complete=Mock(return_value=reply))
    monkeypatch.setattr(mistral_planning, "check_configuration", lambda: "mistral-large-4")
    client = mistral_planning.MistralPlanningClient(
        CloudConsent(True, True), transport_factory=lambda *_args, **_kwargs: transport)
    result = client.generate("review", user_input, response_model=ReviewSelection)

    transport.complete.assert_called_once()
    messages, response_format = transport.complete.call_args.args
    assert [message["role"] for message in messages] == ["system", "user"]
    instruction = messages[0]["content"]
    for checkpoint in (
        "activity, result and indicator links", "comparable baseline and follow-up",
        "actual eligible population", "demonstrated ability from self-report", "direct measures from proxies",
        "observation period", "explicit completion event", "cited evidence, full draft and original idea",
    ):
        assert checkpoint in instruction
    packet = json.loads(messages[1]["content"].split("\nSOURCE_PACKET:\n", 1)[1])
    assert packet["original_idea"] == idea.model_dump(mode="json")
    assert packet["full_draft"] == draft.model_dump(mode="json", exclude={"generation_metadata"})
    assert packet["evidence_catalogue"] == catalogue
    assert {(item["code"], item["element_id"], item["severity"])
            for item in packet["deterministic_findings"]} == expected_links
    advisories = {(item["code"], item["element_id"], item["severity"])
                  for item in packet["planning_observations"]}
    if expected_advisory:
        assert expected_advisory in advisories
    else:
        assert "INDICATOR_FOLLOW_UP_MONTH_MISMATCH" not in {item[0] for item in advisories}
        impact = next(item for item in catalogue["entries"] if item["reference"] == "longer_term_impact")
        assert impact["quote"] == draft.longer_term_impact
        assert "Preserve conditional wording" in instruction
    assert response_format["json_schema"]["schema"] == ReviewSelection.model_json_schema()
    assert result.prompt_version == "mistral_professional_review_v7"
    review = resolve_review_selection(draft, result.data, catalogue)
    validate_review_evidence(draft, review)
    assert review.findings[0].reference == citation + ".measurement_method"
    assert review.findings[0].evidence_quote == entry["quote"]

    with pytest.raises(ValidationError):
        ReviewSelection.model_validate({**mocked_selection, "freeform_review": observation})
    unknown_finding = {**mocked_selection["findings"][0], "evidence_id": "E9999"}
    unsupported = ReviewSelection.model_validate({**mocked_selection, "findings": [unknown_finding]})
    with pytest.raises(ValueError, match="outside the supplied catalogue"):
        resolve_review_selection(draft, unsupported, catalogue)
    assert (idea.model_dump_json(), draft.model_dump_json()) == (idea_before, draft_before)

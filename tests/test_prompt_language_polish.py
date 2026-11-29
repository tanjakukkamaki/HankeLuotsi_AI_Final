"""Explicit document-language/source contracts; no live model or key access."""
from datetime import date
import json
from pathlib import Path

import pytest

from hankeluotsi.mistral_planning import (
    COMMON, CONTRACTS, MODELS, PROMPT_VERSIONS, SETTINGS, STAGE_INSTRUCTIONS,
    concept_input, draft_input,
)
from hankeluotsi.schemas import ConceptPaper, ProjectIdea


DATA = Path(__file__).parent / "fixtures"


def idea(source_language):
    return ProjectIdea(
        title="Fictional CraftAI / Kuvitteellinen KäsityöAI",
        development_need=("Fictional craft firms need practical ways to evaluate AI outputs."
            if source_language == "en" else "Kuvitteelliset käsityöyritykset tarvitsevat tapoja arvioida tekoälyn tuotoksia."),
        target_groups=["Fictional makers / kuvitteelliset käsityöyrittäjät"],
        expected_change="Proposed responsible practice / ehdotus vastuullisesta käytännöstä",
        geography="Fictional Northern Finland / kuvitteellinen Pohjois-Suomi",
        partners=["Kuvitteellinen Lumipaja ry (unconfirmed)", "Fictional Northern Makers AB (vahvistamatta)"],
        funding_context="Unselected; no eligibility claim / valitsematta",
    )


@pytest.mark.parametrize("source_language,document_language", [("fi", "en"), ("en", "fi"), ("fi", "fi"), ("en", "en")])
def test_document_language_is_explicit_and_does_not_translate_or_mutate_input(source_language, document_language):
    source = idea(source_language)
    before = source.model_dump_json()
    packet = json.loads(concept_input(source, document_language))
    assert packet["output_language"] == document_language
    assert packet["original_idea"] == source.model_dump(mode="json")
    assert packet["original_idea"]["partners"] == source.partners
    assert source.model_dump_json() == before


@pytest.mark.parametrize("document_language", ["fi", "en"])
def test_draft_language_is_separate_from_source_and_concept_language(document_language):
    source = idea("en" if document_language == "fi" else "fi")
    concept = ConceptPaper.model_validate_json((DATA / "concept_paper.json").read_text(encoding="utf-8"))
    source_before, concept_before = source.model_dump_json(), concept.model_dump_json()
    packet = json.loads(draft_input(source, concept, document_language, reference_date=date(2026, 11, 18)))
    assert packet["output_language"] == document_language
    assert packet["original_idea"] == source.model_dump(mode="json")
    assert packet["validated_concept"] == concept.model_dump(mode="json")
    assert packet["validated_concept"]["objectives"][0]["id"] == concept.objectives[0].id
    assert source.model_dump_json() == source_before and concept.model_dump_json() == concept_before


def test_all_stages_share_natural_language_contract_and_version_without_changing_safety_profile():
    assert "explicitly selected output_language" in COMMON
    assert "neither interface nor source language overrides it" in COMMON
    assert "organisation names and exact evidence quotations" in COMMON
    assert "Keep JSON keys and IDs unchanged" in COMMON
    assert "schema-defined status values verbatim" in COMMON
    assert "Do not expose technical JSON key names as reader-facing prose" in COMMON
    for term in ("hankkeen vaikuttavuusketju", "pitkän aikavälin vaikuttavuus", "suunnittelun oletukset", "mittari",
            "intervention logic", "long-term impact", "planning assumptions", "indicator"):
        assert term in COMMON
    assert "Avoid awkward literal translations such as 'toimituspolku' or 'skeemakenttä'" in COMMON
    assert set(PROMPT_VERSIONS) == set(STAGE_INSTRUCTIONS) == set(CONTRACTS) == {"concept", "draft", "review"}
    assert PROMPT_VERSIONS == {
        "concept": "mistral_professional_concept_v5",
        "draft": "mistral_professional_draft_v5",
        "review": "mistral_professional_review_v7",
    }
    assert [SETTINGS[s].max_tokens for s in ("concept", "draft", "review")] == [16384, 32768, 24576]
    assert all(s.reasoning_effort == "high" and s.timeout_seconds == 600 for s in SETTINGS.values())
    assert MODELS == {"mistral-large-4", "mistral-large-4-0"}
    assert "not evidence of absence" in COMMON and "not supplied" in COMMON
    assert "3/4 task" in STAGE_INSTRUCTIONS["draft"]
    assert "not a guarantee" in STAGE_INSTRUCTIONS["review"]

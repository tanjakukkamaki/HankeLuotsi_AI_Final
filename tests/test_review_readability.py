"""Readable labels and lossless, safely paired review presentation on fake data."""
from copy import deepcopy
import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from hankeluotsi.i18n import localize, reference_label, review_paragraphs, severity_label
from hankeluotsi.llm_client import LLMClient
from hankeluotsi.mistral_client import MistralTransport
from hankeluotsi.repository import ProjectRepository
from test_ux import open_app, saved


FIXTURES = Path(__file__).parent / "fixtures"


@pytest.mark.parametrize("language", ["fi", "en"])
def test_reader_reference_and_severity_labels_preserve_ids_with_preferred_terms(language):
    cases = {
        "longer_term_impact": ("Pitkän aikavälin vaikuttavuus", "Long-term impact"),
        "assumptions": ("Suunnittelun oletukset", "Assumptions"),
        "partner_roles": ("Kumppanien vastuut", "Partner responsibilities"),
        "general_objective": ("Yleistavoite", "General objective"),
        "I1.measurement_method": ("Mittari I1 · Mittausmenetelmä", "Indicator I1 · Measurement method"),
        "proposed_indicators.I1.measurement_method": ("Mittarit · Mittari I1 · Mittausmenetelmä", "Indicators · Indicator I1 · Measurement method"),
        "activities.A1.description": ("Toimenpiteet · Toimenpide A1 · Kuvaus", "Activities · Activity A1 · Description"),
        "WP3": ("Työpaketti WP3", "Work package WP3"),
        "R4": ("Tulos R4", "Result R4"),
        "unknown_technical_field": ("Hankesuunnitelman osa", "Project section"),
    }
    for original, labels in cases.items():
        rendered = reference_label(original, language)
        assert rendered == labels[0 if language == "fi" else 1] and "_" not in rendered
    severities = {
        "major": ("Merkittävä havainto", "Major finding"),
        "minor": ("Vähäinen havainto", "Minor finding"),
        "question": ("Avoin kysymys", "Open question"),
        "unexpected_severity": ("Havainto", "Observation"),
    }
    for original, labels in severities.items():
        assert severity_label(original, language) == labels[0 if language == "fi" else 1]
    assert localize("Intervention logic", language) == ("Hankkeen vaikuttavuusketju" if language == "fi" else "Intervention logic")


@pytest.mark.parametrize("source", [
    "",
    "\n\n",
    "One short sentence.",
    "First paragraph.\n\nSecond paragraph.\nThird paragraph!",
    "A full planning sentence remains in its original order. " * 30,
    "🧭 A Finnish example keeps ääkköset and 👩🏽‍🔬 visible. " * 18,
    "Unbroken" * 700,
    "Dr. Example records e.g. a proposed target, i.e. an assumption, at 10.30. " * 15,
    " \t Leading whitespace.\n\tTrailing whitespace. \n ",
])
def test_review_display_partition_is_lossless_without_truncation_or_translation(source):
    paragraphs = review_paragraphs(source)
    assert "".join(paragraphs) == source
    assert all(isinstance(paragraph, str) and paragraph for paragraph in paragraphs)
    if not source:
        assert paragraphs == []
    if source.startswith("Unbroken"):
        assert paragraphs == [source]
    if "👩🏽‍🔬" in source:
        assert sum(paragraph.count("👩🏽‍🔬") for paragraph in paragraphs) == source.count("👩🏽‍🔬")


def test_finnish_structural_templates_translate_engine_labels_only_when_requested():
    source = "Activity A1 refers to result R99, which is not defined in this draft."
    assert localize(source, "fi", system_values=True) == "Toimenpide A1 viittaa kohteeseen tulos R99, jota ei ole määritelty tässä luonnoksessa."
    # Captured values stay untouched by default; user prose is never opted in.
    assert localize(source, "fi") == "Activity A1 viittaa kohteeseen result R99, jota ei ole määritelty tässä luonnoksessa."
    raw = "Fictional participant calls the workshop Activity and writes result as a project name."
    assert localize(raw, "fi") == raw


@pytest.mark.parametrize("language", ["fi", "en"])
def test_same_reference_findings_keep_their_own_action_severity_and_literal_evidence(tmp_path, monkeypatch, language):
    review = json.loads((FIXTURES / "review_report.json").read_text(encoding="utf-8"))
    base = deepcopy(review["findings"][0])
    base["evidence_quote"] = base["evidence_quote"][:-1]  # A saved quote from the old character cap.
    first = {**base, "observation": "[UNTRUSTED_OBSERVATION_ONE](https://example.invalid) **literal** _source_value_",
        "suggestion": "**UNTRUSTED_ACTION_ONE** Keep this exact recommendation paired with the first observation.", "severity": "minor"}
    second = {**base, "observation": "UNTRUSTED_OBSERVATION_TWO <img src='https://example.invalid/no-request'>",
        "suggestion": "UNTRUSTED_ACTION_TWO [literal link](https://example.invalid) belongs only to the second observation.", "severity": "major"}
    assert first["reference"] == second["reference"] == "I1"
    review["findings"] = [first, second]
    review["strengths"] = ["Assumptions", "Long-term impact"]
    review["overall_assessment"] = ("A fictional saved assessment remains in full. " * 12
        + "\n\nAll source evidence must still be read before approval. " * 5).strip()
    repository = ProjectRepository(tmp_path / "readability.sqlite3")
    project = saved(repository, "approved", review=review)
    original = repository.load_project(project.project_id)
    before = repository.database_path.read_bytes()
    forbidden = Mock(side_effect=AssertionError("No model call during stored-review presentation"))
    monkeypatch.setattr(LLMClient, "generate", forbidden)
    monkeypatch.setattr(MistralTransport, "complete", forbidden)
    app = open_app(monkeypatch, repository, project, language)
    prefix = "workflow-" + project.project_id
    ordered = [second, first]  # Stable severity ordering must not unpair the actions.
    for number, finding in enumerate(ordered, 1):
        panel = next(block for block in app.get("flex_container") if block.key == prefix + "-priority-" + str(number))
        texts = [item.value for item in panel.text]
        captions = [item.value for item in panel.caption]
        assert reference_label("I1", language) in texts
        assert finding["observation"] in texts and finding["suggestion"] in texts
        other = first if finding is second else second
        assert other["observation"] not in texts and other["suggestion"] not in texts
        assert localize("Finding {number}", language).format(number=number) + " · " + severity_label(finding["severity"], language) in captions
    details = next(expander for expander in app.expander if expander.key == prefix + "-review-details")
    full_text = [item.value for item in details.text]
    assert review["overall_assessment"] in full_text
    assert full_text.count(base["evidence_quote"]) == 2
    assert [item.value for item in details.caption].count(
        localize("Evidence quote (truncated excerpt)", language)) == 2
    for finding in (first, second):
        assert finding["observation"] in full_text and finding["suggestion"] in full_text
    assert all(strength in full_text for strength in review["strengths"])
    assert not any("UNTRUSTED_" in element.value for element in app.markdown)
    assert not app.exception and not forbidden.called
    assert repository.load_project(project.project_id) == original
    assert repository.database_path.read_bytes() == before

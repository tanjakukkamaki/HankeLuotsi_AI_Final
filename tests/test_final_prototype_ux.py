"""Artifact scope, complete review text and approval order on fictional data only."""
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from streamlit.testing.v1 import AppTest

from hankeluotsi.draft_checks import check_draft_consistency
from hankeluotsi.draft_schemas import ApplicationDraft, ReviewReport
from hankeluotsi.i18n import localize, review_paragraphs, reference_label, severity_label
from hankeluotsi.partner_provenance import check_partner_provenance
from hankeluotsi.planning_quality import check_planning_advisories
from hankeluotsi.repository import ProjectRepository, ProjectState
from hankeluotsi.schemas import ConceptPaper, ProjectIdea
from test_app import fill_fictional_idea
from test_draft_ui import generate as draft_response
from test_ux import fixture, open_app, saved


ROOT = Path(__file__).resolve().parents[1]


def direct_summary_text(panel, prefix):
    overview = next(node for node in panel if getattr(node, "key", None) == prefix + "-overview")
    return [node.value for child in overview.children.values() if child.type != "expander"
            for node in child if node.type == "text"]


@pytest.mark.parametrize("language", ["fi", "en"])
def test_clean_concept_and_disconnected_draft_show_separate_scopes_without_hiding_warnings(tmp_path, monkeypatch, language):
    repo = ProjectRepository(tmp_path / "scopes.sqlite3")
    project = saved(repo, "concept_ready")
    draft = fixture("application_draft.json")
    first = draft["activities"][0]
    draft["activities"] = [dict(first, id="A" + str(i), description="Fictional delivery step " + str(i)) for i in range(1, 5)]
    draft["expected_results"][0]["activity_ids"] = ["A3"]
    project = repo.save_draft(project.project_id, draft, model_type=ApplicationDraft, operation_id="draft")
    before = repo.database_path.read_bytes()
    app = open_app(monkeypatch, repo, project, language)
    concept, application = app.tabs[2], app.tabs[3]
    assert all(metric.value == "0" for metric in concept.metric)
    assert any(x.value == localize("Concept structural checks", language) for x in concept.subheader)
    assert any(x.value == localize("No structural issues detected in the concept.", language) for x in concept.success)
    assert any("04" in x.value for x in concept.caption)
    assert any("03" in x.value for x in application.caption)
    details = next(e for e in application.expander if e.label == localize("Structural check details", language))
    assert len(details.warning) == 3
    assert all("ACTIVITY_WITHOUT_RESULT" in x.value for x in details.warning)
    assert {f.element_id for f in check_draft_consistency(ApplicationDraft.model_validate(project.draft))} == {"A1", "A2", "A4"}
    assert repo.database_path.read_bytes() == before


@pytest.mark.parametrize("language", ["fi", "en"])
@pytest.mark.parametrize("state", ["reviewed", "approved"])
def test_summary_keeps_long_assessment_strength_observation_and_action_complete(tmp_path, monkeypatch, language, state):
    report = fixture("review_report.json")
    long = "Fictional source-grounded detail for human review. " * 8
    report["overall_assessment"] = long + "ASSESSMENT_END"
    report["strengths"][0] = long + "STRENGTH_END"
    report["findings"][0].update(severity="major", observation=long + "OBSERVATION_END", suggestion=long + "ACTION_END")
    repo = ProjectRepository(tmp_path / "full-review.sqlite3")
    project = saved(repo, state, review=ReviewReport.model_validate(report))
    before = repo.database_path.read_bytes()
    app = open_app(monkeypatch, repo, project, language)
    texts = direct_summary_text(app.tabs[3], "workflow-" + project.project_id)
    finding = report["findings"][0]
    assert all(part.strip() in texts for part in review_paragraphs(report["overall_assessment"]))
    assert report["strengths"][0] in texts
    assert finding["observation"] in texts and finding["suggestion"] in texts
    card = next(node for node in app.tabs[3] if getattr(node, "key", None) == "workflow-" + project.project_id + "-priority-1")
    assert [item.value for item in card.text] == [reference_label(finding["reference"], language), finding["observation"], finding["suggestion"]]
    assert any(severity_label("major", language) in item.value for item in card.caption)
    details = next(e for e in app.tabs[3].expander if e.label == localize("View all AI review findings and evidence", language))
    assert any(x.value == report["overall_assessment"] for x in details.text)
    for item in report["findings"]:
        assert any(x.value == item["evidence_quote"] for x in details.text)
        assert any(x.value == item["suggestion"] for x in details.text)
    assert repo.database_path.read_bytes() == before


@pytest.mark.parametrize("language", ["fi", "en"])
@pytest.mark.parametrize("state", ["draft_ready", "reviewed", "approved"])
def test_document_and_structural_checks_precede_final_action(tmp_path, monkeypatch, language, state):
    repo = ProjectRepository(tmp_path / "order.sqlite3")
    project = saved(repo, state)
    before = repo.database_path.read_bytes()
    app = open_app(monkeypatch, repo, project, language)
    nodes = list(app.tabs[3])
    prefix = "workflow-" + project.project_id
    document_index = next(i for i, n in enumerate(nodes) if getattr(n, "key", None) == prefix + "-document")
    checks_index = next(i for i, n in enumerate(nodes) if n.type == "markdown" and n.value == "#### " + localize("Structural checks", language))
    action_index = next(i for i, n in enumerate(nodes) if getattr(n, "key", None) == prefix + "-finalization")
    assert document_index < checks_index < action_index
    if state == "reviewed":
        assert app.button(key=prefix + "-approve").disabled
    if state != "approved":
        assert not app.tabs[3].get("download_button")
    assert repo.database_path.read_bytes() == before


@pytest.mark.parametrize("language", ["fi", "en"])
@pytest.mark.parametrize("provider", ["local", "mistral"])
def test_saved_review_provider_is_distinct_from_the_next_generation_choice(tmp_path, monkeypatch, language, provider):
    report = fixture("review_report.json")
    report["generation_metadata"] = dict(provider=provider, model="fictional-recorded-model",
        prompt_version="historical-test", finish_reason="stop", incomplete_output=False)
    repo = ProjectRepository(tmp_path / "providers.sqlite3")
    project = saved(repo, "reviewed", review=report)
    app = open_app(monkeypatch, repo, project, language)
    expected = localize("Saved AI review provider: {provider}", language).format(
        provider=localize("Mistral Cloud" if provider == "mistral" else "Local model", language))
    assert any(x.value == expected for x in app.tabs[3].caption)
    selector = app.selectbox(key="workflow-" + project.project_id + "-provider")
    assert selector.value == "local" and selector.label == localize("Provider for the next generation", language)
    assert repo.load_project(project.project_id) == project


@pytest.mark.parametrize("first,second,duplicate", [
    ("Unknown", "unknown", False), ("Tuntematon", "tuntematon.", False),
    ("TBD", "tbd", False), ("Ei tiedossa", "ei tiedossa", False),
    ("Partner: Unknown", "Unknown", False), ("?", "?", False),
    ("Fictional Art Lab", " fictional ART lab ", True),
    ("Kumppani: Fiktiivinen paja", "Fiktiivinen paja", True),
])
def test_unknown_identity_does_not_imply_duplicate_organisation_but_named_duplicates_remain(first, second, duplicate):
    payload = fixture("application_draft.json")
    payload["partner_roles"] = [dict(partner=first, role="Proposed workshop trainer", status="proposed"),
        dict(partner=second, role="Proposed participant coordinator", status="unknown")]
    draft = ApplicationDraft.model_validate(payload)
    before = draft.model_dump_json()
    findings = check_planning_advisories(draft, reference_date=date(2026, 11, 16))
    assert ("DUPLICATE_PARTNER_NAME" in {f.code for f in findings}) is duplicate
    assert check_partner_provenance(ProjectIdea.model_validate(fixture("project_idea.json")), draft)
    assert draft.model_dump_json() == before


@pytest.mark.parametrize("language", ["fi", "en"])
def test_complete_offline_journey_recovers_saved_idea_then_approves_exact_version(tmp_path, monkeypatch, language):
    db = tmp_path / "complete-journey.sqlite3"
    monkeypatch.setenv("HANKELUOTSI_DB_PATH", str(db))
    response = SimpleNamespace(data=ConceptPaper.model_validate(fixture("concept_paper.json")),
        model="fictional-local", prompt_version="fixture-concept", response_time_seconds=.1)
    concept = Mock(side_effect=[TimeoutError("Fictional offline timeout"), response])
    stages = Mock(side_effect=draft_response)
    monkeypatch.setattr("hankeluotsi.llm_client.LLMClient.generate", concept)
    monkeypatch.setattr("hankeluotsi.draft_workflow.StageClient.generate", stages)
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=10).run()
    app.selectbox(key="ui_language").select(language).run()
    fill_fictional_idea(app)
    submit = "FormSubmitter:project_idea_form-" + localize("Generate concept", language)
    app.button(key=submit).click().run()
    assert not app.exception and concept.call_count == 1 and app.error
    repo = ProjectRepository(db)
    assert len(repo.list_projects()) == 1
    original = repo.list_projects()[0]
    assert original.state == ProjectState.CREATED
    app = open_app(monkeypatch, repo, original, language)  # fresh session/restart
    app.button(key="saved-concept-" + original.project_id).click().run()
    assert not app.exception and concept.call_count == 2
    assert len(repo.list_projects()) == 1 and repo.load_project(original.project_id).idea == original.idea
    app.button(key="idea-view-concept").click().run()
    app.button(key="concept-next").click().run()
    assert app.session_state["workflow_stage"] == "explore"
    app.button(key="explore-next").click().run()
    prefix = "workflow-" + original.project_id
    app.button(key=prefix + "-draft").click().run()
    assert not app.exception and repo.load_project(original.project_id).state == ProjectState.DRAFT_READY
    app.button(key=prefix + "-review").click().run()
    reviewed = repo.load_project(original.project_id)
    assert reviewed.state == ProjectState.REVIEWED and stages.call_count == 2
    assert app.button(key=prefix + "-approve").disabled
    next(c for c in app.checkbox if str(c.key).startswith(prefix + "-approve-consent-")).check().run()
    app.button(key=prefix + "-approve").click().run()
    assert not app.exception
    approved = repo.load_project(original.project_id)
    assert approved.state == ProjectState.APPROVED and approved.draft == reviewed.draft and approved.review == reviewed.review
    assert {b.label for b in app.tabs[3].get("download_button")} == {localize(s, language) for s in ("Download Word", "Download PDF", "Download Markdown")}
    app.run()
    assert concept.call_count == 2 and stages.call_count == 2 and len(repo.list_projects()) == 1


@pytest.mark.parametrize("finish", ["content_filter", "tool_calls", "model_length"])
def test_valid_json_with_known_abnormal_completion_is_rejected_without_another_attempt(monkeypatch, finish):
    from hankeluotsi.llm_client import LLMClient, GenerationError
    import json
    create = Mock(return_value=SimpleNamespace(choices=[SimpleNamespace(finish_reason=finish,
        message=SimpleNamespace(content=json.dumps(fixture("concept_paper.json"))))]))
    client = LLMClient()
    monkeypatch.setattr(client, "_openai_client", lambda: SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))))
    with pytest.raises(GenerationError) as error:
        client.generate("concept", "Fictional source", response_model=ConceptPaper, max_attempts=1)
    assert error.value.finish_reason == finish and error.value.incomplete_output
    assert error.value.pydantic_valid and error.value.json_valid and error.value.attempt_count == 1
    assert error.value.truncated is (finish == "model_length")
    assert create.call_count == 1


@pytest.mark.parametrize("language", ["fi", "en"])
def test_new_idea_never_saves_content_filtered_concept_even_when_json_is_valid(tmp_path, monkeypatch, language):
    from hankeluotsi.llm_client import LLMClient
    import json
    db = tmp_path / "incomplete-new-idea.sqlite3"
    monkeypatch.setenv("HANKELUOTSI_DB_PATH", str(db))
    create = Mock(return_value=SimpleNamespace(choices=[SimpleNamespace(finish_reason="content_filter",
        message=SimpleNamespace(content=json.dumps(fixture("concept_paper.json"))))]))
    monkeypatch.setattr(LLMClient, "_openai_client", lambda self: SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))))
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=10).run()
    app.selectbox(key="ui_language").select(language).run()
    fill_fictional_idea(app)
    app.button(key="FormSubmitter:project_idea_form-" + localize("Generate concept", language)).click().run()
    assert not app.exception and app.error
    projects = ProjectRepository(db).list_projects()
    assert len(projects) == 1 and projects[0].state == ProjectState.CREATED and projects[0].concept is None
    app.run()
    assert create.call_count == 1

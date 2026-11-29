"""Independent document-language selection over offline HTTP and temporary records.

These tests verify request language and export headings, not real-model language
quality. The mocked English narrative must remain byte-for-byte saved source.
"""
import io
import json
from unittest.mock import Mock
import xml.etree.ElementTree as ET
import zipfile

import pytest
from streamlit.testing.v1 import AppTest

from hankeluotsi import draft_ui
from hankeluotsi.i18n import localize
from hankeluotsi.repository import ProjectState
from hankeluotsi.schemas import ProjectIdea
from test_mistral_only import (
    APP, CASE, configured, existing, fill, mocked_http, new_consent, stage_consent, submit,
)


def open_languages(ui_language, document_language, project_id=None):
    app = AppTest.from_file(str(APP), default_timeout=10).run()
    app.selectbox(key="ui_language").select(ui_language).run()
    app.selectbox(key="document_language").select(document_language).run()
    if project_id:
        app.selectbox(key="open_project_id" + ("_fi" if ui_language == "fi" else "")).select(project_id).run()
    assert not app.exception
    return app


def request_payload(request):
    text = request["messages"][1]["content"]
    return json.loads(text.split("\nSOURCE_PACKET:\n", 1)[1] if "\nSOURCE_PACKET:\n" in text else text)


def test_document_language_defaults_to_english_and_does_not_follow_interface(configured, monkeypatch):
    requests, _ = mocked_http(monkeypatch)
    app = AppTest.from_file(str(APP), default_timeout=10).run()
    assert app.selectbox(key="document_language").value == "en"
    app.selectbox(key="ui_language").select("fi").run()
    assert app.selectbox(key="document_language").value == "en"
    app.selectbox(key="document_language").select("fi").run()
    app.selectbox(key="ui_language").select("en").run()
    assert app.selectbox(key="document_language").value == "fi"
    assert not app.exception and requests == [] and configured.list_projects() == []


@pytest.mark.parametrize("ui_language,document_language", [("fi", "en"), ("en", "fi")])
def test_all_new_project_stages_use_document_language_and_preserve_original_input(configured, monkeypatch, ui_language, document_language):
    requests, _ = mocked_http(monkeypatch)
    app = open_languages(ui_language, document_language)
    fill(app)
    original = ProjectIdea.model_validate({**CASE["idea"],
        "target_groups": ["Fictional sled dog tourism operators", "Fictional kennel employees"]})
    app.text_area(key="idea_target_groups").set_value("\n".join(original.target_groups))
    new_consent(app).check()
    submit(app, ui_language)
    project = configured.list_projects()[0]
    assert not app.exception and project.state == ProjectState.CONCEPT_READY and project.idea == original
    app.session_state["workflow_stage"] = "draft"
    app.run()
    prefix = "workflow-" + project.project_id
    stage_consent(app, project.project_id).check().run()
    app.button(key=prefix + "-draft").click().run()
    assert not app.exception and configured.load_project(project.project_id).state == ProjectState.DRAFT_READY
    stage_consent(app, project.project_id).check().run()
    app.button(key=prefix + "-review").click().run()
    reviewed = configured.load_project(project.project_id)
    assert not app.exception and reviewed.state == ProjectState.REVIEWED
    assert len(requests) == 3 and len(configured.list_projects()) == 1 and reviewed.idea == original
    assert all(request_payload(request)["original_idea"] == original.model_dump(mode="json") for request in requests)
    assert [request_payload(request)["output_language"] for request in requests[:2]] == [document_language, document_language]
    assert request_payload(requests[2])["output_language"] == document_language
    name = "Finnish" if document_language == "fi" else "English"
    assert "Write observations and suggestions in " + name in requests[2]["messages"][1]["content"]
    app.run()
    assert len(requests) == 3 and len(configured.list_projects()) == 1


@pytest.mark.parametrize("ui_language,first_language,retry_language", [("fi", "en", "fi"), ("en", "fi", "en")])
def test_saved_idea_failure_and_explicit_retry_use_selected_language_without_duplicate(configured, monkeypatch, ui_language, first_language, retry_language):
    project = existing(configured, "created")
    requests, outcomes = mocked_http(monkeypatch)
    outcomes.append({"status": 401})
    app = open_languages(ui_language, first_language, project.project_id)
    button = "saved-concept-" + project.project_id
    assert app.button(key=button).disabled and not requests
    next(c for c in app.checkbox if str(c.key).startswith("mistral-saved-consent-")).check().run()
    app.button(key=button).click().run()
    assert not app.exception and len(requests) == 1 and app.error
    assert configured.load_project(project.project_id) == project
    app.selectbox(key="document_language").select(retry_language).run()
    assert len(requests) == 1 and app.button(key=button).disabled
    next(c for c in app.checkbox if str(c.key).startswith("mistral-saved-consent-")).check().run()
    app.button(key=button).click().run()
    saved = configured.load_project(project.project_id)
    assert not app.exception and saved.state == ProjectState.CONCEPT_READY and saved.idea == project.idea
    assert len(requests) == 2 and len(configured.list_projects()) == 1
    assert [request_payload(request)["output_language"] for request in requests] == [first_language, retry_language]
    assert all(request_payload(request)["original_idea"] == project.idea.model_dump(mode="json") for request in requests)


@pytest.mark.parametrize("ui_language,document_language", [("fi", "en"), ("en", "fi")])
def test_approved_old_content_is_not_translated_or_overwritten_when_export_language_changes(configured, monkeypatch, ui_language, document_language):
    project = existing(configured, "approved", legacy=True)
    before = configured.load_project(project.project_id)
    requests, _ = mocked_http(monkeypatch)
    monkeypatch.delenv("MISTRAL_API_KEY")
    exports, originals = {}, {}
    for name in ("export_approved_markdown", "export_approved_idea_paper_pdf", "export_approved_idea_paper_word"):
        originals[name] = getattr(draft_ui, name)
        exports[name] = Mock(wraps=originals[name])
        monkeypatch.setattr(draft_ui, name, exports[name])
    app = open_languages(ui_language, document_language, project.project_id)
    app.session_state["workflow_stage"] = "draft"
    app.run()
    assert not app.exception and requests == []
    for exporter in exports.values():
        assert exporter.called and exporter.call_args.kwargs["language"] == document_language
    labels = {button.label for button in app.tabs[3].get("download_button")}
    assert labels == {localize(label, ui_language) for label in ("Download Word", "Download PDF", "Download Markdown")}
    # The existing source stays English even when export headings are Finnish.
    data = originals["export_approved_idea_paper_word"](configured, project.project_id, language=document_language)
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        text = "".join(ET.fromstring(archive.read("word/document.xml")).itertext())
    assert CASE["draft"]["project_summary"] in text
    assert ("Hankeideapaperi" if document_language == "fi" else "Project idea paper") in text
    app.selectbox(key="ui_language").select("en" if ui_language == "fi" else "fi").run()
    assert app.selectbox(key="document_language").value == document_language
    assert not requests and configured.load_project(project.project_id) == before
    assert before.draft["generation_metadata"]["provider"] == "local"

"""Realistic rerun/consent regressions using offline models and disposable records."""
import pytest

from hankeluotsi.draft_workflow import project_operation_guard
from hankeluotsi.i18n import localize
from hankeluotsi.repository import ProjectState
from test_mistral_only import configured, existing, mocked_http, open_app, stage_consent


@pytest.mark.parametrize("language", ["fi", "en"])
def test_late_previous_stage_reset_preserves_fresh_review_consent(configured, monkeypatch, language):
    requests, _ = mocked_http(monkeypatch)
    project = existing(configured, "concept_ready")
    app = open_app(language, project.project_id)
    prefix = "workflow-" + project.project_id
    used_key = stage_consent(app, project.project_id).key
    stage_consent(app, project.project_id).check().run()
    app.button(key=prefix + "-draft").click().run()
    assert not app.exception and len(requests) == 1
    assert configured.load_project(project.project_id).state == ProjectState.DRAFT_READY
    fresh_key = stage_consent(app, project.project_id).key
    assert fresh_key != used_key
    stage_consent(app, project.project_id).check().run()
    assert not app.button(key=prefix + "-review").disabled
    # A delayed completion/rerun from the previous stage may only revoke its
    # own consent. It must not wipe a newer explicit user confirmation.
    app.session_state[prefix + "-reset-consent"] = used_key
    app.run()
    assert not app.exception and stage_consent(app, project.project_id).value
    assert not app.button(key=prefix + "-review").disabled
    assert len(requests) == 1


@pytest.mark.parametrize("language", ["fi", "en"])
def test_active_review_blocks_duplicate_actions_and_refresh_recovers(configured, monkeypatch, language):
    requests, _ = mocked_http(monkeypatch)
    project = existing(configured, "draft_ready")
    prefix = "workflow-" + project.project_id
    before = configured.load_project(project.project_id)
    with project_operation_guard(configured, project.project_id):
        app = open_app(language, project.project_id)
        assert stage_consent(app, project.project_id).disabled
        assert app.button(key=prefix + "-review").disabled
        assert any(localize("An operation is in progress for this project. Wait for completion; do not submit it again. Refresh status to load the latest saved result.", language) == item.value for item in app.info)
        app.button(key=prefix + "-refresh-status").click().run()
        assert not app.exception and requests == []
        assert configured.load_project(project.project_id) == before
    app.button(key=prefix + "-refresh-status").click().run()
    assert not app.exception and not stage_consent(app, project.project_id).disabled
    stage_consent(app, project.project_id).check().run()
    app.button(key=prefix + "-review").click().run()
    assert len(requests) == 1 and configured.load_project(project.project_id).state == ProjectState.REVIEWED


def test_race_after_status_probe_keeps_real_guard_and_reports_progress(configured, monkeypatch):
    requests, _ = mocked_http(monkeypatch)
    project = existing(configured, "draft_ready")
    prefix = "workflow-" + project.project_id
    # A status check is advisory; a different browser can start immediately
    # afterwards. The final service lock must still reject the old enabled UI.
    monkeypatch.setattr("hankeluotsi.draft_ui.is_project_operation_running", lambda *args: False)
    app = open_app("en", project.project_id)
    stage_consent(app, project.project_id).check().run()
    with project_operation_guard(configured, project.project_id):
        app.button(key=prefix + "-review").click().run()
        assert not app.exception and requests == []
        assert any("No duplicate request was sent" in item.value for item in app.info)
        assert stage_consent(app, project.project_id).value
        assert configured.load_project(project.project_id).state == ProjectState.DRAFT_READY


@pytest.mark.parametrize("language", ["fi", "en"])
@pytest.mark.parametrize("outcome,message", [
    ({"timeout": True}, "Mistral timed out. No automatic retry was made; check before submitting again."),
    ({"connection": True}, "Could not connect securely to Mistral. Check the network and try again explicitly."),
    ({"status": 503}, "Mistral reported a server failure. Check service status before retrying explicitly."),
    ({"status": 429}, "Mistral rate or quota limit reached. Check usage limits and credits before retrying."),
    ({"reported_model": "fictional-provider-details"},
     "Mistral returned an unexpected response format for the AI review."),
    ({"raw_text": "fictional-provider-details"}, "Mistral returned an empty or unreadable AI review."),
    ({"payload": {"fictional-provider-details": "fictional-provider-details"}},
     "The AI review was missing required sections."),
    ({"payload": {"strengths": ["Fictional strength."], "findings": [], "missing_information": [],
                  "overall_assessment": "fictonal assessment", "uncertainties": ["Unconfirmed."] * 6}},
     "The AI review exceeded a text or list length limit."),
    ({"payload": {"strengths": ["Fictional strength."], "findings": [], "missing_information": [],
                  "overall_assessment": "Fictional assessment.", "uncertainties": "fictional-provider-details"}},
     "The AI review did not meet the required structure."),
    ({"finish": "length"}, "Mistral returned an incomplete AI review."),
])
def test_failed_review_is_not_retried_without_explicit_fresh_consent(configured, monkeypatch, language, outcome, message):
    requests, outcomes = mocked_http(monkeypatch)
    project = existing(configured, "draft_ready")
    prefix = "workflow-" + project.project_id
    before = configured.load_project(project.project_id)
    app = open_app(language, project.project_id)
    outcomes.append(outcome)
    stage_consent(app, project.project_id).check().run()
    app.button(key=prefix + "-review").click().run()
    assert not app.exception and app.error and len(requests) == 1
    assert any(item.value == localize(message, language) for item in app.error)
    assert any(item.value == localize(
        "Your saved draft and any previous review are unchanged. To try again, renew cloud consent and submit the review yourself.",
        language) for item in app.caption)
    assert all("fictional-provider-details" not in item.value for item in [*app.error, *app.caption])
    assert configured.load_project(project.project_id) == before
    assert not stage_consent(app, project.project_id).value
    # Streamlit must send the explicit value update to the existing browser
    # widget, not only delete its server state while the visible check stays on.
    assert stage_consent(app, project.project_id).proto.set_value
    app.run()
    assert len(requests) == 1 and app.button(key=prefix + "-review").disabled
    stage_consent(app, project.project_id).check().run()
    app.button(key=prefix + "-review").click().run()
    assert not app.exception and len(requests) == 2
    assert configured.load_project(project.project_id).state == ProjectState.REVIEWED
    assert any(item.value == localize("Stage validated and saved.", language) for item in app.success)


@pytest.mark.parametrize("language", ["fi", "en"])
def test_failed_review_replacement_with_unknown_evidence_preserves_previous_review(configured, monkeypatch, language):
    requests, outcomes = mocked_http(monkeypatch)
    before = existing(configured, "reviewed")
    prefix = "workflow-" + before.project_id
    app = open_app(language, before.project_id)
    outcomes.append({"payload": {"strengths": ["Fictional strength."], "missing_information": [],
        "overall_assessment": "Fictional assessment.", "uncertainties": ["Unconfirmed."],
        "findings": [{"evidence_id": "E9999", "observation": "Fictional observation.",
                      "suggestion": "Check the source.", "severity": "question"}]}})
    next(c for c in app.checkbox if str(c.key).startswith(prefix + "-replace-review-")).check().run()
    stage_consent(app, before.project_id).check().run()
    app.button(key=prefix + "-review").click().run()
    assert not app.exception and len(requests) == 1
    assert any(item.value == localize("AI review cited unsupported evidence and was not saved.", language)
               for item in app.error)
    assert configured.load_project(before.project_id) == before
    app.run()
    assert len(requests) == 1 and app.button(key=prefix + "-review").disabled


def test_configuration_details_show_database_name_without_personal_path(configured, monkeypatch):
    requests, _ = mocked_http(monkeypatch)
    app = open_app()
    values = [item.value for item in app.text]
    assert "Project database: " + configured.database_path.name in values
    assert all(str(configured.database_path.parent) not in value for value in values)
    assert requests == []

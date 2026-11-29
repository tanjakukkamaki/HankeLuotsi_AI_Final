"""Bilingual explicit draft/review/approval actions; no generation during rendering."""

import uuid
from datetime import date

import streamlit as st
from pydantic import ValidationError

from hankeluotsi.draft_checks import check_draft_consistency, is_partial_evidence_quote
from hankeluotsi.draft_exporter import (
    export_approved_idea_paper_pdf, export_approved_idea_paper_word, export_approved_markdown,
)
from hankeluotsi.draft_schemas import ApplicationDraft, ReviewReport
from hankeluotsi.draft_workflow import WorkflowError, WorkflowBusyError, WorkflowService, is_project_operation_running
from hankeluotsi.i18n import (
    APPROVAL_EXPORT_LABEL, APPROVAL_SCOPE, localize, language_code, reference_label, severity_label, review_paragraphs,
)
from hankeluotsi.mistral_client import ERROR_MESSAGES, CloudConsent, CloudError, check_configuration
from hankeluotsi.repository import ProjectState
from hankeluotsi.planning_quality import check_planning_advisories
from hankeluotsi.partner_provenance import check_partner_provenance, partner_status_label
from hankeluotsi.application_mode import mistral_only_active
from hankeluotsi.mistral_ui import render_mistral_consent


COMPLETION_NOTICE = "The saved draft or AI review has an unverified completion status. This alone does not prove truncation. Read the full text before using its findings or exported documents."
REVIEW_RESPONSE_ERRORS = {
    "invalid_response": "Mistral returned an unexpected response format for the AI review.",
    "invalid_json": "Mistral returned an empty or unreadable AI review.",
    "invalid_schema": "The AI review did not meet the required structure.",
    "incomplete": "Mistral returned an incomplete AI review.",
}
REVIEW_SCHEMA_ERRORS = {
    "missing_fields": "The AI review was missing required sections.",
    "length_limit": "The AI review exceeded a text or list length limit.",
}
REVIEW_RETRY_NOTICE = ("Your saved draft and any previous review are unchanged. "
                       "To try again, renew cloud consent and submit the review yourself.")


def _review_cloud_error_message(error):
    if error.code == "invalid_schema" and error.review_schema_issue in REVIEW_SCHEMA_ERRORS:
        return REVIEW_SCHEMA_ERRORS[error.review_schema_issue]
    return REVIEW_RESPONSE_ERRORS.get(error.code, ERROR_MESSAGES[error.code])


def review_priorities(review):
    """Stable severity order; the full unchanged review remains available."""
    rank = {"major": 0, "minor": 1, "question": 2}
    return sorted(review.findings, key=lambda finding: rank[finding.severity])[:3]


def _render_review_summary(review, tr, prefix, *, draft, approved=False, language="en"):
    st.success(tr("AI review completed"))
    if review.generation_metadata:
        provider = "Mistral Cloud" if review.generation_metadata.provider == "mistral" else "Local model"
        st.caption(tr("Saved AI review provider: {provider}").format(provider=tr(provider)))
    st.subheader(tr("AI review summary"))
    for paragraph in review_paragraphs(review.overall_assessment):
        st.text(paragraph.strip())
    st.markdown("#### " + tr("Main strengths"))
    for strength in review.strengths[:2]:
        st.text(strength)
    st.markdown("#### " + tr("Highest-priority AI observations"))
    priorities = review_priorities(review)
    if not priorities:
        st.text(tr("No AI findings were recorded. Missing information and uncertainties still need human review."))
    for number, finding in enumerate(priorities,1):
        with st.container(border=True,key=prefix+"-priority-"+str(number)):
            st.caption(tr("Finding {number}").format(number=number) + " · " + severity_label(finding.severity,language))
            st.text(reference_label(finding.reference,language))
            st.caption(tr("Observation"))
            st.text(finding.observation)
            st.caption(tr("Recommended action"))
            st.text(finding.suggestion)
    major_count = sum(finding.severity == "major" for finding in review.findings)
    if major_count:
        st.warning(tr("{count} major AI observations require human review. The overview shows up to three; open all findings below.").format(count=major_count))
    st.markdown("#### " + tr("Recommended next steps"))
    st.text(tr("Read the supporting evidence and confirm the open decisions before approval."))
    st.text(tr("Verify missing information and uncertainties before deciding whether this version is ready."))
    (st.caption if approved else st.info)(tr(APPROVAL_EXPORT_LABEL if approved else "Human confirmation required. AI suggestions have not changed the saved draft."))
    st.caption(tr("AI suggestions: {count} · Information gaps: {gaps} · Uncertainties: {uncertainties}").format(
        count=len(review.findings), gaps=len(review.missing_information), uncertainties=len(review.uncertainties)))
    st.caption(tr("Open the full review below for every finding, its exact evidence and the complete recommendations."))
    with st.expander(tr("View all AI review findings and evidence"),
                     expanded=major_count > 3 or (not approved and major_count > 0), key=prefix + "-review-details"):
        st.markdown("#### " + tr("Full assessment"))
        st.text(review.overall_assessment)
        for field, label in (("strengths", "Strengths"), ("missing_information", "Missing information"),
                             ("uncertainties", "Uncertainties")):
            st.markdown("#### " + tr(label))
            for text in getattr(review, field):
                st.text(text)
        for number, finding in enumerate(review.findings,1):
            with st.container(border=True):
                st.text(reference_label(finding.reference,language) + " · " + severity_label(finding.severity,language))
                evidence_label = "Evidence quote"
                if draft and is_partial_evidence_quote(draft, finding):
                    evidence_label = "Evidence quote (truncated excerpt)"
                for label, text in ((evidence_label, finding.evidence_quote), ("Observation", finding.observation),
                                    ("Recommended action", finding.suggestion)):
                    st.caption(tr(label))
                    st.text(text)
                with st.expander(tr("Technical details"),key=prefix+"-reference-"+str(number)):
                    st.text(tr("Technical reference")+": "+finding.reference)
        if review.generation_metadata:
            with st.expander(tr("Generation details"), key=prefix + "-review-generation-details"):
                st.text(review.generation_metadata.model_dump_json())


def render_draft_review(repository, project_id, language="en", *, document_language=None):
    tr = lambda message: localize(message, language)
    document_language=language_code(language if document_language is None else document_language)
    mistral_only = mistral_only_active()
    prefix = "workflow-" + project_id
    project, source = repository.load_snapshot(project_id)
    consent_key = prefix + "-cloud-consent-" + source
    reset_consent = st.session_state.pop(prefix + "-reset-consent", None)
    if reset_consent:
        # Only revoke the confirmation consumed by that operation. A delayed
        # rerun must not revoke explicit consent for a newer saved source.
        # Explicit assignment also sends set_value to the existing browser
        # checkbox. Deleting the server key alone can leave it visibly checked
        # while the backend correctly considers consent absent after failure.
        st.session_state[reset_consent if isinstance(reset_consent, str) else consent_key] = False
    service = WorkflowService(repository)
    st.markdown('<div id="draft-review" class="section-anchor"></div>', unsafe_allow_html=True)
    st.subheader(tr("Draft & Review"))
    st.caption(tr("This prototype cannot edit the draft directly. Suggestions are not applied automatically. To replace an unapproved draft, open Advanced options."))
    notice = st.session_state.pop(prefix + "-notice", None)
    if notice:
        (st.info if notice[0] == "busy" else st.success if notice[0] else st.error)(tr(notice[1]))
        if len(notice) > 2 and notice[2] is not None:
            st.caption("HTTP " + str(notice[2]))
        if len(notice) > 3:
            st.caption(tr(notice[3]))
    if project.concept is None:
        st.info(tr("Generate and save a validated concept before creating an application draft."))
        return
    operation_running = False
    operation_unknown = False
    try:
        operation_running = is_project_operation_running(repository, project_id)
    except WorkflowError as error:
        operation_unknown = True
        st.error(tr(str(error)))
    controls_locked = operation_running or operation_unknown
    if operation_running:
        st.info(tr("An operation is in progress for this project. Wait for completion; do not submit it again. Refresh status to load the latest saved result."))
    if controls_locked:
        # Clicking only rerenders durable state. It neither retries a model
        # request nor clears the real operation lock.
        st.button(tr("Refresh status"), key=prefix + "-refresh-status", type="primary")
    draft = review = None
    findings = []
    try:
        if project.draft is not None:
            draft = ApplicationDraft.model_validate(project.draft)
        if project.review is not None:
            review = ReviewReport.model_validate(project.review)
    except ValidationError:
        st.error(tr("This saved draft or review uses an unsupported contract. It has not been changed."))
        return
    for notice in check_partner_provenance(project.idea, draft):
        st.warning(tr(notice.message))
    if any(document is not None and document.generation_metadata is not None and
            (document.generation_metadata.incomplete_output or document.generation_metadata.finish_reason != "stop")
            for document in (draft, review)):
        st.warning(tr(COMPLETION_NOTICE))
    overview = st.container(key=prefix + "-overview")
    if draft:
        with st.expander(tr("Read application draft"), expanded=False, key=prefix + "-document"):
            st.subheader(tr("Application draft"))
            st.caption(tr("This is proposed planning content. Your original input remains the source; human approval does not turn proposed roles, schedules or impact into verified facts."))
            for field, label in (("project_summary", "Project summary"), ("background_need", "Needs and justification"),
                ("target_groups", "Target groups"), ("beneficiaries", "Beneficiaries"),
                ("general_objective", "General objective"), ("objectives", "Specific objectives"),
                ("work_packages", "Work packages"), ("activities", "Activities"), ("outputs", "Outputs"),
                ("expected_results", "Expected results"), ("proposed_indicators", "Indicators"),
                ("longer_term_impact", "Long-term impact"), ("partner_roles", "Partner responsibilities"),
                ("timeline", "Preliminary timeline"), ("risks", "Risks and mitigation"),
                ("assumptions", "Assumptions"), ("sustainability", "Sustainability"), ("open_questions", "Open questions")):
                st.markdown("#### " + tr(label))
                value = getattr(draft, field)
                for item in value if isinstance(value, list) else [value]:
                    if hasattr(item, "model_dump"):
                        values = item.model_dump()
                        keys = ("partner", "status", "role") if "partner" in values and "status" in values else values
                        for key in keys:
                            text = values[key]
                            labels = {"id": "ID", "objective_ids": "Linked objectives", "activity_ids": "Linked activities",
                                "work_package_id": "Work package", "result_ids": "Linked results", "measurement_method": "Measurement method",
                                "description": "Description", "partner": "Partner", "role": "Recorded role text", "status": "Status",
                                "period": "Period", "mitigation": "Mitigation"}
                            if key == "status":
                                text = partner_status_label(text, language)
                            st.text(tr(labels.get(key, key)) + ": " +
                                (", ".join(text) if isinstance(text, list) else str(text)))
                    else:
                        st.text(item)
                if not value:
                    st.caption(tr("None provided."))
            if draft.generation_metadata:
                with st.expander(tr("Generation details")):
                    st.text(draft.generation_metadata.model_dump_json())
        st.markdown("#### " + tr("Structural checks"))
        st.caption(tr("These checks apply to the saved application draft. Step 03 checks the concept, so the two sets of findings can differ."))
        findings = check_draft_consistency(draft)
        if not findings:
            st.success(tr("No structural issues detected."))
        st.caption(tr("Structural checks cover required fields and references. They do not assess planning quality or confirm that dates are current."))
        if findings:
            errors = sum(item.severity.value == "error" for item in findings)
            warnings = len(findings) - errors
            if errors:
                st.error(tr("Approval is blocked by {count} structural errors. Open the check details.").format(count=errors))
            if warnings:
                st.warning(tr("{count} structural warnings need your attention.").format(count=warnings))
            with st.expander(tr("Structural check details"), expanded=errors > 0, key=prefix + "-check-details"):
                for finding in findings:
                    (st.error if finding.severity.value == "error" else st.warning)(finding.code + ": " + localize(finding.message,language,system_values=True))
    if draft:
        reference_date = date.today()
        observations = check_planning_advisories(draft, reference_date=reference_date)
        if observations:
            st.warning(tr("{count} planning observations need a context check.").format(count=len(observations)))
            with st.expander(tr("Planning observations (advisory)"), expanded=False, key=prefix + "-planning-observations"):
                st.caption(tr("Context-dependent wording checks, not structural errors or verified facts. One work package can be sufficient; confirm delivery, responsibilities and measurement."))
                st.caption(tr("Reference date: {date}. Advisory checks do not change the saved draft or approval.").format(date=reference_date.isoformat()))
                for observation in observations:
                    st.text(observation.code + ": " + tr(observation.message))
                    reference = reference_label(observation.element_id or "",language)
                    st.text(tr("Affected section / items") + ": " + reference +
                        (" / " + ", ".join(observation.related_ids) if observation.related_ids else ""))
    # Allocate final actions only after the document and its checks. The earlier
    # overview can still show the saved review without moving approval above it.
    if mistral_only and not review:
        ready, consent = render_mistral_consent(language, consent_key, operation_in_progress=controls_locked,
            generation_stage="review" if draft else "draft")
    main_controls = st.container(border=True, key=prefix + "-finalization")
    if review:
        with overview:
            _render_review_summary(review, tr, prefix, draft=draft, approved=project.state == ProjectState.APPROVED, language=language)
    if project.state == ProjectState.APPROVED:
        with main_controls:
            st.subheader(tr("Download approved documents"))
            st.success(tr(APPROVAL_EXPORT_LABEL))
            st.caption(tr(APPROVAL_SCOPE))
            try:
                markdown = export_approved_markdown(repository, project_id, language=document_language)
            except Exception:
                st.error(tr("This record could not be safely exported. Saved data was preserved."))
                return
            st.caption(tr("Word is an editable copy; PDF is for presentation. Downloads use the approved saved text, without applying AI suggestions."))
            try:
                word = export_approved_idea_paper_word(repository, project_id, language=document_language)
            except Exception:
                st.error(tr("The approved Word document could not be prepared. PDF, Markdown and the saved project are unchanged."))
            else:
                st.download_button(tr("Download Word"), data=word,
                    file_name="hankeluotsi-idea-paper-" + project_id[:8] + ".docx",
                    mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    key=prefix + "-idea-paper-word", on_click="ignore", type="primary", use_container_width=True)
            try:
                pdf = export_approved_idea_paper_pdf(repository, project_id, language=document_language)
            except Exception:
                st.error(tr("The approved idea paper PDF could not be prepared. The Markdown export and saved project are unchanged."))
            else:
                st.download_button(tr("Download PDF"), data=pdf,
                    file_name="hankeluotsi-idea-paper-" + project_id[:8] + ".pdf", mime="application/pdf",
                    key=prefix + "-idea-paper-pdf", on_click="ignore", use_container_width=True)
            st.caption(tr("Edits in Word are outside the app's approval and checks and do not update the saved project."))
            with st.expander(tr("Other export formats"), expanded=False):
                st.download_button(tr("Download Markdown"), data=markdown,
                    file_name="hankeluotsi-approved-" + project_id[:8] + ".md", mime="text/markdown",
                    key=prefix + "-export", on_click="ignore", use_container_width=True)
                st.caption(tr("Exports a Markdown (.md) file."))
        return
    # Reserve the main controls above Advanced, but read provider/consent before
    # calculating whether any generation action is safe to enable.
    action = None
    approve_requested = False
    with st.expander(tr("Advanced options"), expanded=False, key=prefix + "-advanced"):
        if mistral_only:
            provider = "mistral"
            if review:
                ready, consent = render_mistral_consent(language, consent_key, operation_in_progress=controls_locked)
        else:
            st.caption(tr("Local native generation disables reasoning per request. Unknown completion status remains recorded; validation is not expert quality assurance."))
            provider = st.selectbox(tr("Provider for the next generation"), ("local", "mistral"),
                format_func={"local": tr("Local Qwen (default)"), "mistral": tr("Mistral Cloud (optional)")}.get,
                key=prefix + "-provider", on_change=lambda: st.session_state.pop(consent_key, None))
            ready, confirmed = True, False
            if provider == "mistral":
                st.warning(tr("This action sends the saved fictional idea, concept and available draft to Mistral and may incur charges."))
                try:
                    check_configuration()
                except CloudError as error:
                    ready = False
                    st.info(tr(str(error)))
                confirmed = st.checkbox(tr("I confirm the saved source material is fictional and consent to cloud processing and possible charges for the next stage."),
                    key=consent_key, disabled=not ready)
                ready = ready and confirmed
            consent = CloudConsent(confirmed, confirmed)
        if draft:
            st.warning(tr("Generating a replacement overwrites this draft and removes its AI review. No draft history is kept."))
            replace_draft = st.checkbox(tr("Replace the current draft and invalidate its review. No draft history is kept."), key=prefix + "-replace-" + source)
            if st.button(tr("Regenerate draft"), key=prefix + "-draft", disabled=controls_locked or not ready or not replace_draft) and ready and replace_draft and not controls_locked:
                action = "draft"
        if review:
            st.warning(tr("A new AI review replaces the current review and requires a fresh approval confirmation."))
            replace_review = st.checkbox(tr("Replace the current AI review"), key=prefix + "-replace-review-" + source)
            st.caption(tr("To enable replacement, confirm Replace the current AI review above. The saved review stays unchanged until a new review succeeds."))
            if st.button(tr("Replace AI review"), key=prefix + "-review", disabled=controls_locked or not ready or not replace_review) and ready and replace_review and not controls_locked:
                action = "review"
    with main_controls:
        if not draft:
            st.subheader(tr("Create an application draft"))
            st.caption(tr("Generate a draft with Mistral, then read its checks and request an AI review before approval." if mistral_only
                else "Generate a draft first, then review it before approval. Optional generation settings are in Advanced options."))
            if st.button(tr("Generate draft"), key=prefix + "-draft", disabled=controls_locked or not ready, type="secondary" if controls_locked else "primary") and ready and not controls_locked:
                action = "draft"
        elif not review:
            st.subheader(tr("Review draft"))
            st.caption(tr("Draft saved. Read the draft and checks above, then request an AI review. Human approval and downloads follow the review."))
            if st.button(tr("Review draft"), key=prefix + "-review", disabled=controls_locked or not ready, type="secondary" if controls_locked else "primary") and ready and not controls_locked:
                action = "review"
        else:
            st.subheader(tr("Approve and export"))
            st.info(tr(APPROVAL_SCOPE))
            st.caption(tr("Before approving, review the checks and open the full AI review for all findings, missing information and uncertainties."))
            st.caption(tr("Approval locks this version. To change an approved draft, create a new project record. After approval, download the approved draft here."))
            blocked = any(item.severity.value == "error" for item in findings)
            if blocked:
                st.warning(tr("Resolve the structural errors shown above before approval. Draft replacement is available in Advanced options."))
            approved = st.checkbox(tr("I reviewed this draft, the findings and uncertainties. I approve the planning draft for export."),
                key=prefix + "-approve-consent-" + source, disabled=blocked or controls_locked)
            approve_requested = st.button(tr("Approve draft for export"), disabled=blocked or not approved or controls_locked,
                key=prefix + "-approve", type="secondary" if controls_locked else "primary", use_container_width=True) and approved and not blocked and not controls_locked
        if not ready and not mistral_only:
            st.info(tr("Generation is unavailable until cloud configuration and consent are complete in Advanced options. You can select Local Qwen there instead."))
    if action:
        operation_key = prefix + "-" + action + "-" + source
        operation = st.session_state.setdefault(operation_key, uuid.uuid4().hex)
        busy = False
        try:
            with st.spinner(tr("Generating and validating. Your last valid saved state is preserved on failure..."), show_time=True):
                method = service.generate_draft if action == "draft" else service.review_draft
                method(project_id, provider=provider, language=document_language, consent=consent,
                    operation_id=operation, expected_source=source)
            st.session_state[prefix + "-notice"] = (True, "Stage validated and saved.")
        except WorkflowBusyError:
            busy = True
            st.session_state[prefix + "-notice"] = ("busy", "Another operation is still running. No duplicate request was sent. Refresh status to load its result.")
        except CloudError as error:
            st.session_state[prefix + "-notice"] = (
                (False, _review_cloud_error_message(error), error.http_status, REVIEW_RETRY_NOTICE)
                if action == "review" else (False, str(error), error.http_status))
        except WorkflowError as error:
            st.session_state[prefix + "-notice"] = (
                (False, "AI review cited unsupported evidence and was not saved.", None, REVIEW_RETRY_NOTICE)
                if error.code == "unsupported_review_evidence" and provider == "mistral"
                else (False, str(error), error.http_status))
        except Exception:
            st.session_state[prefix + "-notice"] = (False, "The stage could not be validated or saved. Reload and check the provider or source; your saved data was preserved.")
        if not busy:
            st.session_state[prefix + "-reset-consent"] = consent_key
        st.rerun()
    if approve_requested:
        try:
            service.approve(project_id, operation_id=uuid.uuid4().hex, expected_source=source)
            st.session_state[prefix + "-notice"] = (True, "Current reviewed draft approved and locked.")
        except WorkflowBusyError:
            st.session_state[prefix + "-notice"] = ("busy", "Another operation is still running. No duplicate request was sent. Refresh status to load its result.")
        except Exception:
            st.session_state[prefix + "-notice"] = (False, "Approval was blocked. Check deterministic errors and reload the current reviewed draft.")
        st.rerun()

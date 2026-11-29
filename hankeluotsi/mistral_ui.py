"""Visible cloud consent, with configuration details kept out of the main action."""
import streamlit as st
import os
from pathlib import Path

from hankeluotsi.i18n import localize
from hankeluotsi.mistral_client import CloudConsent, CloudError, check_configuration
from hankeluotsi.mistral_planning import MODELS, SETTINGS


def render_mistral_consent(language, key, *, confirmation_in_form=False, operation_in_progress=False, generation_stage=None):
    tr = lambda message: localize(message, language)
    st.caption(tr("AI provider: Mistral"))
    if generation_stage in {"concept", "draft", "review"}:
        label = {"concept": "Concept generation", "draft": "Draft generation", "review": "AI review"}[generation_stage]
        st.caption(tr("Consent for the next action") + ": " + tr(label))
    st.warning(tr("Mistral processes the project source needed for this generation in the cloud and may incur charges. Use fictional information only."))
    model = None
    try:
        configured = check_configuration()
        if configured not in MODELS:
            raise CloudError("missing_model")
        model = configured
    except CloudError as error:
        st.error(tr(str(error)))
        st.caption(tr("Start this app from the PowerShell session containing MISTRAL_API_KEY and MISTRAL_MODEL. Another terminal's environment is not shared with an already running app."))
    with st.expander(tr("Technical details"), expanded=False, key=key + "-configuration"):
        configured_path = os.getenv("HANKELUOTSI_DB_PATH", "").strip()
        st.text(tr("Project database") + ": " + (Path(configured_path).name if configured_path else tr("Not configured")))
        if model:
            st.text(tr("Configured model") + ": " + model)
        st.text(tr("Planning profile") + ": professional-v1")
        st.text(tr("Output limits (concept / draft / review)") + ": " + " / ".join(str(SETTINGS[s].max_tokens) for s in ("concept", "draft", "review")))
        st.caption(tr("Configuration is checked locally. This does not verify API authentication or make a model request. Each generation makes one request without automatic retries."))
    confirmed = st.checkbox(tr("I confirm this source is fictional and consent to Mistral cloud processing and possible charges for this generation."),
        key=key, disabled=model is None or operation_in_progress)
    if model is not None and not confirmed and not operation_in_progress:
        st.caption(tr("Confirm cloud processing for this generation to enable the action."))
    # Form checkboxes arrive together with submission. Validate consent at the
    # service boundary; do not require an outside rerun that could lose typed fields.
    return model is not None and (confirmed or confirmation_in_form), CloudConsent(confirmed, confirmed)

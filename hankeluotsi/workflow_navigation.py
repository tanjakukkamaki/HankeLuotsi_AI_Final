"""Stateful workflow panels, independent of cached branding/presentation helpers."""

import streamlit as st

from hankeluotsi.i18n import localize
from hankeluotsi.consistency import check_concept_consistency
from hankeluotsi.repository import ProjectState


WORKFLOW_STAGES = (
    ("idea", "01", "Shape the idea", "A focused starting point"),
    ("concept", "02", "Build the concept", "A structured working draft"),
    ("explore", "03", "Check & explore", "Concept checks and optional funding research"),
    ("draft", "04", "Draft & review", "Draft, review and human approval"),
)


def _ui(message: str) -> str:
    return localize(message, st.session_state.get("ui_language", "en"))


def _remember_workflow_stage() -> None:
    # Native tabs expose their label; only the fixed number is language-independent.
    number = st.session_state["workflow_navigation"].split(" ", 1)[0]
    for stage, candidate, _, _ in WORKFLOW_STAGES:
        if number == candidate:
            st.session_state["workflow_stage"] = stage
            break


def stage_statuses(project=None):
    """Describe saved progress without marking AI content as verified."""
    if project is None:
        return ("Start here", "Not started", "Not started", "Not started")
    if project.concept is None:
        return ("Idea saved", "Next: generate concept", "Waiting for concept", "Waiting for concept")
    checks = "Checks need attention" if check_concept_consistency(project.concept) else "Concept checks complete"
    final = {ProjectState.CONCEPT_READY: "Next: generate draft", ProjectState.DRAFT_READY: "Next: review draft",
        ProjectState.REVIEWED: "Awaiting human approval", ProjectState.APPROVED: "Approved · downloads ready"}
    return ("Idea saved", "Concept saved", checks, final.get(project.state, "Next: generate draft"))


def render_workflow_navigation(project=None):
    """Keep all four panels mounted: navigating must not discard form edits."""
    stage = st.session_state.get("workflow_stage", "idea")
    if stage not in {item[0] for item in WORKFLOW_STAGES}:
        stage = "idea"
    st.session_state["workflow_stage"] = stage
    labels = [f"{number} {_ui(title)}  \n{_ui(status)}"
              for (_, number, title, _), status in zip(WORKFLOW_STAGES, stage_statuses(project))]
    # Labels change with language; reconstruct the widget value from canonical state.
    active = next(index for index, item in enumerate(WORKFLOW_STAGES) if item[0] == stage)
    st.session_state["workflow_navigation"] = labels[active]
    return st.tabs(labels, key="workflow_navigation", on_change=_remember_workflow_stage)

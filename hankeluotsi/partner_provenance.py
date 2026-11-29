"""Conservative partner provenance from stored fields, never prose keyword guesses."""

from hankeluotsi.consistency import FindingSeverity
from hankeluotsi.draft_checks import DraftFinding
from hankeluotsi.i18n import localize


SOURCE_NOTE = "User input is recorded information, not independently verified facts. Named partners are potential partners; draft content is AI proposals and open questions remain unresolved."
PARTNER_NOTICE = "Partner commitments are unconfirmed in this app. Treat all organiser, role and resource statements as proposals requiring direct confirmation. Approving the draft does not confirm partnerships."
ROLE_ERROR = "The draft marked a partner role as provided, but this input records only potential partner names, not confirmed responsibilities. It was not saved; use proposed or unknown roles."


def source_provenance():
    return {"user_input": "user_supplied_not_independently_verified", "partners": "potential_names_only",
        "ai_content": "proposals_not_confirmed_facts", "partner_role_confirmation_recorded": False}


def check_partner_provenance(idea, draft=None):
    """A confirmation warning, separate from persisted structural/approval checks.

    The existing idea contract has no role/commitment confirmation field. Even
    a legacy model-supplied `provided` tag is not evidence of a commitment.
    This does not claim to identify every unsupported statement in free text.
    """
    if idea.partners or (draft is not None and draft.partner_roles):
        return [DraftFinding("PARTNER_COMMITMENTS_UNCONFIRMED", FindingSeverity.WARNING,
            PARTNER_NOTICE, "partner_roles")]
    return []


def partner_status_label(status, language):
    return localize({"provided": "Recorded source claim; unverified",
        "proposed": "AI proposal; confirmation required", "unknown": "Unknown; confirmation required"}[status], language)

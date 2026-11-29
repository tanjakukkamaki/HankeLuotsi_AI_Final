"""Source-selected review citations. Models select IDs; application copies exact text."""

import hashlib
from itertools import zip_longest
from typing import Annotated

from pydantic import Field, StringConstraints, model_validator

from hankeluotsi.draft_checks import EVIDENCE_ENTITY_SECTIONS, NON_EVIDENCE_FIELDS, evidence_text, validate_review_evidence
from hankeluotsi.draft_schemas import ApplicationDraft, DraftText, ReviewFinding, ReviewReport
from hankeluotsi.schemas import NonBlank, StrictModel


class EvidenceSelection(StrictModel):
    evidence_id: Annotated[str, StringConstraints(pattern=r"^E[1-9]\d*$")]
    observation: DraftText = Field(description="Actual weakness and why it matters, supported by selected source evidence; advisory, not a certified rule.")
    suggestion: DraftText = Field(description="Actionable improvement and information a human must confirm; do not invent facts or commitments.")
    severity: Annotated[str, StringConstraints(pattern=r"^(major|minor|question)$")]


class ReviewSelection(ReviewReport):
    findings: list[EvidenceSelection] = Field(max_length=12)
    uncertainties: list[NonBlank] = Field(min_length=1, max_length=5)

    @model_validator(mode="after")
    def no_exact_repeated_findings(self):
        keys = [(item.evidence_id, " ".join(item.observation.casefold().split()),
                 " ".join(item.suggestion.casefold().split())) for item in self.findings]
        if len(set(keys)) != len(keys):
            raise ValueError("Review repeats an identical evidence-selected finding")
        return self


def _digest(draft):
    return hashlib.sha256(draft.model_dump_json().encode("utf-8")).hexdigest()


def _leaves(value, path=""):
    if isinstance(value, str):
        if value.strip():
            yield path, value
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _leaves(item, path + "." + str(index))
    elif isinstance(value, dict):
        for field, item in value.items():
            if field not in NON_EVIDENCE_FIELDS:
                yield from _leaves(item, path + "." + field)


def build_evidence_catalog(draft: ApplicationDraft, *, max_entries=48, max_characters=6000, max_excerpt=240):
    if not (1 <= max_entries <= 64 and 1 <= max_characters <= 12000 and 1 <= max_excerpt <= 500):
        raise ValueError("Evidence catalogue limits are out of bounds")
    groups = []
    for field, value in draft.model_dump(mode="json").items():
        if field in {"schema_version", "generation_metadata"}:
            continue
        if field in EVIDENCE_ENTITY_SECTIONS:
            for item in value:
                groups.append([(item["id"], path, text) for path, text in _leaves(item, field + "." + item["id"])])
        else:
            groups.append([(field, path, text) for path, text in _leaves(value, field)])
    # Breadth first gives each section/entity an initial citation before extra detail.
    candidates = [item for row in zip_longest(*groups) for item in row if item is not None]
    entries, size, partial = [], 0, False
    for reference, location, text in candidates:
        text = text.strip()
        quote = text[:max_excerpt]
        if len(text) > max_excerpt and not text[max_excerpt].isspace():
            # Drop the unfinished token, or omit a single overlong token.
            end = next((i for i in range(len(quote) - 1, -1, -1) if quote[i].isspace()), 0)
            quote = quote[:end]
        quote = quote.rstrip()
        if not quote:
            partial = True
            continue
        if len(entries) >= max_entries or size + len(quote) > max_characters:
            partial = True
            continue
        partial = partial or len(quote) < len(text)
        entries.append({"evidence_id": "E" + str(len(entries) + 1), "reference": reference,
            "location": location, "quote": quote})
        size += len(quote)
    return {"version": "review_evidence_v1", "draft_sha256": _digest(draft), "partial": partial, "entries": entries}


def _indexed_reference(value, path):
    """Resolve an exact indexed source leaf without accepting metadata or references."""
    for segment in path.split("."):
        if isinstance(value, list) and segment.isascii() and segment.isdecimal() and int(segment) < len(value):
            value = value[int(segment)]
        elif isinstance(value, dict) and segment not in NON_EVIDENCE_FIELDS and segment in value:
            value = value[segment]
        else:
            raise ValueError("Review reference does not identify an exact cited draft field")
    if not isinstance(value, str):
        raise ValueError("Review reference does not identify an exact cited draft field")
    return value


def _selected_reference(draft, source):
    section, _, relative_path = source["location"].partition(".")
    if section in EVIDENCE_ENTITY_SECTIONS:
        entity, _, field = relative_path.partition(".")
        if (not field or entity != source["reference"]
                or not any(item.id == entity for item in getattr(draft, section))):
            raise ValueError("Review selection does not match the cited draft field")
        reference = relative_path
        text = evidence_text(draft, reference)
    else:
        if section != source["reference"] or section in {"schema_version", "generation_metadata"}:
            raise ValueError("Review selection does not match the cited draft field")
        reference = section
        value = getattr(draft, section, None)
        # Validate the exact row/field while keeping the persisted aggregate reference
        # readable by earlier versions of the export and approval gate.
        text = _indexed_reference(draft.model_dump(mode="json").get(section), relative_path) if relative_path else value
    if not isinstance(text, str) or not source["quote"] or not text.strip().startswith(source["quote"]):
        raise ValueError("Review selection does not match the cited draft field")
    return reference


def resolve_review_selection(draft: ApplicationDraft, selection: ReviewSelection, catalogue, *, language="en"):
    if language not in ("fi", "en") or catalogue.get("draft_sha256") != _digest(draft):
        raise ValueError("Evidence catalogue does not match the current source")
    entries = catalogue["entries"]
    index = {item["evidence_id"]: item for item in entries}
    if len(index) != len(entries):
        raise ValueError("Evidence catalogue has duplicate selectors")
    findings = []
    for item in selection.findings:
        if item.evidence_id not in index:
            raise ValueError("Review selected evidence outside the supplied catalogue")
        source = index[item.evidence_id]
        findings.append(ReviewFinding(reference=_selected_reference(draft, source), evidence_quote=source["quote"],
            observation=item.observation, suggestion=item.suggestion, severity=item.severity))
    notice = ("Sovellus poimi lainaukset lähteestä; AI-havaintojen oikeellisuutta ei ole vahvistettu."
        if language == "fi" else "The application copied source quotations; AI observations remain unverified suggestions.")
    if catalogue["partial"]:
        if catalogue.get("full_source_supplied") is True:
            notice += (" Lainausluettelo on rajattu; koko luonnos annettiin arvioijalle."
                if language == "fi" else " The citation catalogue is bounded; the full draft was supplied to the reviewer.")
        else:
            notice += (" Arvio perustuu rajattuihin otteisiin eikä välttämättä kata kaikkea tekstiä."
                if language == "fi" else " Review used bounded excerpts and may not cover all source text.")
    payload = selection.model_dump(mode="json", exclude={"findings"})
    payload["findings"] = [f.model_dump(mode="json") for f in findings]
    payload["uncertainties"] = [*selection.uncertainties, notice]
    review = ReviewReport.model_validate(payload)
    # This exact, field-scoped validation is retained, including after application resolution.
    validate_review_evidence(draft, review)
    return review

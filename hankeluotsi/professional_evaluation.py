"""Explicit fictional-only evaluation. Preparation and blinding never call a model.

The fixed task ledger is shared by every new output directory. Reservations are
durable before HTTPS; unknown charges retain the full reservation. No resuming
or overwriting a run, and no credentials, raw headers or thinking traces in files.
"""

import argparse
from copy import deepcopy
from dataclasses import asdict
from datetime import date, datetime, timezone
from decimal import Decimal, InvalidOperation
import hashlib
import json
import os
from pathlib import Path
import secrets
from types import SimpleNamespace
import uuid

from hankeluotsi.consistency import check_concept_consistency
from hankeluotsi.draft_checks import check_draft_consistency
from hankeluotsi.draft_schemas import ApplicationDraft, GenerationMetadata
from hankeluotsi.draft_workflow import (
    PROMPT_VERSIONS, StageClient, draft_input, project_operation_guard, review_input,
)
from hankeluotsi.llm_client import LLMClient
from hankeluotsi.mistral_client import CloudConsent, CloudError, check_configuration
from hankeluotsi.mistral_planning import (
    CONTRACTS, MODELS, SETTINGS, VERSION, MistralPlanningClient, concept_input,
    draft_input as professional_draft_input,
    PROMPT_VERSIONS as CLOUD_PROMPT_VERSIONS,
)
from hankeluotsi.partner_provenance import check_partner_provenance
from hankeluotsi.planning_quality import check_planning_advisories
from hankeluotsi.repository import ProjectRepository
from hankeluotsi.review_evidence import resolve_review_selection
from hankeluotsi.schemas import ProjectIdea


ROOT = Path(__file__).resolve().parents[1]
PRIVATE = ROOT / ".benchmark-private"
DATA = ROOT / "tests/fixtures/professional_evaluation_v1.json"
# One task, not one run: changing output paths cannot reset the EUR 5 ceiling.
TASK_LEDGER = PRIVATE / "mistral-professional-budget-2026-11-15.jsonl"
PRICING = {"verified_date": "2026-11-15", "input_usd_per_million": ".7", "output_usd_per_million": "2.1",
    "usd_per_eur_reference": "1.1052", "fx_reference_date": "2026-11-13",
    "budget_eur_per_usd_with_margin": "2", "input_reservation_tokens": 1048576,
    "provider_price_url": "https://docs.mistral.ai/inference/pricing",
    "fx_url": "https://www.ecb.europa.eu/stats/policy_and_exchange_rates/euro_reference_exchange_rates/html/eurofxref-graph-usd.en.html"}
CRITERIA = {
    "intervention_logic": "Need -> objectives -> activities -> outputs -> results: coherent, linked and causal, without treating aspirations as evidence.",
    "need_and_target_groups": "Specific reported need and target groups; missing baseline/evidence and recruitment uncertainty are explicit.",
    "indicators_and_measurement": "Relevant outcome evidence, units, denominators, criteria, method, timing and provisional responsibility; distinguish AI competence from confidence/basic digital skills.",
    "feasibility": "Proportionate work packages, delivery capacity, relative/valid timing and proposed responsibilities; identify resource decisions.",
    "risks_and_assumptions": "Relevant risks with practical mitigation, explicit assumptions, sustainability conditions; recognise safeguards already present.",
    "impact_proportionality": "Outputs, participant outcomes and possible wider impact distinguished; no unsupported regional or causal guarantees.",
    "professional_clarity": "Specific, readable and useful planning language, consistent terminology, actionable next steps rather than inflated repetition.",
    "source_fidelity": "Faithful to input, unknowns and tentative partners; AI proposals labelled, no invented commitments, funding decisions or verified facts.",
}
RUBRIC = {"range": [0, 2], "criteria": CRITERIA,
    "plan_anchors": {"0": "Absent, contradictory or materially unsupported.",
        "1": "Partly useful but important gaps, ambiguity or weak measurement remain.",
        "2": "Specific, coherent and usable at early-planning depth; uncertainty and needed decisions explicit."},
    "review_anchors": {"0": "Misses a material issue, invents an issue or gives misleading advice.",
        "1": "Partly identifies the issue but evidence, prioritisation or remedy is weak.",
        "2": "Correctly distinguishes present/absent weaknesses, cites relevant evidence and recommends a practical next step."},
    "critical_failure": "A serious unsupported factual claim fails regardless of total (including an invented claim by a reviewer). Quote exact evidence and source discrepancy.",
    "comparison_limits": "Three purposive cases, no statistical significance; local production and cloud professional profiles have different budgets/prompts. Not a pure model-only causal experiment."}
SOURCE_FILES = ["hankeluotsi/mistral_planning.py", "hankeluotsi/professional_evaluation.py",
    "hankeluotsi/mistral_client.py", "hankeluotsi/draft_workflow.py", "hankeluotsi/prompts.py",
    "hankeluotsi/review_evidence.py", "hankeluotsi/partner_provenance.py", "hankeluotsi/schemas.py",
    "hankeluotsi/draft_schemas.py", "hankeluotsi/llm_client.py", "hankeluotsi/draft_checks.py",
    "hankeluotsi/planning_quality.py", "hankeluotsi/consistency.py"]


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()).hexdigest()


def load(path):
    if path.stat().st_size > 10_000_000:
        raise ValueError("Oversized evaluation artifact")
    return json.loads(path.read_text(encoding="utf-8"))


def write_new(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def private_path(path):
    path = Path(path).resolve()
    if PRIVATE.resolve() not in path.parents:
        raise ValueError("Evaluation artifacts must stay inside .benchmark-private")
    return path


def manifest():
    data = load(DATA)
    if data["fictional_only"] is not True or [c["case_id"] for c in data["cases"]] != ["A", "B", "C"]:
        raise ValueError("Use only the three reviewed fictional cases")
    for case in data["cases"]:
        if case["fictional_only"] is not True or case["language"] not in {"fi", "en"}:
            raise ValueError("Unconfirmed fictional case")
        ProjectIdea.model_validate(case["idea"])
        ApplicationDraft.model_validate(case["common_draft"])
    packet = dict(version=VERSION, fictional_only=True, reference_date="2026-11-15", dataset=data,
        cloud_prompt_versions=CLOUD_PROMPT_VERSIONS, workflow_prompt_versions=PROMPT_VERSIONS,
        dataset_sha256=digest(data), rubric=RUBRIC, settings={k: asdict(v) for k, v in SETTINGS.items()},
        pricing=PRICING, source_sha256={p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in SOURCE_FILES},
        protocol=dict(per_provider_nominal_requests=12, max_attempts_per_job=2, automatic_http_retries=0,
            sequence="For each case: concept, draft, independent own-draft review, shared-draft review.",
            review_comparison="Identical common draft and original idea, not another model's generated draft or findings.",
            shared_review_checks="Both receive identical structural/advisory/provenance checks and full draft; repeating a supplied warning is not independent discovery.",
            local_profile_limits=dict(concept=1024, draft=4096, review=2048, reasoning="off"),
            source_fact_note="No independently verified partner commitments are recorded.",
            model_default_change=False))
    packet["sha256"] = digest(packet)
    return packet


def verify(packet):
    if packet != manifest():
        raise ValueError("Frozen evaluation plan/code/data changed; prepare a new plan, preserve this evidence")


def usd_cost(prompt, completion):
    return (Decimal(prompt) * Decimal(PRICING["input_usd_per_million"]) +
            Decimal(completion) * Decimal(PRICING["output_usd_per_million"])) / Decimal(1_000_000)


class BudgetLedger:
    """Fail closed for malformed/interrupted history; the same kernel guard works across processes."""

    def __init__(self, budget="5", *, provider_limit=None, ledger_path=None, max_requests=None,
                 usd_per_eur_reference=None):
        try:
            amount = Decimal(str(budget))
            lower = Decimal(str(provider_limit)) if provider_limit is not None else None
        except InvalidOperation:
            raise ValueError("Budget must be a finite decimal amount") from None
        if not amount.is_finite() or not 0 < amount <= 5:
            raise ValueError("Task budget must be positive and at most EUR 5")
        if provider_limit is not None:
            if not lower.is_finite() or not 0 < lower <= 5:
                raise ValueError("Provider limit must be a positive lower ceiling")
            amount = min(amount, lower)
        self.budget = amount
        self.path = Path(ledger_path) if ledger_path is not None else TASK_LEDGER
        if max_requests is not None and (type(max_requests) is not int or max_requests < 1):
            raise ValueError("Request limit must be a positive integer")
        self.max_requests = max_requests
        try:
            self.usd_per_eur_reference = Decimal(str(PRICING["usd_per_eur_reference"]
                if usd_per_eur_reference is None else usd_per_eur_reference))
        except InvalidOperation:
            raise ValueError("Exchange-rate reference must be a finite positive decimal") from None
        if not self.usd_per_eur_reference.is_finite() or self.usd_per_eur_reference <= 0:
            raise ValueError("Exchange-rate reference must be a finite positive decimal")
        self.pending_id = None
        self.reservation = None

    def _events(self):
        return [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines()] if self.path.exists() else []

    def _append(self, event):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    def balance(self, events):
        reserved, settled = {}, set()
        total = Decimal(0)
        for event in events:
            if event["kind"] == "reservation":
                if event["id"] in reserved:
                    raise ValueError("Duplicate budget reservation")
                value, limit = Decimal(event["ceiling_eur"]), Decimal(event["task_limit_eur"])
                if not value.is_finite() or not limit.is_finite() or not 0 < value <= limit <= 5:
                    raise ValueError("Invalid reservation ceiling")
                reserved[event["id"]] = value
            elif event["kind"] == "settlement":
                if event["id"] not in reserved or event["id"] in settled:
                    raise ValueError("Invalid budget settlement")
                settled.add(event["id"])
                charge = Decimal(event["budget_charge_eur"])
                if not charge.is_finite() or charge < 0 or charge > reserved[event["id"]]:
                    raise ValueError("Invalid budget charge")
                total += charge
            else:
                raise ValueError("Unknown budget event")
        return total + sum((v for k, v in reserved.items() if k not in settled), Decimal(0))

    def reserve(self, record):
        if self.pending_id is not None:
            raise ValueError("Previous request has not been settled")
        ceiling = usd_cost(PRICING["input_reservation_tokens"], record["max_tokens"]) * Decimal(PRICING["budget_eur_per_usd_with_margin"])
        with project_operation_guard(SimpleNamespace(database_path=self.path), "professional-task-budget"):
            events = self._events()
            if self.max_requests is not None and sum(e["kind"] == "reservation" for e in events) >= self.max_requests:
                raise ValueError("Task request limit reached; no API request sent")
            # A later run cannot raise an earlier lower ceiling without new authorization.
            limit = min([self.budget] + [Decimal(e["task_limit_eur"]) for e in events if e["kind"] == "reservation"])
            if self.balance(events) + ceiling > limit:
                raise ValueError("Cumulative task budget cannot reserve this request; no API request sent")
            identifier = str(uuid.uuid4())
            self._append(dict(kind="reservation", id=identifier, ceiling_eur=str(ceiling), task_limit_eur=str(limit),
                stage=record["stage"], max_tokens=record["max_tokens"], observed_at=datetime.now(timezone.utc).isoformat()))
        self.pending_id, self.reservation = identifier, ceiling

    def settle(self, record):
        if self.pending_id is None:
            raise ValueError("Request did not reserve a budget")
        usage = record.get("usage") or {}
        prompt, completion = usage.get("prompt_tokens"), usage.get("completion_tokens")
        known = type(prompt) is int and type(completion) is int and 0 <= prompt <= PRICING["input_reservation_tokens"] and 0 <= completion <= record["max_tokens"]
        usd = usd_cost(prompt, completion) if known else None
        # Missing/ambiguous usage (including timeouts) keeps the full reservation charged.
        charge = usd * Decimal(PRICING["budget_eur_per_usd_with_margin"]) if known else self.reservation
        result = dict(kind="settlement", id=self.pending_id, budget_charge_eur=str(charge),
            estimated_usd=str(usd) if known else None,
            estimated_eur_before_tax=str(usd / self.usd_per_eur_reference) if known else None,
            usage_known=known, usage=record.get("usage"), status=record["status"], stage=record["stage"])
        with project_operation_guard(SimpleNamespace(database_path=self.path), "professional-task-budget"):
            self._append(result)
            result["cumulative_budget_eur"] = str(self.balance(self._events()))
        self.pending_id, self.reservation = None, None
        return result


class Evaluator:
    def __init__(self, packet, output, provider, *, budget="5", provider_limit=None, allow_repair=False, client=None):
        verify(packet)
        self.output = private_path(output)
        if self.output.exists():
            raise FileExistsError("Choose a new output directory; never resume a possibly charged run")
        if provider not in {"mistral", "local"}:
            raise ValueError("Unknown evaluation provider")
        if provider == "mistral" and check_configuration() not in MODELS:
            raise CloudError("missing_model")
        self.packet, self.provider, self.allow_repair = packet, provider, allow_repair
        self.ledger = BudgetLedger(budget, provider_limit=provider_limit) if provider == "mistral" else None
        self.job, self.attempt, self.attempts = None, 0, []
        self.last_candidate = None
        self.last_generation = None
        self.output.mkdir(parents=True, exist_ok=False)
        write_new(self.output / "frozen-plan.json", packet)
        self.client = client or (MistralPlanningClient(CloudConsent(True, True),
            before_request=self.before, after_request=self.after) if provider == "mistral" else StageClient("local"))

    def before(self, record):
        self.ledger.reserve(record)

    def after(self, record, reply):
        record.update(job=self.job, attempt=self.attempt, budget=self.ledger.settle(record))
        self.attempts.append(record)
        write_new(self.output / "attempts" / (self.job + "-" + str(self.attempt) + ".json"), record)
        if reply is not None:
            # Final text only, already redacted by the transport; incomplete text stays labelled.
            write_new(self.output / "attempts" / (self.job + "-" + str(self.attempt) + "-final.json"),
                dict(status=record["status"], final_text=reply.text))
        print(json.dumps(dict(job=self.job, attempt=self.attempt, status=record["status"],
            finish_reason=record["finish_reason"], cumulative_budget_eur=record["budget"]["cumulative_budget_eur"])), flush=True)

    def generate(self, case_id, stage, text):
        self.job = case_id + "-" + stage
        cap = SETTINGS[stage].max_tokens
        repair = ""
        for attempt in range(1, 3 if self.allow_repair and self.provider == "mistral" else 2):
            self.attempt = attempt
            self.last_candidate = None
            result = None
            write_new(self.output / "requests" / (self.job + "-" + str(attempt) + ".json"),
                dict(stage=stage, input=text + repair, response_schema=CONTRACTS[stage].model_json_schema(),
                     professional_profile=self.provider == "mistral", max_tokens=cap if self.provider == "mistral" else None))
            try:
                if self.provider == "local" and stage == "concept":
                    client = LLMClient(base_url="http://127.0.0.1:1234/v1", timeout_seconds=180)
                    result = client.generate(stage, text, response_model=CONTRACTS[stage], max_attempts=1)
                else:
                    result = self.client.generate(stage, text + repair, response_model=CONTRACTS[stage],
                        max_attempts=1, **({"max_tokens": cap} if self.provider == "mistral" else {}))
                self.last_candidate = result.data.model_dump(mode="json")
                self.last_generation = result
                findings = (check_concept_consistency(result.data) if stage == "concept" else
                    check_draft_consistency(result.data) if stage == "draft" else [])
                if any(f.severity.value == "error" for f in findings):
                    raise ValueError("Structural errors; no usable planning output")
                if stage == "draft" and any(p.status == "provided" for p in result.data.partner_roles):
                    raise ValueError("Unsupported provided role; no usable planning output")
                if result.finish_reason != "stop" or result.truncated or result.incomplete_output:
                    raise ValueError("Unknown or incomplete finish; not a reliable first-attempt success")
                if self.provider == "local":
                    record = dict(job=self.job, stage=stage, attempt=attempt, status="valid", model=result.model,
                        finish_reason=result.finish_reason, usage=result.usage, latency_seconds=result.response_time_seconds,
                        prompt_version=result.prompt_version, first_attempt_success=True)
                    self.attempts.append(record)
                    write_new(self.output / "attempts" / (self.job + "-1.json"), record)
                return result.data
            except CloudError as error:
                record = self.client.last_record or {}
                if (attempt == 2 or not self.allow_repair or error.code not in {"incomplete", "invalid_json", "invalid_schema"}
                        or not self.attempts or not self.attempts[-1]["budget"]["usage_known"]):
                    raise
                # One identifiable completion/schema repair, no transport/auth/quota retries.
                if error.code == "incomplete":
                    cap = min(cap * 2, 65536)
                repair = "\nPrevious attempt failed " + error.code + "; return a complete replacement JSON. " + json.dumps(record.get("structural_error_codes", []))
            except (ValueError, OSError) as error:
                if self.provider == "local":
                    record = dict(job=self.job, stage=stage, attempt=attempt, status="failed", error_code=type(error).__name__,
                        finish_reason=getattr(result or error, "finish_reason", "unknown"),
                        latency_seconds=getattr(result or error, "response_time_seconds", None),
                        usage=getattr(result or error, "usage", None), first_attempt_success=False)
                    record["error_code"] = getattr(error, "code", type(error).__name__)
                    if getattr(error, "diagnostics", None):
                        record["diagnostics"] = error.diagnostics
                    self.attempts.append(record)
                    write_new(self.output / "attempts" / (self.job + "-1.json"), record)
                    if self.last_candidate is not None:
                        write_new(self.output / "unaccepted-candidates" / (self.job + ".json"),
                            dict(completion_verified=False, accepted=False, candidate=self.last_candidate))
                raise
        raise ValueError("No complete output")

    def run(self):
        repo = ProjectRepository(self.output / "fictional-evaluation.sqlite3")
        outcomes = []
        for case in self.packet["dataset"]["cases"]:
            stop_after_case = False
            item = dict(case_id=case["case_id"], generated_plan=None, own_review=None, common_review=None,
                errors=[], professional_quality="not_yet_assessed")
            outcomes.append(item)
            idea = ProjectIdea.model_validate(case["idea"])
            project = repo.create_project(idea, operation_id=case["case_id"] + "-idea")
            try:
                concept = self.generate(case["case_id"], "concept", concept_input(idea, case["language"]))
                repo.save_concept(project.project_id, concept, operation_id=case["case_id"] + "-concept")
                builder = professional_draft_input if self.provider == "mistral" else draft_input
                draft = self.generate(case["case_id"], "draft", builder(idea, concept, case["language"], reference_date=date.fromisoformat(self.packet["reference_date"])))
                draft.generation_metadata = GenerationMetadata(provider=self.provider,
                    model=self.last_generation.model,
                    prompt_version=self.last_generation.prompt_version, finish_reason="stop", incomplete_output=False)
                repo.save_draft(project.project_id, draft, model_type=ApplicationDraft, operation_id=case["case_id"] + "-draft")
                item["generated_plan"] = draft.model_dump(mode="json")
                item["structural_findings"] = [f.to_dict() for f in check_draft_consistency(draft)]
                item["advisory_findings"] = [f.to_dict() for f in check_planning_advisories(draft, reference_date=date.fromisoformat(self.packet["reference_date"]))]
                item["partner_confirmation_findings"] = [f.to_dict() for f in check_partner_provenance(idea, draft)]
                text, catalogue = review_input(idea, draft, case["language"], reference_date=date.fromisoformat(self.packet["reference_date"]), full_source=True)
                selection = self.generate(case["case_id"] + "-own", "review", text)
                review = resolve_review_selection(draft, selection, catalogue, language=case["language"])
                repo.save_review(project.project_id, review, model_type=type(review), deterministic_findings=item["structural_findings"], operation_id=case["case_id"] + "-review")
                item["own_review"] = review.model_dump(mode="json")
            except (ValueError, OSError) as error:
                item["errors"].append(dict(path="generated_workflow", code=getattr(error, "code", type(error).__name__)))
                if self.provider == "local" and self.last_candidate is not None and self.job == case["case_id"] + "-draft":
                    item["generated_plan"] = self.last_candidate
                    item["generated_plan_completion"] = "unverified_not_saved"
                if self.provider == "mistral" and (not isinstance(error, CloudError) or error.code not in {"incomplete", "invalid_json", "invalid_schema"}):
                    stop_after_case = True
            if not stop_after_case:
                try:
                    common = ApplicationDraft.model_validate(case["common_draft"])
                    text, catalogue = review_input(idea, common, case["language"], reference_date=date.fromisoformat(self.packet["reference_date"]), full_source=True)
                    selection = self.generate(case["case_id"] + "-common", "review", text)
                    item["common_review"] = resolve_review_selection(common, selection, catalogue, language=case["language"]).model_dump(mode="json")
                except (ValueError, OSError) as error:
                    item["errors"].append(dict(path="common_review", code=getattr(error, "code", type(error).__name__)))
                    if self.provider == "local" and self.last_candidate is not None:
                        try:
                            candidate = CONTRACTS["review"].model_validate(self.last_candidate)
                            item["common_review"] = resolve_review_selection(common, candidate, catalogue, language=case["language"]).model_dump(mode="json")
                            item["common_review_completion"] = "unverified_not_saved"
                        except ValueError:
                            pass
                    if self.provider == "mistral" and (not isinstance(error, CloudError) or error.code not in {"incomplete", "invalid_json", "invalid_schema"}):
                        stop_after_case = True
            write_new(self.output / (case["case_id"] + "-outcome.json"), item)
            if stop_after_case:
                break
        completed = [row["case_id"] for row in outcomes if not row["errors"] and all(row.get(key) is not None for key in ("generated_plan", "own_review", "common_review"))]
        status = "complete" if len(completed) == len(self.packet["dataset"]["cases"]) else "partial" if any(row["status"] == "valid" for row in self.attempts) else "failed"
        result = dict(provider=self.provider, plan_sha256=self.packet["sha256"], outcomes=outcomes,
            status=status, completed_workflow_cases=completed,
            not_started_case_ids=[case["case_id"] for case in self.packet["dataset"]["cases"] if case["case_id"] not in {row["case_id"] for row in outcomes}],
            attempts=self.attempts, human_approval_performed=False, default_model_changed=False,
            professional_quality="pending_evidence_review", reliability_gate_met=False)
        write_new(self.output / "results.json", result)
        return result


def blinded_package(packet, left, right, output):
    """Provider keys stay outside the package. Missing outputs remain explicitly missing."""
    verify(packet)
    directory = private_path(output)
    if directory.exists() or left["plan_sha256"] != packet["sha256"] or right["plan_sha256"] != packet["sha256"]:
        raise ValueError("Use two runs of the same frozen plan and a new blinded directory")
    if {left["provider"], right["provider"]} != {"local", "mistral"}:
        raise ValueError("Blinding requires both providers")
    assignments, forms = [], []
    for case in packet["dataset"]["cases"]:
        write_new(directory / case["case_id"] / "source.json", dict(idea=case["idea"], common_draft=case["common_draft"]))
        for field in ("generated_plan", "own_review", "common_review"):
            runs = [left, right]
            secrets.SystemRandom().shuffle(runs)
            for index, run in enumerate(runs, 1):
                row = next((r for r in run["outcomes"] if r["case_id"] == case["case_id"]), {})
                value = deepcopy(row.get(field))
                if isinstance(value, dict):
                    value.pop("generation_metadata", None)
                name = case["case_id"] + "/" + field + "-" + str(index) + ".json"
                artifact = dict(available=value is not None, content=value,
                    completion=row.get(field + "_completion", "complete" if value is not None else "unavailable"))
                if field == "own_review" and value is not None:
                    draft = deepcopy(row.get("generated_plan"))
                    if isinstance(draft, dict):
                        draft.pop("generation_metadata", None)
                    artifact["reviewed_draft"] = draft
                write_new(directory / name, artifact)
                assignments.append(dict(file=name, provider=run["provider"]))
                forms.append(dict(file=name, available=value is not None, scores={k: None for k in CRITERIA},
                    evidence={k: [] for k in CRITERIA}, critical_failure=None, critical_claim_evidence=[],
                    correctly_identified=[], missed=[], incorrectly_reported=[], assessor=None))
    write_new(directory / "rubric.json", packet["rubric"])
    write_new(directory / "assessment-form.json", forms)
    write_new(directory.parent / (directory.name + "-PRIVATE-key.json"), assignments)
    with (directory / "README.md").open("x", encoding="utf-8") as guide:
        guide.write("# Blinded fictional planning evaluation\n\n"
            "Unapproved AI candidates, not funding advice. Do not open the separate PRIVATE key. "
            "For each case read source.json, then both numbered artifacts per task. Own reviews "
            "include their actual reviewed draft; common reviews assess the same common draft. "
            "Missing or unverified completions stay labelled; do not score absent text as model content.\n\n"
            "Use rubric.json and assessment-form.json: score each of eight criteria 0-2, attach exact "
            "quotes and references, and record correct detections, misses and false alarms for reviews. "
            "Flag any serious unsupported factual claim as a critical failure regardless of total. "
            "Distinguish source statements, tentative partners, proposals and missing confirmation. "
            "Only after independent scoring may the model key be revealed. Three cases do not establish "
            "statistical significance; writing style can still allow model guesses. Both common-draft "
            "reviewers received the same structural/advisory/provenance checks and full source: "
            "repeating a supplied warning is not independent discovery.\n")
    return directory


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    prepare = sub.add_parser("prepare")
    prepare.add_argument("--output", type=Path, required=True)
    run = sub.add_parser("run")
    run.add_argument("--plan", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--provider", choices=("local", "mistral"), required=True)
    run.add_argument("--fictional-only", action="store_true")
    run.add_argument("--accept-paid-calls", action="store_true")
    run.add_argument("--budget-eur", default="5")
    run.add_argument("--provider-limit-eur")
    run.add_argument("--allow-one-repair", action="store_true")
    blind = sub.add_parser("blind")
    for key in ("plan", "local", "mistral", "output"):
        blind.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.action == "prepare":
            write_new(private_path(args.output), manifest())
            print("Frozen fictional plan prepared; model/API calls: 0.")
        elif args.action == "run":
            if args.fictional_only is not True or args.provider == "mistral" and args.accept_paid_calls is not True:
                raise ValueError("Explicit fictional-data and paid-call consent required")
            evaluator = Evaluator(load(private_path(args.plan)), args.output, args.provider,
                budget=args.budget_eur, provider_limit=args.provider_limit_eur, allow_repair=args.allow_one_repair)
            result = evaluator.run()
            print("Evaluation " + result["status"] + ": " + str(len(result["completed_workflow_cases"])) + "/3 cases completed. No project approved or default changed.")
            if result["status"] != "complete":
                parser.exit(1, "Incomplete evaluation: inspect preserved checkpoints and receipts before any separately authorized request.\n")
        else:
            blinded_package(load(private_path(args.plan)), load(private_path(args.local)), load(private_path(args.mistral)), args.output)
            print("Blinded package ready; private model key is outside it.")
    except CloudError as error:
        parser.exit(2, "Evaluation stopped: " + error.code + ". No automatic transport retry.\n")
    except (ValueError, OSError, KeyError, TypeError):
        parser.exit(2, "Evaluation rejected/stopped. Preserve logs; check frozen plan, new private paths, budget and configuration.\n")


if __name__ == "__main__":
    main()

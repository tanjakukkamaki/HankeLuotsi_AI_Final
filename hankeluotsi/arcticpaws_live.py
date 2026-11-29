"""Opt-in three-request ArcticPaws test, using the application's real services.

No existing database/server is touched. The task ledger is shared across output
directories. Normal imports, pytest and --diagnose never make a network call.
"""
import argparse
from dataclasses import asdict
from datetime import date
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import sqlite3

from hankeluotsi.application_mode import mistral_only_prototype
from hankeluotsi.consistency import check_concept_consistency
from hankeluotsi.draft_checks import check_draft_consistency
from hankeluotsi.draft_exporter import (
    export_approved_idea_paper_pdf, export_approved_idea_paper_word, export_approved_markdown,
)
from hankeluotsi.draft_schemas import ApplicationDraft
from hankeluotsi.draft_workflow import WorkflowService
from hankeluotsi.mistral_client import CloudConsent, CloudError, check_configuration
from hankeluotsi.mistral_planning import MODELS, SETTINGS, MistralPlanningClient
from hankeluotsi.partner_provenance import check_partner_provenance
from hankeluotsi.planning_quality import check_planning_advisories
from hankeluotsi.professional_evaluation import BudgetLedger, PRICING, RUBRIC, write_new
from hankeluotsi.repository import ProjectRepository, ProjectState
from hankeluotsi.schemas import ProjectIdea


ROOT = Path(__file__).resolve().parents[1]
PRIVATE = ROOT / ".benchmark-private"
DATA = ROOT / "tests/fixtures/arcticpaws_live_v1.json"
LEDGER = PRIVATE / "arcticpaws-authorised-budget-2026-11-16.jsonl"
DEFAULT_OUTPUT = PRIVATE / "arcticpaws-authorised-live-2026-11-16"
PRICING_CHECKED = "2026-11-16"


def _output_path(output):
    path = Path(output).resolve()
    if PRIVATE.resolve() not in path.parents or path.suffix:
        raise ValueError("Use a new directory inside .benchmark-private")
    return path


def _case():
    data = json.loads(DATA.read_text(encoding="utf-8"))
    if data["fictional_only"] is not True or data["language"] not in {"fi", "en"}:
        raise ValueError("Use the fixed fictional ArcticPaws fixture")
    return data, ProjectIdea.model_validate(data["idea"])


def diagnose():
    """Only check presence; do not expose arbitrary environment values or secrets."""
    try:
        model = check_configuration()
        if model not in MODELS:
            raise CloudError("missing_model")
        configuration = dict(ready=True, model=model)
    except CloudError as error:
        configuration = dict(ready=False, error_code=error.code)
    return dict(configuration=configuration, paid_requests=0, stages=list(SETTINGS),
        settings={stage: asdict(value) for stage, value in SETTINGS.items()},
        max_task_requests=3, max_task_eur="5", pricing_checked=PRICING_CHECKED,
        pricing=PRICING, automatic_retries=0, existing_databases_accessed=False)


def _checks(project):
    concept = [f.to_dict() for f in check_concept_consistency(project.concept)] if project.concept else []
    if not project.draft:
        return dict(concept_structure=concept)
    draft = ApplicationDraft.model_validate(project.draft)
    return dict(concept_structure=concept, draft_structure=[f.to_dict() for f in check_draft_consistency(draft)],
        planning_advisories=[f.to_dict() for f in check_planning_advisories(draft, reference_date=date.today())],
        partner_provenance=[f.to_dict() for f in check_partner_provenance(project.idea, draft)])


def run(output=DEFAULT_OUTPUT, *, execute_cloud=False, fictional_only=False, accept_costs=False):
    """Stop on first error/unknown usage; never resume or repeat a possibly paid run."""
    if not all(x is True for x in (execute_cloud, fictional_only, accept_costs)):
        raise ValueError("Explicit execution, fictional data and cost consent are required")
    configuration = diagnose()
    if not configuration["configuration"]["ready"]:
        raise CloudError(configuration["configuration"]["error_code"])
    output = _output_path(output)
    if output.exists():
        raise FileExistsError("Run already exists. Inspect it; do not repeat paid requests.")
    # Existing checked pricing is reused, not silently changed for old evaluations.
    if (PRICING["input_usd_per_million"], PRICING["output_usd_per_million"], PRICING["budget_eur_per_usd_with_margin"]) != (".7", "2.1", "2"):
        raise ValueError("Reviewed pricing changed; verify before any new live test")
    data, idea = _case()
    ledger = BudgetLedger("5", ledger_path=LEDGER, max_requests=3)
    attempts = []
    reservations = []
    request_attempts = []
    def before(record):
        ledger.reserve(record)
        reservations.append(record["stage"])
        write_new(output / (record["stage"] + "-reservation.json"),
            dict(stage=record["stage"], reservation_id=ledger.pending_id,
                ceiling_eur=str(ledger.reservation), status="reserved_before_request"))
    def after(record, reply):
        # A potentially billable request does not disappear if its settlement or
        # receipt checkpoint fails. Count it before either filesystem operation.
        if record.get("request_attempted") is True or reply is not None:
            request_attempts.append(record["stage"])
        receipt = dict(record, budget=ledger.settle(record))
        attempts.append(receipt)
        write_new(output / (record["stage"] + "-diagnostic.json"), receipt)
        if reply is not None:
            # Only credential-redacted final content, never headers/thinking traces.
            write_new(output / (record["stage"] + "-final.json"), dict(final_text=reply.text, status=record["status"]))
        print(json.dumps(dict(stage=record["stage"], status=record["status"], finish_reason=record["finish_reason"],
            usage=record.get("usage"), budget_charge_eur=receipt["budget"]["budget_charge_eur"])), flush=True)
    client = MistralPlanningClient(CloudConsent(True, True), before_request=before, after_request=after)
    output.mkdir(parents=True, exist_ok=False)
    write_new(output / "plan.json", dict(fictional_only=True, case=data, configuration=configuration,
        quality_rubric=RUBRIC, actual_billed_cost=None, owner_approval=False,
        source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (DATA, Path(__file__), ROOT/"hankeluotsi/mistral_planning.py", ROOT/"hankeluotsi/draft_workflow.py")}))
    repository = ProjectRepository(output / "arcticpaws.sqlite3")
    service = WorkflowService(repository, client_factory=lambda provider, consent: client, concept_client_factory=lambda: client)
    project = repository.create_project(idea, operation_id="arcticpaws-idea")
    summary = dict(status="incomplete", project_id=project.project_id, database="arcticpaws.sqlite3",
        language=data["language"], paid_attempts=0, actual_billed_cost=None, owner_approval=False,
        professionally_assessed=False, stage="concept")
    try:
        with mistral_only_prototype():
            for stage, method in (("concept", service.generate_saved_concept),
                    ("draft", service.generate_draft), ("review", service.review_draft)):
                summary["stage"] = stage
                _, source = repository.load_snapshot(project.project_id)
                project = method(project.project_id, language=data["language"], consent=CloudConsent(True, True),
                    operation_id="arcticpaws-" + stage, expected_source=source)
                payload = getattr(project, stage).model_dump(mode="json") if stage == "concept" else getattr(project, stage)
                write_new(output / (stage + "-validated.json"), payload)
                write_new(output / (stage + "-checks.json"), _checks(project))
                if not attempts or not attempts[-1]["budget"]["usage_known"]:
                    raise ValueError("Usage is unknown; stop before another paid request")
        _, fingerprint = repository.load_snapshot(project.project_id)
        summary.update(status="reviewed", reviewed_source=fingerprint,
            next_step="Inspect actual source, draft, findings and uncertainties before explicit QA-only approval.")
    except CloudError as error:
        summary.update(error_code=error.code, http_status=error.http_status)
    except Exception:
        # Do not log provider exceptions, input echoes, credentials or repair automatically.
        summary.update(error_code="workflow_or_checkpoint_failed")
    finally:
        current = repository.load_project(project.project_id)
        summary.update(paid_attempts=len(request_attempts), request_attempts=len(request_attempts),
            possible_request_attempts=len(reservations), reserved_attempts=len(reservations),
            recorded_response_attempts=len(attempts), last_saved_state=current.state.value,
            estimated_usd=str(sum((Decimal(a["budget"]["estimated_usd"]) for a in attempts if a["budget"]["estimated_usd"] is not None), Decimal(0)))
                if attempts and all(a["budget"]["usage_known"] for a in attempts) else None,
            conservative_budget_charge_eur=str(ledger.balance(ledger._events())))
        write_new(output / "result.json", summary)
    return summary


def finalize_test(output=DEFAULT_OUTPUT, *, confirmed=False):
    """Offline QA approval through the existing gate, confined to this test's ID/DB."""
    if confirmed is not True:
        raise ValueError("Explicit QA-only approval confirmation required")
    output = _output_path(output)
    summary = json.loads((output/"result.json").read_text(encoding="utf-8"))
    plan = json.loads((output/"plan.json").read_text(encoding="utf-8"))
    db = output / "arcticpaws.sqlite3"
    if summary["status"] != "reviewed" or plan["fictional_only"] is not True or not db.is_file():
        raise ValueError("Only the completed isolated fictional test can be approved")
    if (output/"qa-approval.json").exists():
        raise FileExistsError("QA approval already recorded; inspect existing exports")
    repository = ProjectRepository(db)
    project, source = repository.load_snapshot(summary["project_id"])
    if project.state != ProjectState.REVIEWED or source != summary["reviewed_source"] or project.idea != ProjectIdea.model_validate(plan["case"]["idea"]):
        raise ValueError("Test source changed; no approval")
    exports = output / "exports"
    exports.mkdir(exist_ok=False)
    project = WorkflowService(repository).approve(project.project_id, operation_id="explicit-qa-approval", expected_source=source)
    for language in ("fi", "en"):
        for extension, exporter in (("docx", export_approved_idea_paper_word), ("pdf", export_approved_idea_paper_pdf), ("md", export_approved_markdown)):
            data = exporter(repository, project.project_id, language=language)
            with (exports / (language + "." + extension)).open("xb") as stream:
                stream.write(data.encode("utf-8") if isinstance(data, str) else data)
    with sqlite3.connect(db.as_uri() + "?mode=ro", uri=True) as connection:
        integrity = connection.execute("PRAGMA integrity_check").fetchone()[0]
        foreign_key_errors = connection.execute("PRAGMA foreign_key_check").fetchall()
    receipt = dict(project_id=project.project_id, state=project.state.value, qa_only=True,
        owner_approval=False, professionally_assessed=False, model_requests=0,
        sqlite_integrity=integrity, foreign_key_errors=foreign_key_errors,
        exports=[p.name for p in sorted(exports.iterdir())])
    write_new(output / "qa-approval.json", receipt)
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--diagnose", action="store_true")
    modes.add_argument("--execute-cloud", action="store_true")
    modes.add_argument("--finalize-test", action="store_true")
    parser.add_argument("--fictional-only", action="store_true")
    parser.add_argument("--accept-costs", action="store_true")
    parser.add_argument("--confirm-test-approval", action="store_true")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    try:
        if args.diagnose:
            result = diagnose()
        elif args.finalize_test:
            result = finalize_test(args.output, confirmed=args.confirm_test_approval)
        else:
            result = run(args.output, execute_cloud=args.execute_cloud, fictional_only=args.fictional_only, accept_costs=args.accept_costs)
        print(json.dumps(result, ensure_ascii=True, indent=2))
        return 1 if result.get("status") == "incomplete" else 0
    except CloudError as error:
        print(json.dumps(dict(status="not_started", error_code=error.code, paid_attempts=0)))
        return 2
    except Exception:
        print(json.dumps(dict(status="stopped", error_code="preflight_or_checkpoint_failed",
            advice="Inspect preserved results/ledger. Do not repeat a possibly paid request.")))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

"""Explicit frozen-plan live subset; no live calls on import, preparation or tests."""
import argparse
from dataclasses import asdict
from datetime import date
from decimal import Decimal
import hashlib
import json
from pathlib import Path

from hankeluotsi.application_mode import mistral_only_prototype
from hankeluotsi.draft_workflow import WorkflowService
from hankeluotsi.mistral_client import CloudConsent, CloudError, check_configuration
from hankeluotsi.mistral_planning import MODELS, SETTINGS, PROMPT_VERSIONS, MistralPlanningClient
from hankeluotsi.professional_evaluation import BudgetLedger, PRICING, write_new
from hankeluotsi.repository import ProjectRepository
from hankeluotsi.schemas import ProjectIdea


ROOT=Path(__file__).resolve().parents[1]
PRIVATE=ROOT/'.benchmark-private'
LEDGER=PRIVATE/'overnight-factory-budget-2026-11-17.jsonl'
OUTPUT=PRIVATE/'overnight-factory-live-2026-11-17'
CASE_IDS=('CraftAI','RuralDigitalLeap')
VERIFIED_PRICING_DATE='2026-11-17'
FX=dict(date='2026-11-17',usd_per_eur='1.0989',source=PRICING['fx_url'])
FILES=('hankeluotsi/overnight_live.py','hankeluotsi/mistral_planning.py','hankeluotsi/mistral_client.py',
    'hankeluotsi/professional_evaluation.py','hankeluotsi/draft_workflow.py','hankeluotsi/planning_quality.py',
    'hankeluotsi/review_evidence.py','hankeluotsi/sprint_benchmark.py',
    'hankeluotsi/schemas.py','hankeluotsi/draft_schemas.py','hankeluotsi/consistency.py',
    'hankeluotsi/draft_checks.py','hankeluotsi/partner_provenance.py','hankeluotsi/application_mode.py',
    'hankeluotsi/llm_client.py','hankeluotsi/repository.py','requirements.txt',
    'tests/fixtures/prototype_sprint_benchmark_v1.json')


def private(path):
    path=Path(path).resolve()
    if PRIVATE.resolve() not in path.parents:
        raise ValueError('Use a new path inside .benchmark-private')
    return path


def manifest():
    from hankeluotsi.sprint_benchmark import scenario
    cases=[scenario(case_id) for case_id in CASE_IDS]
    for case in cases:
        ProjectIdea.model_validate(case['idea'])
        if case['language'] not in {'fi','en'}:
            raise ValueError('Invalid fictional language')
    if (PRICING['input_usd_per_million'],PRICING['output_usd_per_million'],PRICING['budget_eur_per_usd_with_margin']) != ('.7','2.1','2'):
        raise ValueError('Reverify changed pricing before live testing')
    return dict(task='overnight_factory_2026-11-17',fictional_only=True,cases=cases,requested_model='mistral-large-4',
        max_additional_eur='5',max_requests=6,automatic_retries=0,allow_repair=False,
        pricing_checked=VERIFIED_PRICING_DATE,pricing=PRICING,exchange_reference=FX,
        settings={stage:asdict(settings) for stage,settings in SETTINGS.items()},prompt_versions=PROMPT_VERSIONS,
        source_sha256={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in FILES},
        planning_reference_note='WorkflowService supplies the execution date; preparation is network-free.',human_scores=None,
        purpose='Two new fictional cases; new prompts and bounded review packet. Existing ArcticPaws requests are not repeated.')


def prepare(path):
    packet=manifest()
    write_new(private(path),packet)
    return packet


def run(plan,output=OUTPUT,*,execute_cloud=False,fictional_only=False,accept_costs=False):
    if not all(value is True for value in (execute_cloud,fictional_only,accept_costs)):
        raise ValueError('Explicit live execution, fictional-source and cost consent required')
    plan=private(plan)
    packet=json.loads(plan.read_text(encoding='utf-8'))
    if packet!=manifest():
        raise ValueError('Frozen plan or sources changed. Preserve it and review a new plan before any live request')
    if check_configuration() != packet['requested_model'] or packet['requested_model'] not in MODELS:
        raise CloudError('missing_model')
    output=private(output)
    if output.exists():
        raise FileExistsError('Existing run cannot be repeated or resumed automatically')
    ledger=BudgetLedger('5',ledger_path=LEDGER,max_requests=6,usd_per_eur_reference=FX['usd_per_eur'])
    output.mkdir(parents=True,exist_ok=False)
    write_new(output/'frozen-plan.json',packet)
    repository=ProjectRepository(output/'fictional-benchmark.sqlite3')
    attempted=[];reserved=[];receipts=[];case_results=[];current={'case_id':None}

    def before(record):
        # Recheck code/data immediately before spending; no dynamic source swaps.
        if packet!=manifest():
            raise ValueError('Frozen sources changed; no API request sent')
        ledger.reserve(record)
        reserved.append((current['case_id'],record['stage']))
        write_new(output/(current['case_id']+'-'+record['stage']+'-reservation.json'),
            dict(reservation_id=ledger.pending_id,ceiling_eur=str(ledger.reservation)))

    def after(record,reply):
        if record.get('request_attempted') is True or reply is not None:
            attempted.append((current['case_id'],record['stage']))
        # Count initiated requests even if settlement or the next file write fails.
        receipt=dict(record,case_id=current['case_id'],budget=ledger.settle(record))
        receipts.append(receipt)
        stem=current['case_id']+'-'+record['stage']
        write_new(output/(stem+'-diagnostic.json'),receipt)
        if reply is not None:
            write_new(output/(stem+'-final.json'),dict(status=record['status'],final_text=reply.text))
        print(json.dumps(dict(case_id=current['case_id'],stage=record['stage'],status=record['status'],
            finish_reason=record['finish_reason'],usage=record.get('usage'),latency_seconds=record.get('latency_seconds'),
            conservative_budget_eur=receipt['budget']['cumulative_budget_eur'])),flush=True)

    client=MistralPlanningClient(CloudConsent(True,True),before_request=before,after_request=after)
    service=WorkflowService(repository,client_factory=lambda provider,consent:client,concept_client_factory=lambda:client)
    result=dict(status='incomplete',execution_reference_date=date.today().isoformat(),
        human_scores=None,owner_approval=False,actual_billed_cost=None,cases=case_results)
    try:
        with mistral_only_prototype():
            for case in packet['cases']:
                current['case_id']=case['case_id']
                project=repository.create_project(ProjectIdea.model_validate(case['idea']),operation_id=case['case_id']+'-idea')
                item=dict(case_id=case['case_id'],project_id=project.project_id,last_saved_state='created')
                case_results.append(item)
                for stage,method in (('concept',service.generate_saved_concept),('draft',service.generate_draft),('review',service.review_draft)):
                    result['last_stage']=stage
                    _,source=repository.load_snapshot(project.project_id)
                    project=method(project.project_id,language=case['language'],consent=CloudConsent(True,True),
                        operation_id=case['case_id']+'-'+stage,expected_source=source)
                    item['last_saved_state']=project.state.value
                    value=getattr(project,stage)
                    write_new(output/(case['case_id']+'-'+stage+'-validated.json'),value.model_dump(mode='json') if stage=='concept' else value)
                    if not receipts or not receipts[-1]['budget']['usage_known']:
                        raise ValueError('Unknown usage: stop before any further request')
        result['status']='reviewed'
    except CloudError as error:
        result.update(error_code=error.code,http_status=error.http_status)
    except Exception:
        result.update(error_code='workflow_or_checkpoint_failed')
    finally:
        # Reload durable states; preserve possibly charged, unsettled reservations.
        for item in case_results:
            item['last_saved_state']=repository.load_project(item['project_id']).state.value
        known=bool(receipts) and len(receipts)==len(attempted) and all(r['budget']['usage_known'] for r in receipts)
        result.update(request_attempts=len(attempted),possible_request_attempts=len(reserved),completed_receipts=len(receipts),
            conservative_budget_charge_eur=str(ledger.balance(ledger._events())),
            estimated_usd=str(sum((Decimal(r['budget']['estimated_usd']) for r in receipts),Decimal(0))) if known else None,
            estimated_eur_before_tax=str(sum((Decimal(r['budget']['estimated_eur_before_tax']) for r in receipts),Decimal(0))) if known else None)
        write_new(output/'result.json',result)
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    modes=parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--prepare',type=Path)
    modes.add_argument('--execute-cloud',action='store_true')
    parser.add_argument('--plan',type=Path)
    parser.add_argument('--output',type=Path,default=OUTPUT)
    parser.add_argument('--fictional-only',action='store_true')
    parser.add_argument('--accept-costs',action='store_true')
    args=parser.parse_args(argv)
    try:
        if args.prepare:
            packet=prepare(args.prepare)
            print(json.dumps(dict(status='prepared',model_requests=0,cases=[c['case_id'] for c in packet['cases']],max_eur='5',max_requests=6)))
            return 0
        if args.plan is None:
            raise ValueError('Choose the prepared plan')
        result=run(args.plan,args.output,execute_cloud=True,fictional_only=args.fictional_only,accept_costs=args.accept_costs)
        print(json.dumps(result,indent=2))
        return 0 if result['status']=='reviewed' else 1
    except CloudError as error:
        print(json.dumps(dict(status='not_started',error_code=error.code,request_attempts=0)))
    except Exception:
        print(json.dumps(dict(status='stopped',error_code='preflight_or_checkpoint_failed',
            advice='Preserve results and ledger. Do not repeat a possibly paid request.')))
    return 2


if __name__=='__main__':
    raise SystemExit(main())

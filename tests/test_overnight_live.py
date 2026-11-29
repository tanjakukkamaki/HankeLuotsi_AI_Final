"""Offline contracts for the one authorised overnight subset and shared budget."""
from decimal import Decimal
import json
from pathlib import Path

import httpx2
import pytest

from hankeluotsi import overnight_live as live
from hankeluotsi.mistral_client import CloudError
from hankeluotsi.professional_evaluation import BudgetLedger
from review_selection_fixture import selected_review_fixture


CASE=json.loads((Path(__file__).parent/'fixtures/arcticpaws_mistral_only_v1.json').read_text(encoding='utf-8'))


@pytest.fixture
def isolated(tmp_path,monkeypatch):
    private=tmp_path/'private';private.mkdir()
    monkeypatch.setattr(live,'PRIVATE',private)
    monkeypatch.setattr(live,'LEDGER',private/'task.jsonl')
    monkeypatch.setenv('MISTRAL_API_KEY','fictional-overnight-test-key')
    monkeypatch.setenv('MISTRAL_MODEL','mistral-large-4')
    # The mocked plan isolates orchestration from semantic model-quality claims.
    packet=dict(fictional_only=True,requested_model='mistral-large-4',cases=[dict(case_id=name,language=language,idea=CASE['idea'])
        for name,language in [('CraftAI','fi'),('RuralDigitalLeap','en')]])
    monkeypatch.setattr(live,'manifest',lambda:packet)
    plan=private/'plan.json';plan.write_text(json.dumps(packet),encoding='utf-8')
    return plan,private/'output'


def http(monkeypatch,outcome=None):
    requests=[];original=httpx2.Client
    def handle(request):
        body=json.loads(request.content);requests.append(body)
        if outcome=='401':
            return httpx2.Response(401,json={'error':{'message':'Fictional authentication failure'}})
        if outcome=='timeout':
            raise httpx2.ReadTimeout('Fictional timeout',request=request)
        name=body['response_format']['json_schema']['name']
        payload=(CASE['concept'] if name=='conceptpaper' else CASE['draft'] if name=='applicationdraft'
            else selected_review_fixture(CASE['review'],body['messages'][1]['content']))
        response=dict(model='mistral-large-4',choices=[dict(finish_reason='length' if outcome=='length' else 'stop',
            message=dict(content=json.dumps(payload)))])
        if outcome!='unknown_usage':
            response['usage']=dict(prompt_tokens=2000,completion_tokens=4000,total_tokens=6000)
        return httpx2.Response(200,json=response)
    def factory(**kwargs):
        transport=kwargs.pop('transport',None)
        if transport:transport.close()
        return original(transport=httpx2.MockTransport(handle),**kwargs)
    monkeypatch.setattr(httpx2,'Client',factory)
    return requests


def execute(paths):
    return live.run(*paths,execute_cloud=True,fictional_only=True,accept_costs=True)


def test_two_cases_six_requests_one_shared_ceiling_no_approval(isolated,monkeypatch):
    requests=http(monkeypatch)
    result=execute(isolated)
    assert result['status']=='reviewed' and len(result['cases'])==2 and len(requests)==6
    assert all(c['last_saved_state']=='reviewed' for c in result['cases'])
    assert result['request_attempts']==result['possible_request_attempts']==result['completed_receipts']==6
    assert result['human_scores'] is None and not result['owner_approval']
    assert Decimal(result['conservative_budget_charge_eur'])<5
    receipts=[json.loads(p.read_text(encoding='utf-8')) for p in isolated[1].glob('*-diagnostic.json')]
    assert Decimal(result['estimated_eur_before_tax'])==sum((Decimal(r['budget']['estimated_eur_before_tax']) for r in receipts),Decimal(0))
    # Per-request decimal division can differ from aggregate division below the
    # decimal context's precision; verify the FX agreement to ten decimal places.
    unit=Decimal('0.0000000001')
    assert Decimal(result['estimated_eur_before_tax']).quantize(unit)==(Decimal(result['estimated_usd'])/Decimal('1.0989')).quantize(unit)
    assert [r['max_tokens'] for r in requests]==[16384,32768,24576]*2
    assert json.loads(requests[0]['messages'][1]['content'])['output_language']=='fi'
    assert json.loads(requests[3]['messages'][1]['content'])['output_language']=='en'
    with pytest.raises(FileExistsError):execute(isolated)
    other=live.run(isolated[0],isolated[1].parent/'other',execute_cloud=True,fictional_only=True,accept_costs=True)
    assert other['status']=='incomplete' and other['request_attempts']==0 and len(requests)==6


@pytest.mark.parametrize('outcome,code,state',[('401','authentication','created'),('timeout','timeout','created'),
    ('length','incomplete','created'),('unknown_usage','workflow_or_checkpoint_failed','concept_ready')])
def test_any_failure_or_unknown_usage_stops_later_stages_and_cases(isolated,monkeypatch,outcome,code,state):
    requests=http(monkeypatch,outcome)
    result=execute(isolated)
    assert result['status']=='incomplete' and result['error_code']==code
    assert result['request_attempts']==1 and len(requests)==1 and len(result['cases'])==1
    assert result['cases'][0]['last_saved_state']==state
    assert Decimal(result['conservative_budget_charge_eur'])<=5


def test_ledger_settlement_failure_counts_initiated_attempt_and_retains_reservation(isolated,monkeypatch):
    requests=http(monkeypatch)
    def failed(*args,**kwargs):raise OSError('fictional-untrusted-credential-like-error-not-to-echo')
    monkeypatch.setattr(BudgetLedger,'settle',failed)
    result=execute(isolated)
    assert result['status']=='incomplete' and len(requests)==1
    assert result['request_attempts']==1 and result['completed_receipts']==0
    assert Decimal(result['conservative_budget_charge_eur'])==Decimal('1.5368192')
    assert 'credential-like' not in json.dumps(result)


def test_reservation_checkpoint_failure_is_possible_not_confirmed_http(isolated,monkeypatch):
    requests=http(monkeypatch);original=live.write_new
    def failed(path,value):
        if path.name.endswith('-reservation.json'):raise OSError('Fictional disk error')
        return original(path,value)
    monkeypatch.setattr(live,'write_new',failed)
    result=execute(isolated)
    assert not requests and result['request_attempts']==0 and result['possible_request_attempts']==1
    assert Decimal(result['conservative_budget_charge_eur'])==Decimal('1.5368192')


def test_missing_key_and_changed_plan_never_create_run_or_call(isolated,monkeypatch):
    requests=http(monkeypatch);monkeypatch.delenv('MISTRAL_API_KEY')
    with pytest.raises(CloudError):execute(isolated)
    assert not isolated[1].exists() and not live.LEDGER.exists() and not requests
    isolated[0].write_text('{}')
    with pytest.raises(ValueError,match='Frozen'):execute(isolated)
    assert not requests


@pytest.mark.parametrize('value',['0','-1','NaN','Infinity',True,'not-a-rate'])
def test_invalid_exchange_reference_is_rejected_before_files(tmp_path,value):
    with pytest.raises(ValueError,match='Exchange-rate'):
        BudgetLedger('5',ledger_path=tmp_path/'never-created.jsonl',usd_per_eur_reference=value)
    assert not (tmp_path/'never-created.jsonl').exists()


def test_new_exchange_reference_does_not_rewrite_legacy_default(tmp_path):
    from hankeluotsi.professional_evaluation import PRICING
    old=BudgetLedger('5',ledger_path=tmp_path/'old.jsonl')
    new=BudgetLedger('5',ledger_path=tmp_path/'new.jsonl',usd_per_eur_reference='1.0989')
    assert old.usd_per_eur_reference==Decimal(PRICING['usd_per_eur_reference'])==Decimal('1.1052')
    assert new.usd_per_eur_reference==Decimal('1.0989')


def test_actual_frozen_plan_covers_fixed_fictional_subset_and_schema_changes(tmp_path,monkeypatch):
    import shutil
    original_root=live.ROOT
    copied_root=tmp_path/'copied-sources'
    for name in live.FILES:
        target=copied_root/name;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(original_root/name,target)
    monkeypatch.setattr(live,'ROOT',copied_root)
    private=tmp_path/'private';private.mkdir()
    monkeypatch.setattr(live,'PRIVATE',private)
    packet=live.prepare(private/'plan.json')
    assert [(c['case_id'],c['language'],c['fictional_only']) for c in packet['cases']]==[
        ('CraftAI','fi',True),('RuralDigitalLeap','en',True)]
    assert packet['max_requests']==6 and packet['max_additional_eur']=='5'
    assert {'hankeluotsi/schemas.py','hankeluotsi/draft_checks.py','hankeluotsi/repository.py'} <= packet['source_sha256'].keys()
    contract=copied_root/'hankeluotsi/schemas.py'
    contract.write_bytes(contract.read_bytes()+b'\n# fictional isolated contract change\n')
    assert live.manifest()!=packet


def test_received_reply_is_counted_even_if_adapter_omits_attempt_flag(isolated,monkeypatch):
    from hankeluotsi.mistral_client import MistralTransport
    from hankeluotsi.model_quality import Reply,Usage
    calls=[]
    def fake_complete(self,messages,response_format,**kwargs):
        name=response_format['json_schema']['name'];calls.append(name)
        value=(CASE['concept'] if name=='conceptpaper' else CASE['draft'] if name=='applicationdraft'
            else selected_review_fixture(CASE['review'],messages[1]['content']))
        self.last_diagnostic={}
        return Reply(text=json.dumps(value),reported_model='mistral-large-4',finish_reason='stop',
            usage=Usage(prompt_tokens=20,completion_tokens=40,total_tokens=60))
    monkeypatch.setattr(MistralTransport,'complete',fake_complete)
    result=execute(isolated)
    assert result['status']=='reviewed' and len(calls)==result['request_attempts']==6
    assert result['estimated_usd'] is not None

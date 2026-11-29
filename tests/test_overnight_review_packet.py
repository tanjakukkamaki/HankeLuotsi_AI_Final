"""Full source stays complete while duplicate projections stay out of cloud input."""
from datetime import date
import json
from pathlib import Path

from hankeluotsi.draft_schemas import ApplicationDraft
from hankeluotsi.draft_workflow import review_input
from hankeluotsi.review_evidence import build_evidence_catalog
from hankeluotsi.schemas import ProjectIdea


CASE = json.loads((Path(__file__).parent/'fixtures/arcticpaws_mistral_only_v1.json').read_text(encoding='utf-8'))


def test_professional_packet_retains_exact_full_source_checks_and_citation_ids():
    idea=ProjectIdea.model_validate(CASE['idea'])
    draft=ApplicationDraft.model_validate(CASE['draft'])
    text,catalogue=review_input(idea,draft,'fi',reference_date=date(2026,11,17),full_source=True)
    packet=json.loads(text.split('\nSOURCE_PACKET:\n',1)[1])
    assert packet['original_idea']==idea.model_dump(mode='json')
    assert packet['full_draft']==draft.model_dump(mode='json',exclude={'generation_metadata'})
    assert packet['evidence_catalogue']==catalogue and catalogue['full_source_supplied']
    expected=build_evidence_catalog(draft)
    assert catalogue['entries']==expected['entries'] and catalogue['draft_sha256']==expected['draft_sha256']
    assert packet['scope_comparison_evidence']['measurement']
    assert 'planning_observations' in packet and 'deterministic_findings' in packet
    assert packet['source_packet_version']=='professional_review_packet_v3'
    assert packet['output_language']=='fi'
    assert not {'relationships','partner_statuses','timeline_links'} & packet.keys()
    assert len(json.dumps(packet,ensure_ascii=False).encode()) < len(json.dumps(dict(packet,
        relationships={'activities':[a.model_dump() for a in draft.activities]},
        partner_statuses=[p.model_dump() for p in draft.partner_roles],
        timeline_links=[t.model_dump() for t in draft.timeline]),ensure_ascii=False).encode())


def test_legacy_review_packet_keeps_bounded_source_and_existing_relationships():
    text,catalogue=review_input(ProjectIdea.model_validate(CASE['idea']),ApplicationDraft.model_validate(CASE['draft']),
        'en',reference_date=date(2026,11,17))
    packet=json.loads(text.split('\nSOURCE_PACKET:\n',1)[1])
    assert {'relationships','partner_statuses','timeline_links'} <= packet.keys()
    assert 'full_draft' not in packet and 'source_packet_version' not in packet
    assert not catalogue.get('full_source_supplied',False)

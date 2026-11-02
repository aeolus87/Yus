from copy import deepcopy
import pytest
from yus.compact_contract import normalize_contract, validate_manifest, render


def fixture():
    packet=[{'id':'c1','fingerprint':'abc','contract':{'fields':[{'field_id':'parameter:n'}]},'evidence':{'operation':'Sum integers','parameter:n':'integer input from 1 to 10','scope':'object schema'}}]
    row={'id':'c1','source_fingerprint':'abc','scope_status':'clear','scope_reason':'Known contract',
         'operation':{'text':'Sum integers','evidence_refs':['operation'],'quotes':['Sum integers']},
         'routing_atoms':[{'atom_id':'r1','text':'integer input 1 to 10','evidence_refs':['parameter:n'],'quotes':['integer input from 1 to 10']}],
         'field_dispositions':[{'field_id':'parameter:n','treatment':'routing','routing_atom_ids':['r1'],'reason':'Restrictive numeric domain'}]}
    return packet,{'packet_sha256':'sealed','contracts':[row]}


def test_overflow_is_explicit_and_never_truncates_or_qualifies():
    p,m=fixture();r=validate_manifest(m,p,'sealed',lambda _:49)[0]
    assert r['status']=='overflow' and r['text']=='Sum integers; integer input 1 to 10.'
    assert r['truncation'] is False
    assert validate_manifest(m,p,'sealed',lambda _:48)[0]['status']=='review_pending'


def test_every_native_field_requires_accounting_and_anchored_routing_evidence():
    p,m=fixture();m['contracts'][0]['field_dispositions']=[]
    with pytest.raises(ValueError,match='Every'):validate_manifest(m,p,'sealed',lambda _:10)
    p,m=fixture();m['contracts'][0]['routing_atoms'][0]['quotes']=['unbounded real numbers']
    with pytest.raises(ValueError,match='absent'):validate_manifest(m,p,'sealed',lambda _:10)


def test_unresolved_field_is_not_silently_ready():
    p,m=fixture();m['contracts'][0]['field_dispositions'][0].update(treatment='unresolved',routing_atom_ids=[])
    assert validate_manifest(m,p,'sealed',lambda _:10)[0]['status']=='unresolved'


def test_renderer_order_is_fixed_and_has_no_query_argument():
    _,m=fixture();r=m['contracts'][0];a=deepcopy(r['routing_atoms'][0]);a['atom_id']='r0';a['text']='first fact';r['routing_atoms'].append(a)
    assert render(r)=='Sum integers; first fact; integer input 1 to 10.'


def test_sgd_scope_excludes_sibling_slots_and_keeps_declared_roles():
    n={'tool_name':'Balance','description':'Check balance','service':'Bank','intent_schema':{'name':'Balance','is_transactional':False,'required_slots':['account'],'optional_slots':{},'result_slots':['balance']},'service_slots':[{'name':'account','description':'Account','possible_values':['checking','savings']},{'name':'balance','description':'Balance'},{'name':'recipient','description':'Recipient for a different intent'}]}
    out=normalize_contract(n)
    assert [f['name'] for f in out['fields']]==['account','balance']
    assert out['fields'][0]['roles']==['required_input'] and out['fields'][1]['roles']==['result']


def test_exact_source_contract_binding_and_complete_coverage_required():
    p,m=fixture();m['contracts'][0]['source_fingerprint']='other'
    with pytest.raises(ValueError,match='fingerprint'):validate_manifest(m,p,'sealed',lambda _:10)

def test_repeated_identical_native_contracts_are_content_equal_not_ambiguous():
    n={'tool_name':'sum','description':'Sum integers','parameters':{'type':'dict','properties':{'a':{'type':'int','description':'First integer'}}}}
    copy=deepcopy(n);copy['source_record']='different repeated provenance'
    from yus.compact_contract import canonical
    variants={canonical(normalize_contract(v)) for v in [n,copy]}
    assert len(variants)==1
    copy['parameters']['properties']['a']['type']='float'
    assert len({canonical(normalize_contract(v)) for v in [n,copy]})==2

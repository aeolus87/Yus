"""Independently recompute every development-only choice before calibration."""
import hashlib
import json
import math
from pathlib import Path

from .adequacy import PROTOCOL,implementation_digest
from .adequacy_data import partition
from .benchmark import digest,write_new


def checkpoint(root,task,kind,seed,rate,step,trajectory,selection,classes):
    path=root/f'step-{step}'
    r=json.loads((path/'selection.json').read_text());probe=json.loads((path/'probe.json').read_text())
    native=json.loads((path/'native.json').read_text())
    if r!=next(c for c in trajectory['checkpoints'] if c['step']==step):raise ValueError('Trajectory checkpoint differs')
    if digest(probe)!=r['probe_sha256'] or digest(native)!=r['native_sha256']:raise ValueError('Head changed')
    if hashlib.sha256((path/'encoder.safetensors').read_bytes()).hexdigest()!=r['encoder_sha256']:raise ValueError('Weights changed')
    if probe['encoder_sha256']!=r['encoder_sha256'] or native['encoder_sha256']!=r['encoder_sha256']:raise ValueError('Head encoder differs')
    if probe['classes']!=classes or native['classes']!=classes:raise ValueError('Class mapping differs')
    if (probe['step'],probe['task'],probe['objective'],probe['seed'],probe['rate'])!=(step,task,kind,seed,rate):raise ValueError('Checkpoint identity differs')
    p=r['selection_predictions']
    if len(p)!=len(selection) or len({v['id'] for v in p})!=len(p):raise ValueError('Selection coverage differs')
    for row,v in zip(selection,p):
        if (v['id'],v['text_sha256'],v['gold'])!=(row['id'],digest(row['text']),row['category']) or v['choice'] not in classes:
            raise ValueError('Selection source binding differs')
    accuracy=sum(v['choice']==v['gold'] for v in p)/len(p)
    trials=r['trials']
    if [v['C'] for v in trials]!=PROTOCOL['head_C_grid']:raise ValueError('Probe search changed')
    eligible=[v for v in trials if v['converged']]
    if not eligible:raise ValueError('No converged probe')
    chosen=max(eligible,key=lambda v:(v['selection_accuracy'],-v['C']))
    if probe['selected_C']!=chosen['C'] or accuracy!=r['selection_accuracy'] or accuracy!=chosen['selection_accuracy']:
        raise ValueError('Probe selection rule differs')
    return accuracy


def trajectory(root,task,kind,seed,rate,steps,fit,selection,classes):
    t=json.loads((root/'trajectory.json').read_text())
    if (t['task'],t['objective'],t['seed'],t['rate'])!=(task,kind,seed,rate):raise ValueError('Trajectory identity differs')
    if t['fit_rows_sha256']!=digest(fit) or t['selection_rows_sha256']!=digest(selection):raise ValueError('Trajectory source changed')
    if t['implementation_sha256']!=implementation_digest() or t['protocol_sha256']!=digest(PROTOCOL):raise ValueError('Trajectory implementation changed')
    if t['updates']!=max(steps) or t['message_slots']!=max(steps)*32 or [h['step'] for h in t['history']]!=list(range(1,max(steps)+1)):
        raise ValueError('Update exposure differs')
    if any(not math.isfinite(h[k]) for h in t['history'] for k in ['loss','ce','supcon','gradient_norm']):raise ValueError('Nonfinite history')
    if {c['step'] for c in t['checkpoints']}!=set(steps):raise ValueError('Checkpoint budget differs')
    return {step:checkpoint(root,task,kind,seed,rate,step,t,selection,classes) for step in steps}


def audit(root):
    root=Path(root);sealed=json.loads((root/'choices-sealed.json').read_text());verified={}
    for task in PROTOCOL['tasks']:
        p=root/task;fit=partition(PROTOCOL['data_root'],task,'fit');selection=partition(PROTOCOL['data_root'],task,'selection')
        classes=sorted({r['category'] for r in fit});computed={}
        screen_choices=json.loads((p/'screen-choices.json').read_text());final_choices=json.loads((p/'final-choices.json').read_text())
        for kind in PROTOCOL['objectives']:
            scores=[]
            for rate in PROTOCOL['screen_rates']:
                values=trajectory(p/f'screen-{kind}-{rate}',task,kind,7,rate,[400],fit,selection,classes)
                scores.append({'rate':rate,'selection_accuracy':values[400]})
            rate=max(scores,key=lambda v:(v['selection_accuracy'],-v['rate']))['rate']
            if screen_choices[kind]!={'rate':rate,'screen':scores}:raise ValueError('Screen LR choice differs')
            curves=[];runs={}
            for seed in PROTOCOL['seeds']:
                runs[seed]=trajectory(p/f'{kind}-{seed}',task,kind,seed,rate,PROTOCOL['checkpoints'],fit,selection,classes)
            for step in PROTOCOL['checkpoints']:
                curves.append({'step':step,'mean_selection_accuracy':sum(runs[s][step] for s in PROTOCOL['seeds'])/3})
            selected=max(curves,key=lambda v:(v['mean_selection_accuracy'],-v['step']))
            computed[kind]={'rate':rate,'screen':scores,'selected_step':selected['step'],
                'mean_selection_accuracy':selected['mean_selection_accuracy'],'curve':curves}
        if final_choices!=computed or sealed['tasks'][task]!=computed:raise ValueError('Common-step selection differs')
        verified[task]=computed
    challenger=max(['ce','hybrid'],key=lambda k:(verified['banking77'][k]['mean_selection_accuracy'],k=='ce'))
    if sealed['challenger']!=challenger:raise ValueError('Challenger selection differs')
    result={'verified_choices':verified,'challenger':challenger,'choices_sha256':digest(sealed),
        'scope':'Development-only source-bound selection audit; no calibration or final rows opened.'}
    path=root/'selection-audit.json'
    if path.exists():
        if json.loads(path.read_text())!=result:raise ValueError('Existing selection audit differs')
    else:write_new(path,result)
    return result

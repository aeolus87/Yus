"""One pinned task-trained NLI candidate. Experimental routing, no actions."""
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
from threading import RLock

from .runtime import Decision, normalize_options, decide_from_scores, _text
from .runtime import MAX_REQUEST_TOKENS, MAX_OPTION_TOKENS

MODEL='MoritzLaurer/xtremedistil-l6-h256-zeroshot-v1.1-all-33'
REVISION='c07f66d9cbf781191bee66edfe8ad7856f045781'
TEMPLATE='The user is requesting this action: {option text}.'
SCORE='entailment_logit_0_minus_not_entailment_logit_1'
PREPROCESSING='raw-premise-fixed-action-hypothesis-v1'
SNAPSHOT=Path.home()/'.cache/huggingface/hub/models--MoritzLaurer--xtremedistil-l6-h256-zeroshot-v1.1-all-33/snapshots'/REVISION


def hypothesis(text):
    return TEMPLATE.replace('{option text}',text)


@dataclass(frozen=True)
class NLIProfile:
    threshold: float
    scope: str
    model: str=MODEL
    revision: str=REVISION
    template: str=TEMPLATE
    score: str=SCORE
    preprocessing: str=PREPROCESSING
    schema_version: int=1

    def __post_init__(self):
        if (not isinstance(self.threshold,(int,float)) or isinstance(self.threshold,bool) or not math.isfinite(self.threshold)
            or not isinstance(self.scope,str) or not self.scope.strip()
            or (self.model,self.revision,self.template,self.score,self.preprocessing,self.schema_version)!=(MODEL,REVISION,TEMPLATE,SCORE,PREPROCESSING,1)):
            raise ValueError('Invalid or incompatible pinned NLI profile')

    @classmethod
    def load(cls,path):
        d=json.loads(Path(path).read_text())
        return cls(**{k:d[k] for k in ['threshold','scope','model','revision','template','score','preprocessing','schema_version']})


@dataclass(frozen=True)
class NLIDecision(Decision):
    native_logits: dict[str,list[float]]=field(default_factory=dict)


class _Entailment:
    def __init__(self,device,local_files_only):
        from transformers import AutoTokenizer,AutoModelForSequenceClassification
        self.tokenizer=AutoTokenizer.from_pretrained(MODEL,revision=REVISION,local_files_only=local_files_only,trust_remote_code=False)
        self.model=AutoModelForSequenceClassification.from_pretrained(MODEL,revision=REVISION,local_files_only=local_files_only,
                      trust_remote_code=False,attn_implementation='eager').float().to(device).eval()
        c=self.model.config
        if (c.num_hidden_layers,c.hidden_size,c.num_labels,c.max_position_embeddings)!=(6,256,2,512):
            raise ValueError('Pinned NLI architecture differs')
        if {int(k):v for k,v in c.id2label.items()}!={0:'entailment',1:'not_entailment'}:
            raise ValueError('NLI label mapping differs')
        if sum(p.numel() for p in self.model.parameters())!=12_750_594:raise ValueError('NLI parameter count differs')

    def validate_tokens(self,text,limit):
        n=len(self.tokenizer(text,add_special_tokens=True,truncation=False)['input_ids'])
        if n>limit:raise ValueError(f'Input has {n} tokens; limit {limit}; truncation disabled')

    def logits(self,request,hypotheses):
        import torch
        lengths=[len(ids) for ids in self.tokenizer([request]*len(hypotheses),hypotheses,truncation=False)['input_ids']]
        if max(lengths)>self.model.config.max_position_embeddings:raise ValueError('Full NLI pair exceeds model capacity; no truncation')
        tokens=self.tokenizer([request]*len(hypotheses),hypotheses,padding=True,truncation=False,return_tensors='pt')
        with torch.inference_mode():
            return self.model(**{k:v.to(self.model.device) for k,v in tokens.items()}).logits.detach().cpu().tolist()

    def sync(self):
        import torch
        device=str(self.model.device)
        if device.startswith('mps'):torch.mps.synchronize()
        elif device.startswith('cuda'):torch.cuda.synchronize()

    def describe(self):
        return {'model':MODEL,'revision':REVISION,'device':str(self.model.device),'dtype':'float32',
                'parameters':sum(p.numel() for p in self.model.parameters()),
                'parameter_bytes':sum(p.numel()*p.element_size() for p in self.model.parameters()),
                'all_request_option_pairs_scored_per_call':True,
                'pair_batching':'All offered 2–8 request/hypothesis pairs in one batch',
                'cached_option_embeddings':False,'template':TEMPLATE,'score':SCORE,'max_pair_tokens':512}


class NLIRouter:
    """Same decision interface; every call contextualizes all supplied pairs.

    prepare() caches only fixed hypothesis STRINGS, never contextual embeddings
    or query-conditioned scores. Scores are uncalibrated support proxies.
    """
    def __init__(self,profile:NLIProfile,*,device='cpu',local_files_only=False,max_cached_options=256,_backend=None):
        if not isinstance(profile,NLIProfile):raise ValueError('NLIProfile required')
        if not isinstance(max_cached_options,int) or isinstance(max_cached_options,bool) or max_cached_options<8:raise ValueError('Cache capacity must be at least8')
        self.profile=profile;self._backend=_backend or _Entailment(device,local_files_only)
        self._cache=OrderedDict();self._capacity=max_cached_options;self._lock=RLock()

    @classmethod
    def from_profile(cls,path,**kwargs):
        return cls(NLIProfile.load(path),**kwargs)

    def _prepare(self,options):
        for o in options:
            self._backend.validate_tokens(o.text,MAX_OPTION_TOKENS)
            key=(MODEL,REVISION,TEMPLATE,PREPROCESSING,o.text)
            self._cache[key]=hypothesis(o.text);self._cache.move_to_end(key)
            if len(self._cache)>self._capacity:self._cache.popitem(last=False)
        return [self._cache[(MODEL,REVISION,TEMPLATE,PREPROCESSING,o.text)] for o in options]

    def prepare(self,options):
        with self._lock:self._prepare(normalize_options(options))

    def decide(self,request,options):
        _text(request,'Request');opts=normalize_options(options)
        with self._lock:
            self._backend.validate_tokens(request,MAX_REQUEST_TOKENS)
            hs=self._prepare(opts);raw=self._backend.logits(request,hs)
            if len(raw)!=len(opts) or any(len(row)!=2 or not all(math.isfinite(float(v)) for v in row) for row in raw):
                raise ValueError('Invalid native NLI logits')
            scores=[float(row[0])-float(row[1]) for row in raw]
            decision=decide_from_scores(opts,scores,self.profile)
            d=decision.to_dict();d['score_status']='Uncalibrated entailment-minus-not-entailment logits; not probabilities or guaranteed action coverage'
            return NLIDecision(**d,native_logits={o.id:list(map(float,row)) for o,row in zip(opts,raw,strict=True)})

    def clear_cache(self):
        with self._lock:self._cache.clear()

    def sync(self):self._backend.sync()

    def describe(self):
        return {**self._backend.describe(),'profile':asdict(self.profile),'cached_hypothesis_strings':len(self._cache),
                'cache_capacity':self._capacity,'scope_note':'Experimental directional NLI proxy; no actions execute'}

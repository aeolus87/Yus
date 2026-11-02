import sys
from types import SimpleNamespace
import numpy as np
from yus.trained_pair_pilot import TrainedScorer


def test_trained_adapter_loads_only_selected_encoder_and_preserves_raw_text(monkeypatch):
    seen=[];loads=[]
    class Model:
        max_seq_length=256
        tokenizer=staticmethod(lambda value,**kw:{'input_ids':[1,2,3]})
        def float(self):return self
        def eval(self):return self
        def parameters(self):return [SimpleNamespace(numel=lambda:22713216,element_size=lambda:4)]
        def encode(self,values,**kw):
            seen.extend(values);v=np.zeros((len(values),384));v[:,0]=1;return v
    def load(path,**kw):loads.append((path,kw));return Model()
    monkeypatch.setitem(sys.modules,'sentence_transformers',SimpleNamespace(SentenceTransformer=load))
    monkeypatch.setitem(sys.modules,'torch',SimpleNamespace(mps=SimpleNamespace(synchronize=lambda:None)))
    s=TrainedScorer({'model_path':'benchmarks/runs/contrastive-v1b/encoder','protocol_sha256':'a'*64})
    options=[{'id':'a','text':'Return a value'},{'id':'b','text':'Return a position'}]
    s.score('Find the position',options);s.score('Find the position',options)
    assert len(loads)==1 and loads[0][0].endswith('contrastive-v1b/encoder')
    assert seen==['Return a value','Return a position','Find the position','Find the position']
    assert s.describe()['fixed_banking_head'] is False and s.router.capacity==8

"""Check the one-positive DCL/NCE gradient identity, not model quality."""
import json
from pathlib import Path
import torch


def main():
    torch.manual_seed(20261105)
    x=(torch.randn(16,12,dtype=torch.float64).repeat_interleave(2,0)+.05*torch.randn(32,12,dtype=torch.float64)).requires_grad_()
    z=torch.nn.functional.normalize(x,dim=1);s=z@z.T/.1
    neg=~torch.eye(32,dtype=torch.bool);neg[torch.arange(32),torch.arange(32)^1]=False
    positive=s[torch.arange(32),torch.arange(32)^1]
    dcl=-positive+torch.logsumexp(s.masked_fill(~neg,-torch.inf),dim=1)
    nce=-positive+torch.logsumexp(s.masked_fill(torch.eye(32,dtype=torch.bool),-torch.inf),dim=1)
    q=torch.sigmoid(dcl)
    loss_error=(nce-torch.nn.functional.softplus(dcl)).abs().max().item()
    def grad(y):return torch.autograd.grad(y,x,retain_graph=True)[0]
    a=(grad(nce[0])-q[0].detach()*grad(dcl[0])).abs().max().item()
    b=(grad((nce/q.detach()).mean())-grad(dcl.mean())).abs().max().item()
    r={'status':'Algebra/gradient check only, not a trained Yus improvement','seed':20261105,'batch':32,
       'positives_per_anchor':1,'negatives_per_anchor':30,'temperature':.1,'dtype':'float64',
       'single_anchor_gradient_identity_max_abs_error':a,'detached_reweighting_batch_gradient_identity_max_abs_error':b,
       'independently_computed_masked_nce_loss_identity_max_abs_error':loss_error,
       'passes_1e_10':max(a,b,loss_error)<1e-10,
       'note':'Removing stop-gradient from denominator changes the objective. DCL may be negative; fixed .1 hybrid weight is not matched effective gradient strength.'}
    Path('research/dcl-one-positive-gradient-check.json').write_text(json.dumps(r,indent=2)+'\n')
    if not r['passes_1e_10']:raise ValueError('Gradient identity failed')
    print(json.dumps(r))


if __name__=='__main__':main()

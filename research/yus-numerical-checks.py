"""Synthetic mathematics only. These are not model-inference benchmarks."""
import json
import math
from pathlib import Path

def softmax(xs, temperature=1.0):
    top=max(xs)
    exp=[math.exp((x-top)/temperature) for x in xs]
    total=sum(exp)
    return [x/total for x in exp]

result={
    'scope':'Synthetic arithmetic examples. No weights, inference, trained gate or measured accuracy.',
    'temperature':{
        'logits':[2.0,1.0,-1.0],
        'distributions':{str(t):softmax([2.0,1.0,-1.0],t) for t in [0.5,1.0,2.0]},
        'meaning':'A positive scalar temperature changes confidence while preserving the largest logit.'
    },
    'duplicate_option':{
        'two_options':softmax([2.0,0.0]),
        'duplicate_the_first_option':softmax([2.0,2.0,0.0]),
        'meaning':'Even unchanged compatibility scores have different normalized probabilities after a duplicate is added. This is not a measurement of any named model, nor proof that semantic duplicates should always be merged.'
    },
    'separate_coverage':{
        'confident_competition_but_answer_missing':{'conditional_choice':[0.9,0.1],'coverage':0.3,'joint_with_null':[0.7,0.27,0.03]},
        'ambiguous_but_answer_present':{'conditional_choice':[0.5,0.5],'coverage':0.98,'joint_with_null':[0.02,0.49,0.49]},
        'meaning':'Answer availability and competition among supplied answers are mathematically different quantities. Numbers are invented to illustrate the distinction, not calibrated predictions.'
    },
    'zero_errors_one_sided_95pct_upper_bound':{
        str(n):1-math.pow(0.05,1/n) for n in [20,100,299,300,1000]
    },
    'risk_bound_assumptions':'Fixed policy, independent representative accepted decisions, Bernoulli errors, and zero observed errors. Does not hold automatically for correlated examples, selected thresholds, or distribution shift.'
}

if __name__=='__main__':
    out=Path(__file__).with_name('numerical-checks.json')
    out.write_text(json.dumps(result,indent=2))
    print(json.dumps({'scope':result['scope'],'duplicate_top_probability':result['duplicate_option']['duplicate_the_first_option'][0],'upper_error_bound_zero_of_100':result['zero_errors_one_sided_95pct_upper_bound']['100'],'upper_error_bound_zero_of_300':result['zero_errors_one_sided_95pct_upper_bound']['300']}))

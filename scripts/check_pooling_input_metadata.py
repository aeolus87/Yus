"""Fitting-only tokenizer arithmetic; never runs an encoder or scores a request."""
import importlib.metadata
import json
import numpy as np
from transformers import AutoTokenizer
from yus.adequacy import base_artifact, instruction
from yus.benchmark import digest
from yus.layer_support import rows


def main():
    artifact = base_artifact()
    tokenizer = AutoTokenizer.from_pretrained(artifact['encoder'], revision=artifact['revision'], local_files_only=True)
    prefix = instruction('projector')+'\n'; fitting = rows('fit')
    tokenized = tokenizer([prefix+r['text'] for r in fitting], return_offsets_mapping=True,
                          padding=False, truncation=False)
    lengths, prompt_counts, special_counts = [], [], []
    for ids, offsets in zip(tokenized['input_ids'], tokenized['offset_mapping']):
        if any(start < len(prefix) < end for start, end in offsets):
            raise ValueError('A token crosses the prompt boundary')
        lengths.append(len(ids))
        prompt_counts.append(sum(end > start and end <= len(prefix) for start, end in offsets))
        special_counts.append(sum(start == end == 0 for start, end in offsets))
    quantiles = [0, .25, .5, .75, 1]
    result = {
        'scope': 'Fitting-only tokenizer/denominator metadata; no encoder forward, new scores, outcome analysis or reserved requests',
        'encoder': artifact['encoder'], 'revision': artifact['revision'], 'fit_rows_sha256': digest(fitting),
        'transformers_version': importlib.metadata.version('transformers'),
        'rows': len(fitting), 'instruction': prefix.rstrip(),
        'instruction_token_counts': sorted(set(prompt_counts)), 'special_token_counts': sorted(set(special_counts)),
        'quantile_order': ['min', 'q25', 'median', 'q75', 'max'],
        'all_token_count_quantiles_min_q25_median_q75_max': np.quantile(lengths, quantiles).tolist(),
        'instruction_fraction_of_mean_pool_denominator_quantiles': np.quantile(np.asarray(prompt_counts)/lengths, quantiles).tolist(),
        'instruction_plus_special_fraction_quantiles': np.quantile((np.asarray(prompt_counts)+special_counts)/lengths, quantiles).tolist(),
        'interpretation': 'Equal-token arithmetic weights only, not hidden-vector magnitude, causal influence or explanation of rejection failures',
    }
    print(json.dumps(result, indent=2))


if __name__ == '__main__': main()

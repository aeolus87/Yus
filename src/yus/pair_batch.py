"""Assemble right-padded pair rows from independently tokenized datasets.

This utility is prospective: operation-repair-v1 was closed on its original
assembly failure and is deliberately not restarted or rewired to this helper.
"""
import numpy as np

KEYS = ('input_ids', 'attention_mask', 'token_type_ids')


def mixed_pair_batch(archive, pair_counts, batch, *, pad_token_id):
    """Return int64 arrays padded to the selected batch's longest actual row.

    Each archive partition contains all forward rows then all reverse rows.
    Global archive widths may differ. No mutation of source arrays is allowed.
    """
    if not batch or not isinstance(pad_token_id, int) or pad_token_id < 0:
        raise ValueError('Require a nonempty batch and explicit padding ID')
    rows = []
    for part, index, reverse in batch:
        count = pair_counts[part]
        if not 0 <= index < count or not isinstance(reverse, bool):
            raise ValueError('Invalid pair index/direction')
        row_index = index + (count if reverse else 0)
        values = {key: np.asarray(archive[part+'_'+key][row_index]) for key in KEYS}
        if any(x.ndim != 1 or x.dtype != np.int64 for x in values.values()):
            raise ValueError('Expected int64 token vectors')
        mask = values['attention_mask']
        if not np.isin(mask, [0, 1]).all(): raise ValueError('Expected binary attention mask')
        length = int(mask.sum())
        if length < 1 or not np.array_equal(mask, np.r_[np.ones(length, dtype=np.int64), np.zeros(len(mask)-length, dtype=np.int64)]):
            raise ValueError('Expected nonempty right-padded attention mask')
        if any(len(x) != len(mask) for x in values.values()):
            raise ValueError('Token vector widths differ within a partition')
        rows.append((values, length))
    width = max(length for _, length in rows)
    out = {key: np.full((len(rows), width), pad_token_id if key == 'input_ids' else 0, dtype=np.int64) for key in KEYS}
    for row_index, (values, length) in enumerate(rows):
        for key in KEYS:
            out[key][row_index, :length] = values[key][:length]
    return out

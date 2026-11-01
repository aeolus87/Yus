"""Isolated, local-only full-encoder experiment worker. No model runs on import."""
import argparse
from collections import OrderedDict
import json
import hashlib
import math
import os
from pathlib import Path
import random
import time
import traceback

from .runtime import MODEL, REVISION, normalize_options

ARTIFICIAL_CASES = [
    {'id': 'artificial-positive', 'request': 'Open the calendar', 'options': [{'id': 'calendar', 'text': 'Open calendar'}, {'id': 'music', 'text': 'Play music'}], 'valid_option_ids': ['calendar']},
    {'id': 'artificial-none', 'request': 'Water the garden', 'options': [{'id': str(i), 'text': text} for i, text in enumerate(['Open calendar', 'Play music', 'Read email', 'Set alarm', 'Show weather', 'Start timer', 'Take photo', 'Call friend'])], 'valid_option_ids': []},
    {'id': 'artificial-multiple', 'request': 'Show my appointments', 'options': [{'id': 'calendar', 'text': 'Open calendar'}, {'id': 'agenda', 'text': 'Show agenda'}, {'id': 'music', 'text': 'Play music'}], 'valid_option_ids': ['calendar', 'agenda']},
]


def balanced_loss(logits, labels, counts):
    """Equal case mass, then equal positive/negative mass when both exist."""
    import torch
    parts = []
    start = 0
    for count in counts:
        y = labels[start:start + count]
        losses = torch.nn.functional.binary_cross_entropy_with_logits(logits[start:start + count], y, reduction='none')
        positive, negative = y.bool(), ~y.bool()
        groups = [losses[mask].mean() for mask in (positive, negative) if mask.any()]
        parts.append(torch.stack(groups).mean())
        start += count
    if start != logits.numel():
        raise ValueError('Pair counts do not match logits')
    return torch.stack(parts).mean()


def validate_cases(cases):
    if not isinstance(cases, list) or not cases:
        raise ValueError('Nonempty cases required')
    ids = []
    for case in cases:
        ids.append(case['id'])
        if not isinstance(case['request'], str) or not case['request'].strip():
            raise ValueError('Nonempty request required')
        options = normalize_options(case['options'])
        valid = case['valid_option_ids']
        if not isinstance(valid, list) or len(valid) != len(set(valid)) or not set(valid) <= {o.id for o in options}:
            raise ValueError('Invalid valid_option_ids')
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate case IDs')


def parameter_bindings(model):
    """Bind BERT tensors by identity, independent of ST wrapper names."""
    backbone = model[0].auto_model
    names = {id(parameter): name for name, parameter in model.named_parameters()}
    unused = {names[id(backbone.pooler.dense.weight)], names[id(backbone.pooler.dense.bias)]}
    tracked = (names[id(backbone.embeddings.word_embeddings.weight)],
               names[id(backbone.encoder.layer[0].attention.self.query.weight)])
    return unused, tracked


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


class Encoder:
    def __init__(self, device, candidate=None):
        import torch
        from sentence_transformers import SentenceTransformer
        if device not in ('cpu', 'mps'):
            raise ValueError('Only CPU/MPS supported')
        self.torch = torch
        self.model = SentenceTransformer(MODEL, revision=REVISION, device=device,
                                         local_files_only=True, trust_remote_code=False).float()
        self.device = device
        self.prefixed = candidate is not None
        self.raw_scale = torch.nn.Parameter(torch.tensor(1., device=device))
        self.bias = torch.nn.Parameter(torch.tensor(0., device=device))
        if sum(p.numel() for p in self.model.parameters()) != 22713216:
            raise ValueError('Unexpected pinned encoder parameter count')
        if candidate:
            from safetensors.torch import load_file
            manifest = json.loads((Path(candidate) / 'manifest.json').read_text())
            required = {'model': MODEL, 'revision': REVISION, 'dtype': 'float32',
                        'prefixes': ['request: ', 'action: '], 'encoder_parameters': 22713216,
                        'scalar_parameters': 2, 'scale_transform': 'softplus',
                        'selection': 'fixed final step; no validation selection'}
            if any(manifest.get(k) != v for k, v in required.items()):
                raise ValueError('Candidate manifest mismatch')
            if manifest.get('weights_sha256') != file_sha256(Path(candidate) / 'weights.safetensors'):
                raise ValueError('Candidate weights hash mismatch')
            state = load_file(str(Path(candidate) / 'weights.safetensors'), device='cpu')
            self.model.load_state_dict({k.removeprefix('encoder.'): v for k, v in state.items() if k.startswith('encoder.')}, strict=True)
            with torch.no_grad():
                self.raw_scale.copy_(state['raw_scale']); self.bias.copy_(state['bias'])
        if candidate:
            self.serialized_weights_bytes = (Path(candidate) / 'weights.safetensors').stat().st_size
        else:
            from huggingface_hub import hf_hub_download
            pinned_weights = hf_hub_download(MODEL, 'model.safetensors', revision=REVISION, local_files_only=True)
            self.serialized_weights_bytes = Path(pinned_weights).stat().st_size
        self.cache = OrderedDict()

    def sync(self):
        if self.device == 'mps':
            self.torch.mps.synchronize()

    def validate(self, text, role):
        tokenizer = self.model.tokenizer
        raw = len(tokenizer(text, add_special_tokens=True, truncation=False)['input_ids'])
        full = ('request: ' if role == 'request' else 'action: ') + text if self.prefixed else text
        context = len(tokenizer(full, add_special_tokens=True, truncation=False)['input_ids'])
        if raw > (128 if role == 'request' else 48) or context > 256 or context > self.model.max_seq_length:
            raise ValueError('Token budget exceeded; truncation forbidden')
        return full

    def vectors(self, texts, role):
        texts = [self.validate(t, role) for t in texts]
        features = {k: v.to(self.device) if isinstance(v, self.torch.Tensor) else v
                    for k, v in self.model.tokenize(texts).items()}
        return self.torch.nn.functional.normalize(self.model(features)['sentence_embedding'].float(), dim=-1)

    def prepare(self, options):
        missing = []
        seen = set()
        # Protect requested cache hits before inserting newly encoded actions.
        for option in options:
            text = option['text']
            self.validate(text, 'action')
            if text in self.cache:
                self.cache.move_to_end(text)
            elif text not in seen:
                missing.append(text)
                seen.add(text)
        if missing:
            vectors = self.vectors(missing, 'action').detach().float()
            for index, text in enumerate(missing):
                self.cache[text] = vectors[index:index + 1]
                if len(self.cache) > 256:
                    self.cache.popitem(last=False)
        for option in options:
            self.cache.move_to_end(option['text'])

    def scores(self, case):
        normalize_options(case['options'])
        self.prepare(case['options'])
        query = self.vectors([case['request']], 'request')
        values = (query @ self.torch.cat([self.cache[o['text']] for o in case['options']]).T).flatten()
        if self.prefixed:
            values = self.torch.nn.functional.softplus(self.raw_scale) * values + self.bias
        scores = {o['id']: float(v) for o, v in zip(case['options'], values.detach().cpu().tolist(), strict=True)}
        if not all(math.isfinite(value) for value in scores.values()):
            raise ValueError('Nonfinite scores')
        return scores

    def train_batch(self, cases):
        torch = self.torch
        queries = self.vectors([c['request'] for c in cases], 'request')
        actions = self.vectors([o['text'] for c in cases for o in c['options']], 'action')
        counts = [len(c['options']) for c in cases]
        query_pairs = torch.repeat_interleave(queries, torch.tensor(counts, device=self.device), dim=0)
        logits = torch.nn.functional.softplus(self.raw_scale) * (query_pairs * actions).sum(-1) + self.bias
        labels = torch.tensor([float(o['id'] in c['valid_option_ids']) for c in cases for o in c['options']], device=self.device)
        return balanced_loss(logits, labels, counts)

    def save(self, directory):
        from safetensors.torch import save_file
        state = {'encoder.' + k: v.detach().cpu().contiguous() for k, v in self.model.state_dict().items()}
        state.update(raw_scale=self.raw_scale.detach().cpu(), bias=self.bias.detach().cpu())
        save_file(state, str(directory / 'weights.safetensors'))
        manifest = {'model': MODEL, 'revision': REVISION, 'dtype': 'float32', 'prefixes': ['request: ', 'action: '], 'encoder_parameters': 22713216, 'scalar_parameters': 2, 'scale_transform': 'softplus', 'selection': 'fixed final step; no validation selection'}
        manifest['weights_sha256'] = file_sha256(directory / 'weights.safetensors')
        (directory / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')


def run(job, report):
    import torch
    directory = Path(job['artifact_dir'])
    directory.mkdir(parents=True, exist_ok=False)
    mode = job['mode']
    if mode not in ('smoke', 'train', 'score'):
        raise ValueError('Unknown mode')
    cases = ARTIFICIAL_CASES if mode == 'smoke' else job['cases']
    validate_cases(cases)
    repetitions = int(job.get('repetitions', 1))
    if repetitions < 1:
        raise ValueError('Positive repetitions required')
    seed = int(job.get('seed', 17))
    random.seed(seed); torch.manual_seed(seed)
    report.update(mode=mode, seed=seed, stage='cold_load', timings={})
    start = time.perf_counter()
    encoder = Encoder(job.get('device', 'cpu'), job.get('candidate_artifact') if mode == 'score' else None)
    encoder.sync(); report['timings']['cold_load_seconds'] = time.perf_counter() - start
    report.update(encoder_parameters=22713216, scalar_parameters=2 if mode != 'score' or encoder.prefixed else 0,
                  encoder_live_bytes=sum(p.numel()*p.element_size() for p in encoder.model.parameters()), scalar_live_bytes=8 if mode != 'score' or encoder.prefixed else 0,
                  total_parameters=22713218 if mode != 'score' or encoder.prefixed else 22713216,
                  total_parameter_bytes=90852872 if mode != 'score' or encoder.prefixed else 90852864,
                  serialized_weights_bytes=encoder.serialized_weights_bytes,
                  device=encoder.device, dtype='float32', local_files_only=True)
    if mode in ('smoke', 'train'):
        encoder.prefixed = True
        encoder.model.train()
        optimizer = torch.optim.AdamW([*encoder.model.parameters(), encoder.raw_scale, encoder.bias], lr=float(job.get('lr', 2e-5)), weight_decay=float(job.get('weight_decay', .01)))
        steps = 1 if mode == 'smoke' else int(job['steps'])
        batch_cases = int(job.get('batch_cases', len(cases)))
        if steps < 1 or batch_cases < 1:
            raise ValueError('Positive steps/batch_cases required')
        named_parameters = dict(encoder.model.named_parameters())
        unused_pooler, tracked_weights = parameter_bindings(encoder.model)
        before = {name: named_parameters[name].detach().clone() for name in tracked_weights}
        losses = []
        report['stage'] = 'training'
        for step in range(steps):
            batch = cases if mode == 'smoke' else random.sample(cases, min(batch_cases, len(cases)))
            optimizer.zero_grad(set_to_none=True)
            loss = encoder.train_batch(batch)
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite loss')
            loss.backward()
            missing = [name for name, p in named_parameters.items() if p.requires_grad and p.grad is None]
            used = [name for name, p in named_parameters.items() if p.grad is not None]
            report.update(missing_gradient_parameter_names=missing, used_gradient_parameter_names=used,
                          allowed_unused_parameter_names=sorted(unused_pooler))
            gradients = [p.grad for name, p in named_parameters.items() if name not in unused_pooler]
            gradients += [encoder.raw_scale.grad, encoder.bias.grad]
            if set(missing) != unused_pooler or any(g is None or not torch.isfinite(g).all() for g in gradients):
                raise ValueError('Missing/nonfinite encoder gradients')
            if any(not bool(torch.any(named_parameters[name].grad != 0).item()) for name in tracked_weights):
                raise ValueError('Embedding or transformer block has zero gradient')
            optimizer.step(); losses.append(float(loss.detach().cpu()))
        changed_weights = {name: bool(torch.any(named_parameters[name].detach() != before[name]).item()) for name in tracked_weights}
        changed = all(changed_weights.values())
        report['changed_encoder_weights'] = changed_weights
        if not changed:
            raise ValueError('Encoder weight did not change')
        encoder.model.eval(); encoder.sync()
        with torch.no_grad():
            expected = [encoder.scores(c) for c in cases]
        report.update(losses=losses, steps=steps, learned_scale=float(torch.nn.functional.softplus(encoder.raw_scale).detach().cpu()), learned_bias=float(encoder.bias.detach().cpu()), checks={'finite_gradients': True, 'encoder_weight_changed': changed, 'full_encoder_training': True, 'token_limits_no_truncation': True})
        report['stage'] = 'save'; start = time.perf_counter(); encoder.save(directory)
        report['timings']['save_seconds'] = time.perf_counter()-start
        report['serialized_weights_bytes'] = (directory/'weights.safetensors').stat().st_size
        del optimizer, before, named_parameters, loss, gradients, encoder
        report['stage'] = 'reload'; start = time.perf_counter()
        encoder = Encoder(job.get('device', 'cpu'), directory); encoder.model.eval(); encoder.sync()
        report['timings']['reload_seconds'] = time.perf_counter()-start
        with torch.no_grad():
            actual = [encoder.scores(c) for c in cases]
        tolerance = 1e-4 if encoder.device == 'mps' else 1e-5
        error = max(abs(a[k]-b[k]) for a,b in zip(expected,actual,strict=True) for k in a)
        report['checks']['reload_score_equivalence'] = error <= tolerance
        report.update(reload_max_abs_error=error, reload_tolerance=tolerance)
        if error > tolerance:
            raise ValueError('Reload score mismatch')
    if mode == 'smoke':
        report['artificial_batch_audit'] = {'case_option_counts': [len(c['options']) for c in cases],
                                             'includes_none_valid': any(not c['valid_option_ids'] for c in cases),
                                             'includes_multiple_valid': any(len(c['valid_option_ids']) > 1 for c in cases)}
    encoder.model.eval(); report['stage'] = 'scoring'
    timings, changed_timings, first_pass_timings, results = [], [], [], []
    with torch.no_grad():
        for case in cases:
            encoder.cache.clear(); encoder.sync(); start = time.perf_counter()
            encoder.scores(case); encoder.sync()
            first_pass_timings.append({'case_id': case['id'], 'seconds': time.perf_counter()-start})
            encoder.prepare(case['options']); encoder.scores(case); encoder.sync()
            for _ in range(repetitions):
                start = time.perf_counter(); scores = encoder.scores(case); encoder.sync()
                timings.append({'case_id': case['id'], 'seconds': time.perf_counter()-start})
            encoder.cache.clear(); encoder.sync(); start = time.perf_counter()
            encoder.scores(case); encoder.sync()
            changed_timings.append({'case_id': case['id'], 'seconds': time.perf_counter()-start})
            results.append({'id': case['id'], 'scores': scores})
    import resource
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    report.update(scores=results, first_pass_handler_timings=first_pass_timings, cached_handler_timings=timings, changed_options_handler_timings=changed_timings,
                  timing_protocol='first-pass full handler timed per case before preparation/warm call with cleared cache, including new shapes and cache misses; one subsequent warm call per case; all options cached before cached timer; changed-options timer starts with empty cache; synchronization included; full validation and current-ID mapping included',
                  resource_scope='fresh scoring subprocess' if mode == 'score' else 'training/smoke process; excluded from inference resource gate',
                  mps_driver_allocated_bytes=torch.mps.driver_allocated_memory() if encoder.device == 'mps' else None,
                  process_peak_rss_bytes=rss if os.sys.platform == 'darwin' else rss*1024,
                  mps_current_allocated_bytes=torch.mps.current_allocated_memory() if encoder.device == 'mps' else None,
                  scope='Artificial mechanism smoke only; no accuracy benchmark or candidate promotion' if mode == 'smoke' else 'Fixed training/scoring only; no validation selection or promotion', status='ok', stage='complete')


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--job', required=True); parser.add_argument('--output', required=True)
    args = parser.parse_args(); report = {'status': 'failed', 'stage': 'read_job'}
    try:
        job = json.loads(Path(args.job).read_text()); run(job, report)
    except Exception as exc:
        report.update(status='failed', error=f'{type(exc).__name__}: {exc}', traceback=traceback.format_exc())
    with Path(args.output).open('x') as stream:
        stream.write(json.dumps(report, indent=2, allow_nan=False) + '\n')
    return 0 if report['status'] == 'ok' else 1


if __name__ == '__main__':
    raise SystemExit(main())

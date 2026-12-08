"""Extract proposal-defined features from recorded Qwen2.5-7B-Instruct tensors.
All indices in feature tensors are zero-based. Optional answer CSV uses
one-based inclusive decoding steps: question_id,strategy,start_step,end_step.
"""
import os
os.environ['OMP_NUM_THREADS'] = '4'
os.environ['MKL_NUM_THREADS'] = '4'

import argparse
import csv
import json
from pathlib import Path

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
STRATEGIES = ('direct', 'cot', 'structured')
LAYERS, HIDDEN, VOCAB = 28, 3584, 152064
EOS_IDS = (151645, 151643)
CPU_THREADS = 4
VERSION = '1.0'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def cosine_distance(a, b):
    # Zero-norm vectors have no defined direction: fail rather than invent it.
    require(bool((a.norm(dim=-1) > 0).all() and (b.norm(dim=-1) > 0).all()),
            'Zero-norm residual vector')
    return 1.0 - F.cosine_similarity(a, b, dim=-1).clamp(-1, 1)


def read_answers(path):
    if path is None:
        return {}
    spans = {}
    with path.open(encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            key = (row['question_id'], row['strategy'])
            require(key not in spans, f'Duplicate answer span: {key}')
            spans[key] = (int(row['start_step']), int(row['end_step']))
    return spans


@torch.inference_mode()
def extract(raw, question, strategy, span=None):
    # Accept either common metadata key; preserve it without modification.
    meta = raw.get('metadata', raw.get('meta', {}))
    require(isinstance(meta, dict), 'Invalid metadata')
    if 'strategy' in meta:
        require(meta['strategy'] == strategy, 'Strategy mismatch')
    if isinstance(meta.get('question'), dict):
        require(meta['question']['id'] == question['id'], 'Question ID mismatch')
        require(meta['question']['question'] == question['question'], 'Question text mismatch')
    prompt = torch.as_tensor(raw['prompt_ids'], dtype=torch.long).flatten()
    generated = torch.as_tensor(raw['generated_ids'], dtype=torch.long).flatten()
    n, t = prompt.numel(), generated.numel()
    r, z = raw['residual'], raw['logits']
    require(n > 0 and t > 0, 'Empty prompt/generation')
    require(tuple(r.shape) == (LAYERS, n + t - 1, HIDDEN), 'Residual shape mismatch')
    require(tuple(z.shape) == (t, VOCAB), 'Logit shape mismatch')
    require(r.dtype == z.dtype == torch.bfloat16, 'Expected BF16 raw tensors')
    require(bool(((generated >= 0) & (generated < VOCAB)).all()), 'Invalid generated IDs')
    require(bool(((prompt >= 0) & (prompt < VOCAB)).all()), 'Invalid prompt IDs')
    require(bool(torch.isfinite(r).all()), 'Nonfinite residual')
    stop = raw.get('stop_reason', raw.get('stop'))
    eos = torch.isin(generated, torch.tensor(EOS_IDS))
    require(not bool(eos[:-1].any()), 'EOS before final step')
    require(stop in ('eos', 'max_new_tokens'), 'Unknown stop reason')
    require((stop == 'eos') == bool(eos[-1]), 'Stop reason / EOS mismatch')

    # Compute in FP32, one layer at a time to limit temporary RAM.
    p = n + t - 1
    norm = torch.empty((LAYERS, p), dtype=torch.float32)
    inter_layer = torch.empty((LAYERS - 1, p), dtype=torch.float32)
    inter_step = torch.empty((LAYERS, t - 1), dtype=torch.float32)
    prev = None
    for layer in range(LAYERS):
        h = r[layer].float()
        norm[layer] = h.norm(dim=-1)
        if prev is not None:
            inter_layer[layer - 1] = cosine_distance(prev, h)
        # Prediction state at step j: residual position n-1+j.
        pred = h[n - 1:n - 1 + t]
        if t > 1:
            inter_step[layer] = cosine_distance(pred[:-1], pred[1:])
        prev = h
    # Layer numbers 1, 14, 28 (human numbering). Signed norm changes.
    pairs = [(0, 13), (13, 27)]
    norm_change = torch.stack([norm[b] - norm[a] for a, b in pairs])
    direction_change = torch.stack([cosine_distance(r[a].float(), r[b].float())
                                    for a, b in pairs])

    # L1/L2/L3 for EVERY emitted token; answer spans selected separately.
    # Rank = 1 + number of strictly higher logits (ties share rank).
    # Margin = selected logit minus highest competing token logit.
    token_logit = torch.empty(t, dtype=torch.float32)
    token_rank = torch.empty(t, dtype=torch.long)
    token_margin = torch.empty(t, dtype=torch.float32)
    for start in range(0, t, 32):
        end = min(start + 32, t)
        zz = z[start:end].float()
        ids = generated[start:end, None]
        require(bool(torch.isfinite(zz).all()), 'Nonfinite logits')
        require(torch.equal(zz.argmax(dim=-1), ids[:, 0]), 'Greedy token mismatch')
        target = zz.gather(1, ids).squeeze(1)
        token_logit[start:end] = target
        token_rank[start:end] = 1 + (zz > target[:, None]).sum(dim=1)
        zz.scatter_(1, ids, float('-inf'))
        token_margin[start:end] = target - zz.max(dim=1).values

    answer = None
    if span is not None:
        a, b = span
        require(1 <= a <= b <= t, 'Answer span outside generation')
        s = slice(a - 1, b)
        require(not bool(eos[s].any()), 'Answer span contains EOS')
        answer = dict(start_step=a, end_step=b, token_ids=generated[s].clone(),
                      L1=token_logit[s].clone(), L2=token_rank[s].clone(),
                      L3=token_margin[s].clone())

    return {
        'feature_version': VERSION, 'question': question, 'strategy': strategy,
        'source_metadata': meta, 'text': raw['text'], 'stop_reason': stop,
        'prompt_ids': prompt, 'generated_ids': generated,
        'n_prompt_tokens': n, 'n_generated_tokens': t,
        'prediction_positions': torch.arange(n - 1, n - 1 + t),
        'is_eos': eos, 'layer_pairs_R4': [(1, 14), (14, 28)],
        'R1': norm, 'R2': inter_layer, 'R3': inter_step,
        'R4a': norm_change, 'R4b': direction_change,
        'L1': token_logit, 'L2': token_rank, 'L3': token_margin,
        'answer_features': answer,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw', type=Path, default=REPO_ROOT / 'output' / 'final')
    p.add_argument('--out', type=Path, default=REPO_ROOT / 'output' / 'features')
    p.add_argument('--questions', type=Path, default=REPO_ROOT / 'data' / 'questions.jsonl')
    p.add_argument('--limit', type=int, default=0, help='First N questions, 0 = all')
    p.add_argument('--answer-spans', type=Path, default=None)
    args = p.parse_args()
    require(args.limit >= 0, 'Negative limit')
    require(args.raw.resolve() != args.out.resolve() and args.raw.resolve() not in args.out.resolve().parents,
            'Output directory must be outside raw directory')
    torch.set_num_threads(CPU_THREADS)
    torch.set_num_interop_threads(1)
    rows = [json.loads(line) for line in args.questions.read_text(encoding='utf-8').splitlines() if line.strip()]
    require(len(rows) == 200 and len({q['id'] for q in rows}) == 200, 'Expected 200 unique questions')
    require(all(q['id'].isalnum() for q in rows), 'Invalid question ID')
    expected = {(q['id'], s) for q in rows for s in STRATEGIES}
    spans = read_answers(args.answer_spans)
    require(set(spans) <= expected, 'Unknown answer span ID or strategy')
    if args.limit:
        rows = rows[:args.limit]
    jobs = [(q, s, args.raw / s / f"{q['id']}.pt") for q in rows for s in STRATEGIES]
    missing = [str(path) for _, _, path in jobs if not path.is_file()]
    require(not missing, 'Missing raw files: ' + ', '.join(missing[:10]))
    args.out.mkdir(parents=True, exist_ok=True)
    summary = []
    for i, (q, s, src) in enumerate(jobs, 1):
        key = (q['id'], s)
        print(f'[{i}/{len(jobs)}] EXTRACTING {q["id"]} - {s}', flush=True)
        raw = torch.load(src, map_location='cpu', weights_only=True)
        feat = extract(raw, q, s, spans.get(key))
        dst = args.out / s / src.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix('.tmp')
        torch.save(feat, tmp)
        tmp.replace(dst)
        feature_file = dst.relative_to(REPO_ROOT) if dst.is_relative_to(REPO_ROOT) else dst
        summary.append(dict(question_id=q['id'], strategy=s, task=q['task'],
                            prompt_tokens=feat['n_prompt_tokens'], generated_tokens=feat['n_generated_tokens'],
                            stop_reason=feat['stop_reason'], answer_annotated=feat['answer_features'] is not None,
                            feature_file=feature_file.as_posix()))
        print('Saved:', dst, flush=True)
        del raw, feat
    with (args.out / 'manifest.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    annotated = sum(r['answer_annotated'] for r in summary)
    print(f'Completed: {len(summary)} feature files; answer spans: {annotated}/{len(summary)}', flush=True)
    if annotated != len(summary):
        print('L1/L2/L3 are available for all generated tokens; final-answer selection remains pending.', flush=True)


if __name__ == '__main__':
    main()

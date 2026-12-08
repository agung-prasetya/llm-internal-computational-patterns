"""Select final-answer L1/L2/L3 from previously extracted features (CPU only)."""
import argparse
import csv
import json
from pathlib import Path
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def select(f, r):
    q, s = r['question_id'], r['strategy']
    require(f['question']['id'] == q and f['strategy'] == s, 'Feature identity mismatch')
    a, b = int(r['start_step']), int(r['end_step'])
    t = int(f['n_generated_tokens'])
    require(1 <= a <= b <= t, 'Invalid span')
    require(f['generated_ids'].shape == (t,) and f['is_eos'].shape == (t,), 'Invalid token shape')
    sl = slice(a-1, b)
    ids = f['generated_ids'][sl].tolist()
    require(ids == json.loads(r['token_ids']), 'Token IDs mismatch')
    require(not bool(f['is_eos'][sl].any()), 'EOS inside answer')
    text = f['text']
    require(text[int(r['char_start']):int(r['char_end_exclusive'])] == r['answer_text'], 'Answer text mismatch')
    require(text[int(r['token_char_start']):int(r['token_char_end_exclusive'])] == r['covered_text'], 'Covered text mismatch')
    require(r['review_status'] in ('correct','wrong'), 'Invalid correctness label')
    vals = {}
    for k in ('L1','L2','L3'):
        require(f[k].shape == (t,), f'Invalid {k} shape')
        x = f[k][sl]
        require(bool(torch.isfinite(x).all()), f'Nonfinite {k}')
        vals[k] = x.tolist()
    require(all(x == 1 for x in vals['L2']), 'Unexpected rank for greedy decoding')
    require(all(x >= 0 for x in vals['L3']), 'Negative logit margin')
    return [dict(question_id=q, strategy=s, task=f['question']['task'], review_status=r['review_status'], answer_text=r['answer_text'], covered_text=r['covered_text'], start_step=a, end_step=b, decoding_step=a+i, token_id=tid, L1=vals['L1'][i], L2=vals['L2'][i], L3=vals['L3'][i]) for i,tid in enumerate(ids)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--spans', type=Path, default=REPO_ROOT / 'data' / 'answer_spans.csv')
    p.add_argument('--features', type=Path, default=REPO_ROOT / 'output' / 'features')
    p.add_argument('--out', type=Path, default=REPO_ROOT / 'results' / 'answer_token_features.csv')
    args = p.parse_args()
    require(args.out.suffix.lower()=='.csv' and args.out.resolve()!=args.spans.resolve(), 'Use a separate CSV output')
    with args.spans.open(encoding='utf-8-sig', newline='') as fp:
        rows = list(csv.DictReader(fp))
    keys = [(r['question_id'],r['strategy']) for r in rows]
    qs = {q for q,s in keys}
    require(len(rows)==600 and len(qs)==200 and set(keys)=={(q,s) for q in qs for s in ('direct','cot','structured')} and all(q.isalnum() for q in qs), 'Incomplete or duplicate question/strategy grid')
    output = []
    torch.set_num_threads(4)
    for r in rows:
        q,s = r['question_id'],r['strategy']
        try:
            f = torch.load(args.features / s / (q+'.pt'), map_location='cpu', weights_only=True)
            output.extend(select(f,r))
        except Exception as e:
            raise RuntimeError(f'{q}/{s}: {e}') from e
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix('.csv.tmp')
    with tmp.open('w', encoding='utf-8-sig', newline='') as fp:
        w = csv.DictWriter(fp, fieldnames=list(output[0])); w.writeheader(); w.writerows(output)
    tmp.replace(args.out)
    print(f'Completed: {len(rows)}/600 responses; {len(output)} answer tokens; saved {args.out}')


if __name__=='__main__':
    main()

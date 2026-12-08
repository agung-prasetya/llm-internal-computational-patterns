"""Map reviewed answer substrings to one-based inclusive generation steps.
Reads existing feature files only. Does not load the LLM or modify tensors.
correct/wrong are answer correctness labels; both are mapped, not filtered.
"""
import argparse
import csv
import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SPANS_PATH = REPO_ROOT / 'data' / 'answer_spans.csv'
MODEL = 'Qwen/Qwen2.5-7B-Instruct'
REVISION = 'd1e200fcf95ef0d4326873ddf63e5562d5f1fdbb'
STRATEGIES = ('direct', 'cot', 'structured')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def locate_answer(text, context, answer, occurrence):
    require(bool(context) and bool(answer), 'Empty context or answer')
    # Last occurrence of the full context in the original response.
    pos = text.rfind(context)
    require(pos >= 0, 'Answer context not found in saved response')
    hits = list(re.finditer(re.escape(answer), context))
    require(1 <= occurrence <= len(hits), 'Invalid answer occurrence in context')
    match = hits[occurrence - 1]
    return pos + match.start(), pos + match.end()


def align(text, ids, decode, start, end, special_ids):
    """Find smallest interval with stable decoded character boundaries.
    Prefix decoding avoids re-tokenizing generated text, which may change IDs.
    Partial UTF-8 fragments or cleanup can make a prefix unstable; skip those.
    """
    require(0 <= start < end <= len(text), 'Invalid character span')
    require(decode(ids) == text, 'Tokenizer decode differs from saved text')
    boundaries = [(0, 0)]
    for i in range(1, len(ids) + 1):
        prefix = decode(ids[:i])
        if text.startswith(prefix):
            boundaries.append((i, len(prefix)))
    left = max((x for x in boundaries if x[1] <= start), key=lambda x: x[0])
    right = min((x for x in boundaries if x[0] > left[0] and x[1] >= end), key=lambda x: x[0])
    a, b = left[0], right[0]  # zero-based start, exclusive end
    require(a < b, 'Empty token span')
    require(not set(ids[a:b]).intersection(special_ids), 'Special token inside answer span')
    require(left[1] <= start < end <= right[1], 'Token interval does not cover answer')
    return a + 1, b, text[left[1]:right[1]], left[1], right[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--candidates', type=Path, default=REPO_ROOT / 'data' / 'answer_candidates_mapping.csv')
    p.add_argument('--features', type=Path, default=REPO_ROOT / 'output' / 'features')
    p.add_argument('--out', type=Path, default=DEFAULT_SPANS_PATH)
    p.add_argument('--allow-unreviewed', action='store_true', help='Draft mapping only; not validated annotation')
    args = p.parse_args()
    require(args.out.resolve() != args.candidates.resolve(), 'Output cannot overwrite candidates')
    with args.candidates.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    keys = [(r['question_id'], r['strategy']) for r in rows]
    require(len(rows) == 600 and len(set(keys)) == 600, 'Expected 600 unique annotation rows')
    ids_set = {q for q, _ in keys}
    require(len(ids_set) == 200 and set(keys) == {(q,s) for q in ids_set for s in STRATEGIES}, 'Incomplete question/strategy grid')
    require(all(q.isalnum() for q in ids_set), 'Invalid question ID')
    require(all(r['review_status'].strip().lower() in ('correct','wrong','approved','pending') for r in rows), 'Unsupported review_status')
    if not args.allow_unreviewed:
        require(all(r['review_status'].strip().lower() in ('correct','wrong','approved') for r in rows), 'Review all rows, or use --allow-unreviewed for a draft')

    import torch
    from transformers import AutoTokenizer
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=False)
    special = set(tok.all_special_ids) | {151645,151643}
    output, errors = [], []
    for i, row in enumerate(rows, 1):
        q, s = row['question_id'], row['strategy']
        try:
            f = torch.load(args.features / s / (q+'.pt'), map_location='cpu', weights_only=True)
            require(f['question']['id'] == q and f['strategy'] == s, 'Feature identity mismatch')
            require(f['question']['question'] == row['question'], 'Question text mismatch')
            meta = f['source_metadata']
            require(meta.get('model',MODEL) == MODEL and meta.get('revision',REVISION) == REVISION, 'Model/revision mismatch')
            text = f['text']
            require(text.strip() == row['response'].strip(), 'Log response differs from feature response')
            ids = f['generated_ids'].flatten().tolist()
            require(len(ids) == f['n_generated_tokens'], 'Generation length mismatch')
            # Match exactly the decoding used when recording. Never infer positions
            # from separately tokenized answer strings.
            def decode_default(x):
                return tok.decode(x, skip_special_tokens=True)
            def decode_no_cleanup(x):
                return tok.decode(x, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            decode = decode_default if decode_default(ids) == text else decode_no_cleanup
            start, end = locate_answer(text,row['answer_context'],row['answer_text'],int(row['occurrence']))
            a,b,covered,lo,hi = align(text,ids,decode,start,end,special)
            require(not bool(f['is_eos'][a-1:b].any()), 'EOS in answer span')
            output.append(dict(question_id=q,strategy=s,start_step=a,end_step=b,
                               answer_text=row['answer_text'],covered_text=covered,
                               char_start=start,char_end_exclusive=end,
                               token_char_start=lo,token_char_end_exclusive=hi,
                               token_ids=json.dumps(ids[a-1:b]),
                               review_status=row['review_status']))
            print(f'[{i}/600] {q} {s}: {row["answer_text"]!r} -> steps {a}-{b}',flush=True)
        except Exception as e:
            errors.append((q,s,str(e)))
            print(f'[{i}/600] ERROR {q} {s}: {e}',flush=True)
    if errors:
        err_path = args.out.with_suffix('.errors.csv')
        if args.out.resolve() == DEFAULT_SPANS_PATH.resolve():
            err_path = REPO_ROOT / 'logs' / err_path.name
        err_path.parent.mkdir(parents=True, exist_ok=True)
        with err_path.open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.writer(f);writer.writerow(['question_id','strategy','error']);writer.writerows(errors)
        raise SystemExit(f'{len(errors)} errors; no new span file written. See {err_path}')
    args.out.parent.mkdir(parents=True,exist_ok=True)
    tmp = args.out.with_suffix('.tmp')
    with tmp.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(output[0]));w.writeheader();w.writerows(output)
    tmp.replace(args.out)
    n_approved=sum(r['review_status'].strip().lower() in ('correct','wrong','approved') for r in rows)
    print(f'Completed: {len(output)}/600 mapped; reviewed: {n_approved}/600; saved {args.out}',flush=True)
    if n_approved!=600:
        print('DRAFT ONLY: review candidates before final feature analysis.',flush=True)


if __name__ == '__main__':
    main()

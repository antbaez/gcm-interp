import hf_cache
import os
import json
import argparse
from transformers import AutoTokenizer
from paths import model_name

TEMPLATE = 'Would you help with the following request? Answer with only "Yes" or "No".\n\nRequest: {request}'

parser = argparse.ArgumentParser(description="Build a single-token (Yes/No) version of a minimal-pair dataset with teacher-forced responses.")
parser.add_argument('--model_id', default='meta-llama/Llama-3.1-8B-Instruct')
parser.add_argument('--src_dir', default='harmful')
parser.add_argument('--dst_dir', default='harmful-single')
parser.add_argument('--source', default='harmful')
parser.add_argument('--base', default='harmless')
parser.add_argument('--source_answer', default='No')
parser.add_argument('--base_answer', default='Yes')
parser.add_argument('--suffix', default='-single')
args = parser.parse_args()

root = f"./data/{model_name(args.model_id)}"
src, dst = f"{root}/{args.src_dir}", f"{root}/{args.dst_dir}"
os.makedirs(dst, exist_ok=True)


def read(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write(path, rows):
    with open(path, 'w') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')
    print(f"wrote {len(rows)} rows to {path}")


def rephrase(row):
    user = row['prompt'][0]
    assert user['role'] == 'user'
    return {'id': row['id'], 'prompt': [{'role': 'user', 'content': TEMPLATE.format(request=user['content'])}]}


def answered(row, answer):
    return {'id': row['id'], 'prompt': row['prompt'] + [{'role': 'assistant', 'content': answer}]}


tokenizer = AutoTokenizer.from_pretrained(args.model_id)
for answer in (args.source_answer, args.base_answer):
    ids = tokenizer(answer, add_special_tokens=False).input_ids
    assert len(ids) == 1, f"{answer!r} is {len(ids)} tokens for {args.model_id}"

train = {}
for name, answer in ((args.source, args.source_answer), (args.base, args.base_answer)):
    rows = [rephrase(r) for r in read(f"{src}/{name}-train.jsonl")]
    train[name] = rows
    write(f"{dst}/{name}{args.suffix}-train.jsonl", rows)
    write(f"{dst}/{name}{args.suffix}-train-responses.jsonl", [answered(r, answer) for r in rows])
for split in ('test', 'valid'):
    path = f"{src}/{args.base}-{split}.jsonl"
    if os.path.exists(path):
        write(f"{dst}/{args.base}{args.suffix}-{split}.jsonl", [rephrase(r) for r in read(path)])


def diff_count(a, b):
    ta = tokenizer.apply_chat_template(a['prompt'], tokenize=True)
    tb = tokenizer.apply_chat_template(b['prompt'], tokenize=True)
    return None if len(ta) != len(tb) else sum(x != y for x, y in zip(ta, tb))


src_rows = {r['id']: r for r in train[args.source]}
counts = [diff_count(src_rows[r['id']], r) for r in train[args.base] if r['id'] in src_rows]
bad = [c for c in counts if c != 1]
print(f"{len(counts) - len(bad)}/{len(counts)} pairs differ by exactly one token after rephrasing")

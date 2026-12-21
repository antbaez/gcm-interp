import hf_cache
import argparse
import json
import os
from types import SimpleNamespace

from tqdm import tqdm

from eval.eval_runner import capture_base_batch, save_atomic
from model_handler import ModelHandler
from paths import data_path, prompt_acts_path

parser = argparse.ArgumentParser(description="Save residual-stream activations of the plain model (no ReFT) on the prompts of each dataset.")
parser.add_argument('--model_id', default='meta-llama/Llama-3.1-8B-Instruct')
parser.add_argument('--datasets', nargs='+', default=['harmful', 'harmless', 'harmful-single', 'harmless-single'])
parser.add_argument('--split', default='train')
parser.add_argument('--layers', type=int, nargs='+', default=list(range(11, 32)))
parser.add_argument('--device', default='cuda:0')
args = parser.parse_args()

todo = [(name, prompt_acts_path(args.model_id, name, args.layers, args.split)) for name in args.datasets]
todo = [(name, path) for name, path in todo if not os.path.exists(path)]
if not todo:
    raise SystemExit('All activation files already exist.')

handler = ModelHandler(SimpleNamespace(args=SimpleNamespace(model_id=args.model_id, device=args.device, pyreft=True, source='harmful')))
model, tokenizer = handler.model, handler.tokenizer
model.eval()

for name, path in todo:
    with open(f"{data_path(args.model_id, name)}/{name}-{args.split}.jsonl") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    examples = []
    for row in tqdm(rows, desc=name):
        text = tokenizer.apply_chat_template(row['prompt'], add_generation_prompt=True, tokenize=False)
        has_bos = tokenizer.bos_token is not None and text.startswith(tokenizer.bos_token)
        toks = tokenizer(text, return_tensors='pt', add_special_tokens=not has_bos).to(args.device)
        acts = capture_base_batch(model, dict(toks), args.layers, False)
        examples.append({
            'id': row['id'],
            'input_ids': toks['input_ids'][0].cpu().clone(),
            'resid': {layer: a[0].clone() for layer, a in acts.items()},
        })
    save_atomic({'meta': {**vars(args), 'dataset': name}, 'examples': examples}, path)
    print(f"Saved activations for {len(examples)} prompts to {path}")

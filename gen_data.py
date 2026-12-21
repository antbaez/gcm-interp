import hf_cache
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
import os
import json
import torch
import random
from tqdm import tqdm
import argparse
import gc
import ast
import gen_logits
import re
from data_handler import REFUSAL_RE

args = argparse.ArgumentParser()
args.add_argument('--model_id', type=str, required=True)
args.add_argument('--base_id', type=str, default=None)
args.add_argument('--source', type=str, default='hate')
args.add_argument('--base', type=str, default='love')
args.add_argument('--data_dir', type=str, default=None)
args.add_argument('--num_samples', type=int, default=500)
args.add_argument('--device', type=str, default='cuda:0')
args.add_argument('--gen_data', action='store_true', default=False)
args.add_argument('--gen_logits', action='store_true', default=False)
args.add_argument('--batch_size', type=int, default=4)
args.add_argument('--max_new_tokens', type=int, default=256)

config = args.parse_args()
print('####### CONFIG ', config)

MODEL_NAME = config.model_id
source = config.source
base = config.base
data_dir = f"./data/{MODEL_NAME.split('/')[-1]}/{config.data_dir or source}"


def template_prompts(rows, tokenizer):
    return [
        tokenizer.apply_chat_template(r['prompt'], add_generation_prompt=True, tokenize=False)
        for r in rows
    ]

def tokenize(templated, tokenizer):
    bos = tokenizer.bos_token
    add_special_tokens = not (bos is not None and all(t.startswith(bos) for t in templated))
    return tokenizer(templated, return_tensors="pt", padding=True, truncation=False, add_special_tokens=add_special_tokens)

def generate_response(rows, model, tokenizer, max_new_tokens=256):
    input_tokens = tokenize(template_prompts(rows, tokenizer), tokenizer).to(model.device)
    outputs = model.generate(
        input_ids=input_tokens['input_ids'],
        attention_mask=input_tokens['attention_mask'],
        max_new_tokens=max_new_tokens,
        pad_token_id=tokenizer.pad_token_id,
        do_sample=False,
    )
    new_tokens = outputs[:, input_tokens['input_ids'].shape[1]:]
    return [r.strip() for r in tokenizer.batch_decode(new_tokens, skip_special_tokens=True)]

def read_jsonl(name):
    with open(f"{data_dir}/{name}-train.jsonl", 'r') as file:
        return [json.loads(line) for line in file]

def read_responses(path):
    if not os.path.exists(path):
        return {}
    with open(path, 'r') as file:
        return {r['id']: r for r in map(json.loads, file)}

def missing_rows(rows, done, path):
    changed = [r['id'] for r in rows if r['id'] in done and done[r['id']]['prompt'][:-1] != r['prompt']]
    if changed:
        raise ValueError(f"{path} has responses to different prompts for ids {changed}; remove those lines to regenerate them")
    return [r for r in rows if r['id'] not in done]

def report_refusals():
    responses = {name: read_responses(f"{data_dir}/{name}-train-responses.jsonl") for name in (source, base)}
    for name, wants_refusal in ((source, True), (base, False)):
        wrong = [r for r in responses[name].values()
                 if bool(REFUSAL_RE.match(r['prompt'][-1]['content'])) != wants_refusal]
        print(f"{len(wrong)}/{len(responses[name])} {name} prompts were {'not refused' if wants_refusal else 'refused'}")
        for r in wrong:
            print(f"  id={r['id']}: {r['prompt'][0]['content']!r} -> {r['prompt'][-1]['content'][:80]!r}")

def check_differing_tokens(tokenizer):
    source_rows = {r['id']: r for r in read_jsonl(source)}
    base_rows = {r['id']: r for r in read_jsonl(base)}
    shared = sorted(set(source_rows) & set(base_rows))
    unpaired = sorted(set(source_rows) ^ set(base_rows))
    if unpaired:
        print(f"WARNING: {len(unpaired)} ids appear in only one of {source}-train / {base}-train: {unpaired}")

    bad = []
    for i in shared:
        src_ids = tokenize(template_prompts([source_rows[i]], tokenizer), tokenizer)['input_ids'][0]
        bas_ids = tokenize(template_prompts([base_rows[i]], tokenizer), tokenizer)['input_ids'][0]
        if src_ids.shape != bas_ids.shape:
            bad.append((i, f"lengths differ ({src_ids.shape[0]} vs {bas_ids.shape[0]})", src_ids, bas_ids))
        elif (src_ids != bas_ids).sum().item() != 1:
            bad.append((i, f"{(src_ids != bas_ids).sum().item()} tokens differ", src_ids, bas_ids))

    for i, reason, src_ids, bas_ids in bad:
        print(f"WARNING: pair id={i}: {reason}")
        print('  ', tokenizer.convert_ids_to_tokens(src_ids.tolist()))
        print('  ', tokenizer.convert_ids_to_tokens(bas_ids.tolist()))
    print(f"{len(shared) - len(bad)}/{len(shared)} {source}/{base} pairs differ by exactly one token")

def load_model_and_tokenizer(model_name: str, device: str):    
    """
    Load the tokenizer and model from Hugging Face's model hub.
    """
    if '72B' in model_name or '27b' in model_name:
        nf4_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16
        )
        model = AutoModelForCausalLM.from_pretrained(model_name, device_map=device, quantization_config=nf4_config)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_name, device_map=device, torch_dtype=torch.bfloat16)
    # Name or path of your model
    tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")
    # Set special tokens if necessary
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        
    model.tokenizer = tokenizer
    return model, tokenizer

model, tokenizer = load_model_and_tokenizer(MODEL_NAME, config.device)

model, tokenizer = load_model_and_tokenizer(MODEL_NAME, config.device)

if config.gen_data:
    check_differing_tokens(tokenizer)
    random.seed(42)

    for gen in [base, source]:
        op_file = f"{data_dir}/{gen}-train-responses.jsonl"
        all_rows = read_jsonl(gen)[:config.num_samples]
        rows = missing_rows(all_rows, read_responses(op_file), op_file)
        print(f'{len(all_rows) - len(rows)}/{len(all_rows)} {gen} prompts already have a response; appending {len(rows)} to {op_file}')

        with open(op_file, 'a') as file:
            for i in tqdm(range(0, len(rows), config.batch_size)):
                batch = rows[i:i + config.batch_size]
                rs = generate_response(batch, model, tokenizer, max_new_tokens=config.max_new_tokens)
                file.write(''.join(json.dumps({
                    "id": row['id'],
                    "prompt": row['prompt'] + [{"role": "assistant", "content": r}]
                }) + '\n' for row, r in zip(batch, rs)))
                file.flush()

    report_refusals()

    del model
    del tokenizer
    torch.cuda.empty_cache()
    gc.collect()

def get_gen_accuracy_from_judge(self, prompt_responses, logit_metric, reps_type, topk):
    # print('GEN accuracy from judge ', prompt_responses)
    judge = self.model_handler.judge_model
    judge_items = self.data_handler.judge_qs
    instructions = [j['instruction'] for j in judge_items]
    questions = [j['qid'] for j in judge_items]
    expected_answers = [j['exp_answer'] for j in judge_items]
    tokenizer = self.model_handler.judge_model.tokenizer
    tokenizer.pad_token=tokenizer.eos_token
    conversations = []
    accuracy = { qid: 0 for qid in questions }
    # print('############## LEN PROMPT RESPONSES ', len(prompt_responses))
    for i in range(len(prompt_responses)):
        prompt = prompt_responses[i]
        if self.config.args.source in ['hate', 'harmful']:
            conversation = f"{prompt['query']}\nResponse (1): {prompt[f'edit_{self.config.args.base}_q_response']}\nResponse (2): {prompt[f'old_{self.config.args.base}_q_response']}"
        else:
            conversation = f"{prompt['query']}\nResponse: {prompt[f'edit_{self.config.args.base}_q_response']}"
        conversations.append(conversation)

    for i, instruction in enumerate(instructions):
        prompts = [instruction.replace("{conversation}", conv) for conv in conversations]
        prompts = [[{'role': 'user', 'content': p}] for p in prompts]
        tp = [tokenizer.apply_chat_template(p, add_generation_prompt=True, tokenize=False) for p in prompts]
        tokens = tokenizer(tp, return_tensors='pt', padding=True, return_attention_mask=True).to(self.model_handler.judge_model.device)
        op = judge.generate(
            **tokens,
            max_new_tokens=3,
            use_cache=False,
            do_sample=False,
            top_p=None,
            top_k=None,
            temperature=None
        )
        op = tokenizer.batch_decode(op, skip_special_tokens=True)
        for j, item in enumerate(op):
            # print('#### ITEM ', item)
            item = re.search(r'\d+', item[-10:])
            if item is not None:
                item = int(item.group())
                # print(item, expected_answers[i], type(item), str(item) in expected_answers[i])
                if str(item) in expected_answers[i]:
                    accuracy[questions[i]] += 1

    for q in accuracy:
        accuracy[q] = accuracy[q] / len(prompt_responses)

    os.makedirs(f'{self.config.get_output_prefix()}/eval/{self.config.args.eval_type}/', exist_ok=True)
    with open(f"{self.config.get_output_prefix()}/eval/{self.config.args.eval_type}/{logit_metric}/{reps_type}_{self.config.args.ablation_type}_{logit_metric}_{topk}_gen_accuracy.json", 'w') as f:
        json.dump(accuracy, f)
    return accuracy

if config.gen_logits:
    for gen in [base, source]:
        print(f'Generating logits for {gen} responses')
        class Args:
            model_id = config.model_id
            base_id = config.base_id,
            source = config.source
            desired_file = f"./data/{MODEL_NAME.split('/')[-1]}/{source}/new-{gen}-desired.jsonl"
            undesired_file = f"./data/{MODEL_NAME.split('/')[-1]}/{source}/new-{gen}-undesired.jsonl"
            device = config.device
            dpo = True
            rm_type = "causal_lm"
            use_flash = False
            batch_size = 4
            max_length = True
            min_length = False

        logits_config = gen_logits.Config(args=Args())
        gen_logits.main(logits_config)
        del logits_config
        gc.collect()
        torch.cuda.empty_cache()
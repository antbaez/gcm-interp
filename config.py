from ast import parse
import torch
import os
import random
import datetime
import time
import argparse
import sys
import yaml
from dataclasses import dataclass
import json
from paths import DEFAULT_TOPK_VALS, DEFAULT_N_VALS, DEFAULT_SEED, number, data_path, output_prefix, add_selection_args, selection_kwargs

class Config:
    def __init__(self):
        self.args = self.parse_arguments()

        self.args.data_path = data_path(self.args.model_id, self.args.source, self.args.data_dir)

        #ISHA: Add a condition here for jailbreak
        if self.args.patch_algo == None:
            self.args.patch_algo = 'atp'
        self.setup_environment(seed=self.args.seed)

    def parse_arguments(self):
        parser = argparse.ArgumentParser(description='Patching')
        parser.add_argument('-d', '--device', type=str, default='cuda:1', required=True, help='Device to run the model on')
        parser.add_argument('-model_id', '--model_id', type=str, required=True, help='Model ID for the model')
        parser.add_argument('-batch_size', '--batch_size', type=int, default=8, required=True, help='Batch size for patching')
        parser.add_argument('--batch_start', '-batch-start', type=int, default=0, help='Batch start idx')
        parser.add_argument('--N', '-N', type=int, default=10, help='Ablation Strength')
        parser.add_argument('-skip_existing', '--skip_existing', action='store_true', help='Skip existing patches')
        parser.add_argument('-vllm', '--vllm', action='store_true', help='Use vllm for inference')
        parser.add_argument('-aidevi', '--aidevi', action='store_true', help='AIDEVI nnsight remote')
        parser.add_argument('-seed', '--seed', type=int, default=DEFAULT_SEED, help='Random seed for reproducibility')
        parser.add_argument('-eval_extant', '--eval_extant', action='store_true', help='Evaluate on extant dataset')
        parser.add_argument('-ablation', '--ablation', type=str, default='steer', help='Apply steering ablation')
        # One or more of the following operations are possible:
        # ISHA: Use one of patch_model or eval_model
        parser.add_argument('-patch_model', '--patch_model', action='store_true', help='Patch the model')
        parser.add_argument('-eval_model', '--eval_model', action='store_true', help='Evaluate the model')
        parser.add_argument('-eval_test', '--eval_test', action='store_true', help='Evaluate the model on test set')
        # parser.add_argument('-eval_train', '--eval_train', action='store_true', help='Evaluate the model on train set')
        parser.add_argument('-eval_test_dataset', '--eval_test_dataset', type=str, help='Path to the test dataset for evaluation')
        parser.add_argument('--steering', action='store_true', help='Steering Eval mode')
        parser.add_argument('--pyreft', action='store_true', help='Use PyReFT Eval Mode')
        parser.add_argument('-attribution', '--attribution', action='store_true', help='get attn head attributions')
        parser.add_argument('-prompting', '--prompting', action='store_true', help='Use prompting eval mode')
        parser.add_argument('-get_head_reps_for_amir', '--get_head_reps_for_amir', action='store_true', help='Get head representations for Amir')
        parser.add_argument('-judge_answer_match', '--judge_answer_match', action='store_true', help='Judge answer match for eval')
        parser.add_argument('--topk_vals', nargs='+', type=number, default=DEFAULT_TOPK_VALS, help='Top-k head fractions, in order (patching CSVs, steering and ReFT)')
        parser.add_argument('--n_vals', nargs='+', type=int, default=DEFAULT_N_VALS, help='Steering factors N to generate with (steering and ReFT)')
        parser.add_argument('-max_new_tokens', '--max_new_tokens', type=int, default=256, help='Max new tokens to generate during eval')
        parser.add_argument('--capture_acts', action='store_true', help='With --pyreft: load the trained ReFT weights, rerun the steered generation and save its activations to eval/acts/; no training, text outputs or judging')
        parser.add_argument('--capture_layers', nargs='+', type=int, default=None, help='Layers whose residual stream (after the layer, post-intervention) --capture_acts stores; default: the intervened layers')
        parser.add_argument('--capture_prompt_only', action='store_true', help='With --capture_acts and --capture_layers: one forward pass over the prompts instead of generation; also saves the unsteered activations once per task to <task>/baseline/')
        parser.add_argument('--eval_split', choices=['test', 'valid'], default='test', help='With --capture_prompt_only: which <base>-<split>.jsonl prompts to run; valid adds _valid to the activation file names')
        parser.add_argument('--feature_dirs', action='store_true', help='With --pyreft: only save the unedited difference-in-means direction (source vs base train prompts) and the eval prompts\' activations at --local_layer to <task>/baseline/; no training or generation')

        # required for patch model
        # ISHA: Use acp
        parser.add_argument('-patch_algo', '--patch_algo', type=str, help='acp/atp? acp for activation patching, atp for attribution patching')
        parser.add_argument('-source', '--source', type=str, help='Patch from source')
        parser.add_argument('-base', '--base', type=str, help='Patch to base')
        add_selection_args(parser)
        parser.add_argument('--single_token', action='store_true', help='Single-token (e.g. Yes/No) responses: score only the answer token in patching, and evaluate ReFT by answer probabilities instead of generation')
        parser.add_argument('-data_dir', '--data_dir', type=str, default=None, help='Data subdirectory under ./data/<model>/ (defaults to the task folder for --source)')
        
        # required for eval model
        parser.add_argument('-judge_id', '--judge_id', type=str, help='Model ID for the judge model')
        parser.add_argument('-consistent_ablate', '--consistent_ablate', action='store_true', help='Consistently ablate tokens')

        args = parser.parse_args()
        if not (args.patch_model or args.eval_model):
            parser.error("At least one of -patch_model, -eval_model is required")
        if args.patch_model or args.eval_model:
            if not args.patch_algo:
                parser.error("-patch_algo argument is required when --patch_model is set")
            if not args.source:
                parser.error("-source argument is required when --patch_model is set")
            if not args.base:
                parser.error("-base argument is required when --patch_model is set")

        if args.component != 'heads':
            if args.patch_algo != 'random':
                parser.error(f"--component {args.component} is only supported with --patch_algo random")
            if args.eval_model and not args.pyreft:
                parser.error(f"--component {args.component} is only supported for --patch_model and --eval_model --pyreft")
        if args.scope == 'local' and args.patch_algo not in ('random', 'atp', 'atp-zero', 'acp'):
            parser.error(f"--scope local is not supported with --patch_algo {args.patch_algo}")
        if args.single_token and args.eval_model and not args.pyreft:
            parser.error("--single_token is only supported for --patch_model and --eval_model --pyreft")
        if args.scope == 'local' and args.eval_model and not args.pyreft:
            parser.error("--scope local is only supported for --patch_model and --eval_model --pyreft")

        if args.capture_acts and not (args.eval_model and args.pyreft):
            parser.error("--capture_acts requires --eval_model --pyreft")
        if args.capture_prompt_only and not (args.capture_acts and args.capture_layers):
            parser.error("--capture_prompt_only requires --capture_acts and --capture_layers")
        if args.eval_split != 'test' and not args.capture_prompt_only:
            parser.error("--eval_split valid is only supported with --capture_prompt_only")
        if args.feature_dirs and not (args.eval_model and args.pyreft):
            parser.error("--feature_dirs requires --eval_model --pyreft")
        if args.capture_acts and args.component != 'resid':
            parser.error("--capture_acts supports only --component resid (the intervention edits the residual stream after the layer)")

        if args.eval_model:
            if not args.judge_id and not args.pyreft:
                parser.error("--judge_id argument is required when --eval_model is set")
            if not args.eval_test_dataset:
                args.eval_test = True

        return args

    def save_to_yaml(self, file_path, args):
        args_dict = vars(args)
        with open(file_path, 'w') as yaml_file:
            yaml.dump(args_dict, yaml_file, default_flow_style=False)
            
    def setup_environment(self, seed=42):
        random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

        os.makedirs(f'{self.set_output_prefix()}', exist_ok=True)
        self.save_to_yaml(f"{self.output_prefix}/config.yml", self.args)
        print(f'Saved config to file {self.get_output_prefix()}/config.yml')

    def get_output_prefix(self):
        return self.output_prefix

    def get_scores_prefix(self):
        selection = {**selection_kwargs(self.args), 'scope': 'global'}
        return output_prefix(self.args.model_id, self.args.source, self.args.base, self.args.patch_algo, self.args.seed, **selection)
    
    def set_output_prefix(self):
        if self.args.patch_model or self.args.eval_model:
            self.output_prefix = output_prefix(self.args.model_id, self.args.source, self.args.base, self.args.patch_algo, self.args.seed, **selection_kwargs(self.args))
        print("op prefix ", self.output_prefix)
        return self.output_prefix
    
    def update_config(self, key, value):
        setattr(self.args, key, value)
        self.save_to_yaml(f"{self.output_prefix}/config.yml", self.args)

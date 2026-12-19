# gcm-interp

Research code for finding the attention heads that drive a behaviour in an instruction-tuned LLM, then steering the model by intervening on just those heads. There are three behaviour-shift "tasks", each written `from_<source>_to_<base>`:

| task dir                   | paper label         |
|----------------------------|---------------------|
| `from_harmful_to_harmless` | Refusal induction   |
| `from_hate_to_love`        | Sycophancy reduction|
| `from_verse_to_prose`      | (style transfer)    |

Supported models are matched by substring in `model_handler.py`: SOLAR-10.7B-Instruct, Qwen1.5-14B-Chat, OLMo-2-1124-13B-DPO, Llama-2-7b-chat and meta-llama/*. Each model needs an assistant-turn `marker` there, which is used to find where the response starts.

## Pipeline overview

```
gen_data.py / gen_logits.py      ->  ./data/<model>/logits/<task>/*.jsonl   (not in repo)
run.py --patch_model             ->  normalized-results/<model>/[<experiment>/]<task>/<algo>/heads/heads_<i>.pt  (or <algo>/heads.json for probes)
                                     + .../eval_test/<metric>_<reps>_<topk>.csv  (top-k heads; random: sampling only, no scoring)
run.py --eval_model --steering   ->  .../eval_test/<metric>_<reps>_<topk>.csv  + <N>_<reps>_<ablation>_topk_<k>_gen.{txt,json}
run.py --eval_model --pyreft     ->  .../eval/<N>_<reps>_pyreft_topk_<k>_gen.{txt,json}
judging (vLLM, normalized-results/*.py; or gen_judgements.py / judge.py)
analysis + plots (top-level *.py scripts)
```

### 1. Data (`gen_data.py`)
Data lives in `./data/<model>/<task_dir>/` (`task_dir` comes from `DATA_DIRS` in `config.py`, e.g. `harmful` for harmful/harmless, or `--data_dir`). Inputs are prompt-only, minimal-pair files `{source,base}-train.jsonl` (`{"id", "prompt": [user turn]}`, paired by `id`, one-token difference) plus `{base}-test.jsonl` / `{base}-valid.jsonl`.
`gen_data.py --gen_data` (`run_gen_data.sh` on SLURM) checks the one-token pairing and greedily generates the model's own response to every train prompt, writing `{name}-train-responses.jsonl`.
`DataHandler.pair_responses` then builds, by `id`: `base_desired` = base q + base response, `base_undesired` = base q + source response, `source_desired`/`source_undesired` likewise. For `source=harmful` it keeps only pairs where the harmful response is a refusal and the harmless one is not (`REFUSAL_RE`; 76/100 for Llama-3.1-8B).
`gen_single_data.py` builds the single-token variant `./data/<model>/harmful-single/` (`--source harmful-single --base harmless-single`, task `from_harmful-single_to_harmless-single`): every request is wrapped in one Yes/No template (pairs keep their one-token difference) and the `*-train-responses.jsonl` are teacher-forced, harmful → "No" and harmless → "Yes" (both single tokens). All 100 pairs are used; the refusal filter only applies to `source=harmful`.
`mmlu.csv`, `judge-qs.jsonl` and `prompting.jsonl` are loaded only for `--eval_extant`, `--judge_id` and `--prompting` respectively. **`./data/` is not checked in.** `gen_logits.py` and the `--gen_logits` branch belong to the old `logits/*-all.jsonl` layout.

### 2. Central entry point: `run.py`
- `config.py` (`Config`): argparse. It derives `data_path` from `--source`, sets `output_prefix = ./normalized-results/<model>/[<experiment>/]from_<source>_to_<base>/<algo dir>/` and dumps the arguments to `config.yml` there.
- `model_handler.py` (`ModelHandler`): loads the tokenizer (left padding, pad=eos) and the model. By default this is an **nnsight `LanguageModel`** in 4-bit NF4. With `--pyreft` it is a plain HF `AutoModelForCausalLM` in 4-bit. `--vllm` and `--aidevi` load nnsight VLLM and remote models. It also exposes `num_heads`, `dim` (head dim), `marker` and `alignment_tokens`.
- `data_handler.py` (`DataHandler`): applies the chat template to every split, then tokenizes everything with padding and truncation to a shared `max_len`. It computes response-start positions by searching for the marker tokens, builds the PyReFT training set (`pyreft_prompts`: base question + source-desired answer) and truncates the data to `LEN`, which is 50 for patching and 100 for eval. `align_toks` shifts source sequences so their assistant markers line up with the base sequences.
- `batch_handler.py` (`BatchHandler`): holds `[start:stop]` slices of every tensor in `DataHandler`. `update()` moves forward by `batch_size`.

#### `--patch_model` (head scoring) — `experiment.py`, `patching.py`, `patching_utils.py`, `probes.py`
In this code a "head" is a `dim`-wide slice of `self_attn.o_proj.output`.
- `acp` (activation patching): for every (layer, head), patch the source activations into the base run and record the change in response log-likelihood. The batch size is up to 64.
- `atp` (attribution patching): the gradient of `logp(undesired) - logp(desired)` with respect to the o_proj outputs, multiplied by `(source - base)` activations. The batch size is 1.
- `atp-zero`: the same as `atp`, but with a zero source.
- `probes`: one linear probe per head that separates desired from undesired last-token activations. Output is written to `heads.json`.
- `random`: there is no scoring step. `run.py` only loads the HF model config and samples units into the top-k CSVs (`save_random_topk_csvs`); the model is not loaded unless `--eval_model` is also set.

#### Components and scope (`--component`, `--scope`, `--local_layer`)
- `--component heads` (default) selects attention heads (32 per layer); `mlp` selects single MLP hidden neurons, i.e. the input of `down_proj` (14336 per layer); `resid` selects single residual-stream dims at the layer output (4096 per layer). `mlp`/`resid` work only with `--patch_algo random` and `--pyreft`.
- `--scope global` (default) takes `int(k * units per layer * layers)` units over all layers; `--scope local` takes `max(1, int(k * units per layer))` units in `--local_layer` (default 11, 0-indexed). Counts are `paths.num_selected`. Local atp/acp heads are picked from the global run's score files (`config.get_scores_prefix()`), so run global patching first.
- The algo dir is always `<algo>-<component>-<scope>` with `-seed<S>` for random, where scope is `global` or `local<L>`: `atp-heads-global`, `random-heads-global-seed42`, `random-mlp-local11-seed43` (`paths.algo_dir`, `paths.METHOD_RE`).
- `--experiment` adds a level above the task: `normalized-results/<model>/<experiment>/<task>/<algo dir>/`. The sbatch scripts set it to the yaml file name (a yaml `experiment:` key overrides it), so every yaml has its own results tree, e.g. `Llama-3.1-8B-Instruct/pyreft-random-sweep/from_harmful_to_harmless/random-mlp-local11-seed43/`. Without `--experiment` (plain `python run.py ...`) there is no extra level. Local atp reads the global scores from the same experiment.
- CSVs stay `layer, neuron`; `neuron` is the head index for `heads` and the dim index for `mlp`/`resid`.

#### Single-token mode (`--single_token`, yaml `single_token: true`)
- For datasets whose responses are one token (e.g. `harmful-single`). `DataHandler.single_answers` holds the source/base answer and token id; every row must share them.
- Patching scores only the answer token, `log p(answer)` at the answer position (`PatchingUtils.response_log_likelihood`), instead of summing all response tokens.
- ReFT trains as usual but is evaluated with one forward pass instead of generation: `P(source answer)` and `P(base answer)` at the answer position, unsteered and steered, per test prompt. Each (N, top-k) writes `eval/<N>_<reps>_pyreft_topk_<k>_single.json` (per-prompt probs and `delta_p_<answer>` = steered − unsteered, plus a summary with `mean_delta_p_No` etc. and `frac_steered_top_not_answer`), and `eval/single_summary.csv` collects the summaries. The score is the probability change; there is no LLM judging (`run_judging.py` skips `single_token` yamls).
- Not supported with `--steering`. `pyreft-random-sweep.yaml` includes single-token runs (`single_token: [false, true]`).

#### `--eval_model` (all in `eval/eval_runner.py`)
- `--steering` → `run_eval`. `load_logits` (`eval/logits_handler.py`) loads the per-head scores from `runs/<model>/<task>/<algo>/heads/heads_*.pt`, or from a cached `.../eval/numerator_1_heads.pt`. The top-k fraction of heads for k in {0.01..0.1, 0.5, 1} is saved as CSVs. Steering vectors are `mean(source_qs o_proj out) - mean(base_qs o_proj out)`, kept per position (`eval/activations.py`). Generation adds `N * vector` to the selected head slices for N = 1..10 (`eval/generation.py`).
- `--pyreft` → `run_eval_pyreft` (`eval/pyreft_utils.py`). For each top-k CSV it trains a rank-1 `SteeringLoreftIntervention` on every selected head (pyvene component `head_attention_value_output`). For `mlp`/`resid` it trains one rank-1 `MaskedSteeringLoreftIntervention` per layer that has selected dims, acting only on those coordinates (pyvene component `model.layers[L].mlp.down_proj.input` or `block_output`, unit `pos`). For N ≥ 1 the edit is unit-normalised and scaled by `S = N` (`h + N·unit(Rᵀ(Wh + b − Rh))`); with rank 1 this is `h ± N·r`, so W and b only set the sign and get no gradient. **N = 0 means no normalisation**, not no intervention: plain LoReFT `h + Rᵀ(Wh + b − Rh)`. N = 0 is trained separately with `reft_train(S=0)`, so a top-k whose `n_vals` include 0 trains two interventions (normalised for N ≥ 1, then unnormalised for N = 0); gen files are `0_<reps>_pyreft_topk_<k>_gen.*`. The model is reloaded before each training run. It reads the top-k CSVs that `--patch_model` writes to `normalized-results/.../<algo>/eval_test/` (`topk_csv_path`), so steering does not need to run first.
- `--pyreft --capture_acts` → `run_capture_pyreft` (`--component resid` only): no training, gen/judge files: loads `eval/reft_topk_<k>_{raw,norm}.pt` (`load_reft_weights`), reruns the same greedy steered generation (single-token: one forward pass) and saves `eval/acts/<N>_<reps>_pyreft_topk_<k>_acts.pt`. Each example holds `input_ids` (prompt + response, padding and post-EOS removed; the last generated token is never run, so the activations are one row shorter for generations) and, in bf16, `resid_post[L]` = residual stream after layer L as the model used it (`--capture_layers`, default the intervened layers) plus `resid_pre[L]` = the same before the intervention for intervened layers (global module hooks, which pyvene does not strip and which run before its in-place edit). Per batch it applies the loaded intervention to `resid_pre` at the prompt positions and checks it matches `resid_post` (error if not close; exactness recorded in `meta["check"]`), and that generated tokens are unedited. It prints how many regenerated responses match the saved `gen.json`. On SLURM: `capture_acts: true` in a yaml (`pyreft-random-sweep-acts.yaml`, `experiment: pyreft-random-sweep`) and `sbatch run_pyreft.sh <yaml>`; `paths.py missing-acts` skips done runs and runs with no weights.
- `--attribution` (attention-pattern plots), `--prompting` (prompt-only baseline), `--eval_extant` (MMLU accuracy under steering) and `--eval_test_dataset` (transfer to held-out datasets) are the other modes. `run_eval_mean` and `get_head_representations` exist but nothing calls them.

The output file naming `<N>_<reps_type>_<ablation>_topk_<k>_gen.json` (reps_type is `targeted` or `random`) is what all the downstream analysis scripts parse.

### 3. Judging
- `eval_runner.call_judge` with `eval/evaluation.py` runs an in-process HF judge (`--judge_id`, which is required by argparse). Most call sites are commented out.
- `run_judging.py <yaml...>` (`sbatch run_judging.sh pyreft-atp.yaml pyreft-random.yaml`) runs the vLLM judge pipeline below in one go for the gen files of the given configs, using the `judge_*` keys in the yamls (`judge_venv` must have vllm; `judge_topk_vals` / `judge_n_vals` restrict judging to a subset of `topk_vals` / `n_vals`, null = all). Resumable rating caches (`ratings_<mode>.jsonl`, keyed by prompt hash) and `accuracy_summary_all.csv` are shared in `normalized-results/judging/<model>/<task>/`; per-run files go to `.../<task>/<experiment>/<algo dir>/`; a judging job filtered to one run appends its new ratings to that run's own `ratings_<mode>.jsonl` (every job reads all caches under the task, so parallel jobs never write the same cache file, and summaries are written atomically); `python run_judging.py <yaml> --rebuild_summary` rebuilds `accuracy_summary_all.csv` without a GPU; rows carry an `EXPERIMENT` column (the yaml name). Accuracies go to `normalized-results/new-accuracies/<model>/<experiment>/<task>/<algo dir>/<sub dir>/` with the same names and scoring as `new-accuracies.py`. Rerunning only judges new prompts.
- `normalized-results/`: the vLLM batch path. `one-giant-eval-file.py` builds a merged CSV, `gen-judge-qs-dataframe.py` / `gen-relevance-fluency-dataframe.py` build the prompt tables, `breakup.py` chunks them and `evaluator.py` runs vLLM. `new-accuracies.py` aggregates the results. See `steps-for-vllm-judge.txt`. Run these from inside `normalized-results/`, because they read and write CSVs in the current directory. This is the default judge for **both** steering (`eval_test/*_{steer,mean}_*`) and ReFT (`eval/*_pyreft_*`) outputs. ReFT rows carry `STEERING_METHOD=pyreft` and `SUB_DIR=eval`, so their accuracies land in `new-accuracies/<model>/<task>/<algo>/eval/`.
- `gen_judgements.py` and `judge.py` are older standalone judge scripts (gen, relevance, fluency).

### 4. Analysis and plots (standalone, mostly hard-coded paths)
All of these are in `analysis/`: `get-best-method.py`, `get-average-values-table.py`, `global-stats.py` / `task-wise-stats.py` (Wilcoxon + BH-FDR), `faithfulness.py`, `mmlu+acc-top.py`, `logits-eval.py`/`.ipynb`, `sample.py`; `count-files.sh` and `test-pattern.sh` count the generated files. Plot scripts are in `plotting/` (`plots*.py`, `transfer-plots.py`, `mmlu_plots.py`). Run both from the repo root, since most use paths relative to the working directory. `test-script.py` and `test-pyreft-delete-this.sh` are scratch files.

## Running

- Environment: `~/orcd/pool/envs/gcm` (Python 3.10, pyreft 0.1.0, pyvene 0.1.8). `setup.sh` is the original authors' bootstrap script, which uses conda and patched copies of pyreft/pyvene.
- `hf_cache.py` is imported first by the entry points. It loads `.env` (gitignored; needs `HF_TOKEN`) and defaults `HF_HOME` to `~/orcd/pool/.cache/huggingface`.
- Typical steering run:
  `python run.py -d cuda:0 --model_id <hf id> --batch_size 1 --patch_algo atp --source harmful --base harmless --judge_id <id> --eval_model --eval_test --steering`
  (patching first: replace the eval flags with `--patch_model`.)
- ReFT on SLURM (`mit_preemptable` H100, `--requeue`): `sbatch run_patching.sh pyreft-atp.yaml` (scores heads and writes the top-k CSVs; for random yamls it only samples units), then `sbatch run_pyreft.sh pyreft-atp.yaml` / `pyreft-random.yaml`. The `component`, `scope` and `local_layer` yaml keys select the units; `pyreft-atp.yaml` and `pyreft-random.yaml` are the original heads/global long-form runs. `source`/`base`/`single_token` (paired by position), `component` and `scope` may also be lists: the sbatch scripts then submit one job per dataset × component × scope × seed (`python paths.py combos <yaml>` lists them; `paths.config_runs` expands them, also for `run_judging.py`). `pyreft-random-sweep.yaml` runs random heads/mlp/resid × global/local × long-form/single-token × 5 seeds with N = 0 and 1 (60 jobs). `bash submit_all.sh <yaml>` submits the whole chain at once: per run a patching job, a ReFT job with `--dependency=afterok` on it and, for long-form runs, a judging job with `afterany` on that ReFT job (`run_judging.py --seed/--component/--scope/--source`, set from the exported env by `run_judging.sh`); it skips stages whose outputs exist (`python paths.py plan <yaml>`). `run_pyreft.sh` exits if the CSVs are missing. Logs go to `logs/out/<job>-<id>.out` and `logs/err/<job>-<id>.err` (gitignored; `mkdir -p logs/out logs/err` before the first submit). A requeued ReFT job skips finished top-k values; a requeued patching job starts over.
- `--batch_size` is required, but `run.py` overrides it for every mode.

## Conventions and gotchas
- There are two output roots. `normalized-results/` is where `run.py` writes. `runs/` is where `load_logits` and the PyReFT/attribution/test-data modes read per-head scores and top-k CSVs. These have to be synced by hand.
- `paths.py` (no torch) is the single place for path and naming rules: `DATA_DIRS`, `output_prefix`, `score_metric` (`numerator_1`/`random`/`probes`), `reps_type` (`targeted`/`random`), `topk_csv_name`, and the default top-k/N lists. `python paths.py missing-topk ...` is what the sbatch scripts use to check the top-k CSVs. The top-k fractions and N values come from `topk_vals` / `n_vals` in the yamls (`--topk_vals` / `--n_vals` in `run.py`); keep the top-k order, since random head sampling and ReFT initialisation draw from the seeded RNG in that order.
- Most stages skip work when their output file already exists, so delete the outputs to force a rerun.
- Don't add explanatory comments alongside code edits in this repo.
- Always make code changes with the Edit tool (or Write for new files), never with shell or Python scripts (`sed`, heredocs, `python -c` rewrites), so every change shows up as a diff in the CLI.
- Known and suspected bugs in the `run.py` → ReFT path are tracked in `BUGS.md`.

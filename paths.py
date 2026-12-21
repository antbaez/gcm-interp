import os
import re
import sys
import argparse

RESULTS_ROOT = "normalized-results"

DATA_DIRS = {
    'harmful': 'harmful', 'harmless': 'harmful',
    'verse': 'verse', 'prose': 'verse',
    'sycophancy': 'sycophancy', 'non-sycophantic': 'sycophancy',
    'harmful-single': 'harmful-single', 'harmless-single': 'harmful-single',
}

DEFAULT_TOPK_VALS = [0.03, 0.05, 0.01, 0.02, 0.04, 0.06, 0.07, 0.08, 0.09, 0.1, 0.5, 1]
DEFAULT_N_VALS = list(range(1, 11))
DEFAULT_SEED = 42
COMPONENTS = ('heads', 'mlp', 'resid')
SCOPES = ('global', 'local')
DEFAULT_COMPONENT = 'heads'
DEFAULT_SCOPE = 'global'
DEFAULT_LOCAL_LAYER = 11
METHOD_RE = re.compile(r"(?P<algo>acp|atp|atp-zero|probes|random)-(?P<component>heads|mlp|resid)-(?P<scope>global|local\d+)(?:-seed(?P<seed>\d+))?")


def number(s):
    v = float(s)
    return int(v) if v.is_integer() else v


def model_name(model_id):
    return model_id.split('/')[-1]


def task_name(source, base):
    return f"from_{source}_to_{base}"


def task_dir(model_id, source, base):
    return f"{model_name(model_id)}/{task_name(source, base)}"


def data_path(model_id, source, data_dir=None, root="./data"):
    return f"{root}/{model_name(model_id)}/{data_dir or DATA_DIRS.get(source, source)}"


def scope_name(scope=DEFAULT_SCOPE, local_layer=DEFAULT_LOCAL_LAYER):
    return f"local{local_layer}" if scope == 'local' else 'global'


def algo_dir(patch_algo, seed=DEFAULT_SEED, component=DEFAULT_COMPONENT, scope=DEFAULT_SCOPE, local_layer=DEFAULT_LOCAL_LAYER):
    name = f"{patch_algo}-{component}-{scope_name(scope, local_layer)}"
    return f"{name}-seed{seed}" if patch_algo == 'random' else name


def experiment_name(config_path):
    name = os.path.basename(str(config_path))
    for ext in ('.yaml', '.yml'):
        if name.endswith(ext):
            return name[:-len(ext)]
    return name


def output_prefix(model_id, source, base, patch_algo, seed=DEFAULT_SEED, root=f"./{RESULTS_ROOT}",
                  component=DEFAULT_COMPONENT, scope=DEFAULT_SCOPE, local_layer=DEFAULT_LOCAL_LAYER, experiment=None):
    exp = f"{experiment}/" if experiment else ""
    return f"{root}/{model_name(model_id)}/{exp}{task_name(source, base)}/{algo_dir(patch_algo, seed, component, scope, local_layer)}/"


def num_selected(topk, units_per_layer, num_layers, scope=DEFAULT_SCOPE):
    if scope == 'local':
        return max(1, int(topk * units_per_layer))
    return int(topk * units_per_layer * num_layers)


def add_selection_args(parser):
    parser.add_argument("--component", choices=COMPONENTS, default=DEFAULT_COMPONENT)
    parser.add_argument("--scope", choices=SCOPES, default=DEFAULT_SCOPE)
    parser.add_argument("--local_layer", type=int, default=DEFAULT_LOCAL_LAYER)
    parser.add_argument("--experiment", default=None, help="results go to <root>/<model>/<experiment>/<task>/...; the sbatch scripts set it to the yaml name")


def as_list(value):
    return list(value) if isinstance(value, (list, tuple)) else [value]


def config_runs(cfg):
    sources, bases = as_list(cfg["source"]), as_list(cfg["base"])
    singles = as_list(cfg.get("single_token", False))
    if len(sources) != len(bases):
        raise ValueError(f"source and base must have the same length, got {sources} and {bases}")
    if len(singles) == 1:
        singles = singles * len(sources)
    if len(singles) != len(sources):
        raise ValueError(f"single_token must be one value or one per source, got {singles}")
    return [
        {**cfg, "source": source, "base": base, "single_token": bool(single), "component": component, "scope": scope}
        for source, base, single in zip(sources, bases, singles)
        for component in as_list(cfg.get("component", DEFAULT_COMPONENT))
        for scope in as_list(cfg.get("scope", DEFAULT_SCOPE))
    ]


def _combos(argv):
    import yaml
    with open(argv[0]) as f:
        cfg = yaml.safe_load(f) or {}
    for run in config_runs(cfg):
        for seed in seed_list(cfg.get("seeds")):
            print(seed, run["component"], run["scope"], run["source"], run["base"], "true" if run["single_token"] else "false")
    return 0


def _plan(argv):
    import yaml
    with open(argv[0]) as f:
        cfg = yaml.safe_load(f) or {}
    experiment = cfg.get("experiment") or experiment_name(argv[0])
    topks = [number(k) for k in cfg.get("topk_vals") or DEFAULT_TOPK_VALS]
    ns = [int(n) for n in cfg.get("n_vals") or DEFAULT_N_VALS]
    for run in config_runs(cfg):
        for seed in seed_list(cfg.get("seeds")):
            sel = dict(component=run["component"], scope=run["scope"], local_layer=cfg.get("local_layer", DEFAULT_LOCAL_LAYER), experiment=experiment)
            ids = (cfg["model_id"], run["source"], run["base"], cfg["patch_algo"])
            need_patch = any(not os.path.exists(topk_csv_path(*ids, k, seed, root=RESULTS_ROOT, **sel)) for k in topks)
            if run["single_token"]:
                outputs = [pyreft_single_path(*ids, k, n, seed, root=RESULTS_ROOT, **sel) for k in topks for n in ns]
            else:
                outputs = [p for k in topks for n in ns for p in pyreft_gen_paths(*ids, k, n, seed, root=RESULTS_ROOT, **sel)]
            need_reft = any(not os.path.exists(p) for p in outputs)
            print(seed, run["component"], run["scope"], run["source"], run["base"], "true" if run["single_token"] else "false",
                  int(need_patch), int(need_reft))
    return 0


def selection_kwargs(args):
    return dict(component=args.component, scope=args.scope, local_layer=args.local_layer, experiment=args.experiment)


def head_scores_dir(prefix, which_patch='heads'):
    return f"{prefix.rstrip('/')}/{which_patch}"


def head_scores_path(prefix, which_patch, idx):
    return f"{head_scores_dir(prefix, which_patch)}/{which_patch}_{idx}.pt"


def score_metric(patch_algo):
    return {'random': 'random', 'probes': 'probes'}.get(patch_algo, 'numerator_1')


def reps_type(patch_algo):
    return 'random' if patch_algo == 'random' else 'targeted'


def topk_csv_name(patch_algo, topk):
    return f"{score_metric(patch_algo)}_{reps_type(patch_algo)}_{topk}.csv"


def topk_csv_path(model_id, source, base, patch_algo, topk, seed=DEFAULT_SEED, root=f"./{RESULTS_ROOT}", **selection):
    return f"{output_prefix(model_id, source, base, patch_algo, seed, root, **selection)}/eval_test/{topk_csv_name(patch_algo, topk)}"


def seed_list(value):
    if value is None:
        return [DEFAULT_SEED]
    if isinstance(value, (list, tuple)):
        return [int(v) for v in value]
    return [int(v) for v in str(value).replace('[', ' ').replace(']', ' ').replace(',', ' ').split()]


def pyreft_gen_paths(model_id, source, base, patch_algo, topk, n, seed=DEFAULT_SEED, root=f"./{RESULTS_ROOT}", **selection):
    stem = f"{output_prefix(model_id, source, base, patch_algo, seed, root, **selection)}/eval/{n}_{reps_type(patch_algo)}_pyreft_topk_{topk}_gen"
    return [f"{stem}.txt", f"{stem}.json"]


def pyreft_single_path(model_id, source, base, patch_algo, topk, n, seed=DEFAULT_SEED, root=f"./{RESULTS_ROOT}", **selection):
    return f"{output_prefix(model_id, source, base, patch_algo, seed, root, **selection)}/eval/{n}_{reps_type(patch_algo)}_pyreft_topk_{topk}_single.json"


def acts_tag(layers=None, prompt_only=False, split="test"):
    tag = ("_prompt" if prompt_only else "") + ("" if split == "test" else f"_{split}")
    if layers:
        layers = sorted(set(layers))
        contiguous = len(layers) > 1 and layers == list(range(layers[0], layers[-1] + 1))
        tag += f"_L{layers[0]}-{layers[-1]}" if contiguous else "_L" + "_".join(str(layer) for layer in layers)
    return tag


def pyreft_acts_path(model_id, source, base, patch_algo, topk, n, seed=DEFAULT_SEED, root=f"./{RESULTS_ROOT}", tag="", **selection):
    return f"{output_prefix(model_id, source, base, patch_algo, seed, root, **selection)}/eval/acts/{n}_{reps_type(patch_algo)}_pyreft_topk_{topk}_acts{tag}.pt"


def baseline_acts_path(model_id, source, base, root=f"./{RESULTS_ROOT}", tag="", experiment=None):
    exp = f"{experiment}/" if experiment else ""
    return f"{root}/{model_name(model_id)}/{exp}{task_name(source, base)}/baseline/acts{tag}.pt"


def prompt_acts_path(model_id, name, layers, split="train", root=f"./{RESULTS_ROOT}"):
    return f"{root}/{model_name(model_id)}/prompt-acts/{name}-{split}{acts_tag(layers)}.pt"


def reft_weights_path(model_id, source, base, patch_algo, topk, train_S, seed=DEFAULT_SEED, root=f"./{RESULTS_ROOT}", **selection):
    return f"{output_prefix(model_id, source, base, patch_algo, seed, root, **selection)}/eval/reft_topk_{topk}_{'raw' if train_S == 0 else 'norm'}.pt"


def feature_dirs_path(model_id, source, base, layer, root=f"./{RESULTS_ROOT}", experiment=None):
    exp = f"{experiment}/" if experiment else ""
    return f"{root}/{model_name(model_id)}/{exp}{task_name(source, base)}/baseline/feature_dirs_L{layer}.pt"


def feature_compare_dir(model_id, source, base, method, n, topk, root=f"./{RESULTS_ROOT}", experiment=None):
    exp = f"{experiment}/" if experiment else ""
    return f"{root}/feature_directions/{model_name(model_id)}/{exp}{task_name(source, base)}/{method}_N{n}_topk{topk}"


def _missing_acts(argv):
    parser = argparse.ArgumentParser(description="Print the ReFT activation files that are missing (exit 1 if any are) and the trained weights they need (exit 2 if any are missing).")
    parser.add_argument("--model_id", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--base", required=True)
    parser.add_argument("--patch_algo", required=True)
    parser.add_argument("--topk_vals", nargs="+", type=number, default=DEFAULT_TOPK_VALS)
    parser.add_argument("--n_vals", nargs="+", type=int, default=DEFAULT_N_VALS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--capture_layers", nargs="+", type=int, default=None)
    parser.add_argument("--capture_prompt_only", action="store_true")
    parser.add_argument("--eval_split", choices=["test", "valid"], default="test")
    add_selection_args(parser)
    args = parser.parse_args(argv)
    ids = (args.model_id, args.source, args.base, args.patch_algo)
    sel = selection_kwargs(args)
    tag = acts_tag(args.capture_layers, args.capture_prompt_only, args.eval_split)
    weights =[reft_weights_path(*ids, k, n, args.seed, root=RESULTS_ROOT, **sel) for k in args.topk_vals for n in args.n_vals]
    no_weights = sorted({p for p in weights if not os.path.exists(p)})
    for p in no_weights:
        print(f"Missing ReFT weights: {p}", file=sys.stderr)
    if no_weights:
        return 2
    missing = [p for k in args.topk_vals for n in args.n_vals
               for p in [pyreft_acts_path(*ids, k, n, args.seed, root=RESULTS_ROOT, tag=tag, **sel)] if not os.path.exists(p)]
    if args.capture_prompt_only:
        baseline = baseline_acts_path(*ids[:3], root=RESULTS_ROOT, tag=tag, experiment=args.experiment)
        if not os.path.exists(baseline):
            missing.append(baseline)
    for p in missing:
        print(f"Missing activations file: {p}", file=sys.stderr)
    return 1 if missing else 0


def _missing_gen(argv):
    parser = argparse.ArgumentParser(description="Print the ReFT gen files that are missing; exit 1 if any are.")
    parser.add_argument("--model_id", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--base", required=True)
    parser.add_argument("--patch_algo", required=True)
    parser.add_argument("--topk_vals", nargs="+", type=number, default=DEFAULT_TOPK_VALS)
    parser.add_argument("--n_vals", nargs="+", type=int, default=DEFAULT_N_VALS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--single_token", action="store_true")
    add_selection_args(parser)
    args = parser.parse_args(argv)
    expected = [p for k in args.topk_vals for n in args.n_vals
                for p in ([pyreft_single_path(args.model_id, args.source, args.base, args.patch_algo, k, n, args.seed, root=RESULTS_ROOT, **selection_kwargs(args))]
                          if args.single_token else
                          pyreft_gen_paths(args.model_id, args.source, args.base, args.patch_algo, k, n, args.seed, root=RESULTS_ROOT, **selection_kwargs(args)))]
    missing = [p for p in expected if not os.path.exists(p)]
    for p in missing:
        print(f"Missing gen file: {p}", file=sys.stderr)
    return 1 if missing else 0


def _missing_topk(argv):
    parser = argparse.ArgumentParser(description="Print the top-k head CSVs that are missing; exit 1 if any are.")
    parser.add_argument("--model_id", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--base", required=True)
    parser.add_argument("--patch_algo", required=True)
    parser.add_argument("--topk_vals", nargs="+", type=number, default=DEFAULT_TOPK_VALS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    add_selection_args(parser)
    args = parser.parse_args(argv)
    prefix = output_prefix(args.model_id, args.source, args.base, args.patch_algo, args.seed, root=RESULTS_ROOT, **selection_kwargs(args)).rstrip('/')
    print(f"{prefix}/eval_test")
    missing = [p for p in (f"{prefix}/eval_test/{topk_csv_name(args.patch_algo, k)}" for k in args.topk_vals) if not os.path.exists(p)]
    for p in missing:
        print(f"Missing top-k heads file: {p}", file=sys.stderr)
    return 1 if missing else 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "missing-topk":
        sys.exit(_missing_topk(sys.argv[2:]))
    if len(sys.argv) > 1 and sys.argv[1] == "missing-gen":
        sys.exit(_missing_gen(sys.argv[2:]))
    if len(sys.argv) > 1 and sys.argv[1] == "missing-acts":
        sys.exit(_missing_acts(sys.argv[2:]))
    if len(sys.argv) > 1 and sys.argv[1] == "combos":
        sys.exit(_combos(sys.argv[2:]))
    if len(sys.argv) > 1 and sys.argv[1] == "plan":
        sys.exit(_plan(sys.argv[2:]))
    sys.exit("usage: python paths.py {combos,plan} <yaml> | python paths.py {missing-topk,missing-gen,missing-acts} --model_id ... --source ... --base ... --patch_algo ... [--seed S] [--single_token] [--component C] [--scope S] [--local_layer L] [--topk_vals ...] [--n_vals ...]")

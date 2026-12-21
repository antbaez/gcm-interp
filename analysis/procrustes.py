import argparse
import json
import multiprocessing
import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import RESULTS_ROOT, acts_tag, baseline_acts_path, model_name, prompt_acts_path, pyreft_acts_path

FORMATS = {"long": ("harmful", "harmless"), "single": ("harmful-single", "harmless-single")}
COMBOS = [("post", "full"), ("post", "dims"), ("post", "ctrl"), ("pre", "full"), ("pre", "dims"), ("pre", "ctrl")]
LAYER_COMBOS = [("post", "full"), ("pre", "full"), ("delta", "full")]
MEANS = ["mean_prompt"]
CONTROLS = {"halves": "first50_vs_second50", "valid": "first50_vs_valid"}
CONTROL_SIZE = 50
EPS = 1e-6


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_id", default="meta-llama/Llama-3.1-8B-Instruct")
    p.add_argument("--experiment", default="pyreft-random-sweep")
    p.add_argument("--layer", type=int, default=11, help="intervention layer of the ReFT runs")
    p.add_argument("--layers", type=int, nargs="+", default=None, help="layers to analyse from the prompt-only capture, full space only, including delta = post - pre; default: the intervention layer from the original capture")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--topk", type=float, default=0.02)
    p.add_argument("--n", type=int, default=0)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    p.add_argument("--formats", nargs="+", default=list(FORMATS))
    p.add_argument("--root", default=f"./{RESULTS_ROOT}")
    p.add_argument("--out_dir", default=None)
    p.add_argument("--no_plot", action="store_true")
    p.add_argument("--control_seed", type=int, default=0)
    p.add_argument("--capture_layers", type=int, nargs="+", default=list(range(11, 32)), help="capture_layers of the prompt-only capture (names the files)")
    p.add_argument("--no_rescale", action="store_true", help="keep each matrix at its original size instead of scaling it to unit Frobenius norm; objectives are then in squared activation units")
    p.add_argument("--control", nargs="*", choices=CONTROLS, default=None, help="only run the control: two-way GPA between different prompts, first 50 test prompts vs the second 50 (halves) and vs the 50 validation prompts (valid); no value = both; needs --layers")
    p.add_argument("--baseline", action="store_true", help="only run the no-ReFT baseline on the train prompts: non-refusal half vs half, refusal half vs half, and all refusal vs all non-refusal prompts, paired by id; needs --layers and capture_prompt_acts.py")
    args = p.parse_args()
    if args.baseline and (args.control is not None or not args.layers):
        p.error("--baseline requires --layers and cannot be combined with --control")
    if args.control is not None:
        args.control = args.control or list(CONTROLS)
        if not args.layers:
            p.error("--control requires --layers")
    if args.layers and not set(args.layers) <= set(args.capture_layers):
        p.error("--layers must be a subset of --capture_layers")
    return args


def run_path(args, source, base, seed, split="test"):
    tag = acts_tag(args.capture_layers, True, split) if args.layers else ""
    return pyreft_acts_path(args.model_id, source, base, "random", args.topk, args.n, seed, root=args.root, tag=tag,
                            component="resid", scope="local", local_layer=args.layer, experiment=args.experiment)


def baseline_path(args, source, base, split="test"):
    return baseline_acts_path(args.model_id, source, base, root=args.root, tag=acts_tag(args.capture_layers, True, split),
                              experiment=args.experiment)


def load_file(path):
    return torch.load(path, map_location="cpu", weights_only=False, mmap=True)


def load_run(args, d, path, seed, L, baseline=None):
    examples, baseline_diff = [], 0.0
    for i, e in enumerate(d["examples"]):
        p = e["prompt_len"]
        ids = e["input_ids"][:p].tolist()
        post = e["resid_post"][L][:p].float().numpy()
        pre = e["resid_pre"][L][:p].float().numpy() if L in e["resid_pre"] else None
        if baseline is not None:
            b = baseline["examples"][i]
            assert b["input_ids"].tolist() == ids, f"prompt {i} differs between the baseline and {path}"
            unsteered = b["resid"][L].float().numpy()
            if pre is None:
                pre = unsteered
            else:
                baseline_diff = max(baseline_diff, float(np.abs(pre - unsteered).max()))
        examples.append({"ids": ids, "post": post, "pre": pre, "delta": post - pre})
    dims = d["meta"]["units"][0]["dims"].numpy()
    hidden = examples[0]["pre"].shape[1]
    if L == args.layer:
        off = np.setdiff1d(np.arange(hidden), dims)
        assert all(not e["delta"][:, off].any() for e in examples), f"the edit changes non-intervened dims at layer {L} in {path}"
    rng = np.random.default_rng([args.control_seed, seed])
    ctrl_dims = np.sort(rng.choice(np.setdiff1d(np.arange(hidden), dims), size=len(dims), replace=False))
    return {"path": path, "dims": dims, "ctrl_dims": ctrl_dims, "examples": examples, "baseline_diff": baseline_diff}


def divergence_start(id_lists):
    s = 0
    while all(len(ids) > s for ids in id_lists) and len({ids[s] for ids in id_lists}) == 1:
        s += 1
    return s


def features(ex, rep, pos, start):
    p = len(ex["ids"])
    if pos[0] == "forward":
        sl = slice(start + pos[1], start + pos[1] + 1)
    elif pos[0] == "backward":
        sl = slice(p - 1 - pos[1], p - pos[1])
    else:
        sl = slice(start, p)
    return ex[rep][sl].mean(0)


def matrix(run, rep, space, pos, start):
    X = np.stack([features(ex, rep, pos, start) for ex in run["examples"]]).astype(np.float64)
    if space == "dims":
        return X[:, run["dims"]]
    if space == "ctrl":
        return X[:, run["ctrl_dims"]]
    return X


def normalise(X, rescale=True):
    norm = np.linalg.norm(X)
    if norm <= EPS:
        return None, norm, norm
    return (X / norm, norm, 1.0) if rescale else (X, norm, norm)


def reduce(Z):
    U, S, _ = np.linalg.svd(Z, full_matrices=False)
    C = U * S
    n = Z.shape[0]
    return np.pad(C, ((0, 0), (0, n - C.shape[1]))) if C.shape[1] < n else C[:, :n]


def rotation(A, B):
    U, _, Vt = np.linalg.svd(A.T @ B)
    return U @ Vt


def gpa(Cs, scale=1.0, tol=1e-12, max_iter=1000):
    tol = tol * scale
    Y = Cs[0].copy()
    prev = np.inf
    for it in range(1, max_iter + 1):
        aligned = [C @ rotation(C, Y) for C in Cs]
        Y = np.mean(aligned, 0)
        loss = sum(np.linalg.norm(A - Y) ** 2 for A in aligned)
        if prev - loss < tol:
            break
        prev = loss
    return Y, aligned, loss, it


def analyse(fmt, layer, runs, seeds, start, positions, combos, rescale=True):
    pair_rows, gpa_rows = [], []
    for rep, space in combos:
        for pos in positions:
            key = {"format": fmt, "layer": layer, "rep": rep, "space": space, "position": pos[0], "offset": pos[1] if len(pos) > 1 else -1}
            Zs, norms, sizes = zip(*(normalise(matrix(runs[s], rep, space, pos, start), rescale) for s in seeds))
            ok = all(Z is not None for Z in Zs)
            Cs = [reduce(Z) for Z in Zs] if ok else None
            pair_corr, pair_corr_identity = [], []
            for i in range(len(seeds)):
                for j in range(i + 1, len(seeds)):
                    row = {**key, "seed_a": seeds[i], "seed_b": seeds[j], "norm_a": norms[i], "norm_b": norms[j]}
                    if ok:
                        inner = np.linalg.svd(Cs[i].T @ Cs[j], compute_uv=False).sum()
                        inner_identity = float(np.sum(Zs[i] * Zs[j]))
                        total = sizes[i] ** 2 + sizes[j] ** 2
                        corr = inner / (sizes[i] * sizes[j])
                        corr_identity = inner_identity / (sizes[i] * sizes[j])
                        row.update(procrustes_corr=corr, corr_identity=corr_identity,
                                   d2=total - 2 * inner, d2_identity=total - 2 * inner_identity)
                        pair_corr.append(corr)
                        pair_corr_identity.append(corr_identity)
                    else:
                        row.update(procrustes_corr=np.nan, corr_identity=np.nan, d2=np.nan, d2_identity=np.nan)
                    pair_rows.append(row)
            row = {**key, "degenerate": not ok}
            if ok:
                Y, aligned, loss, iters = gpa(Cs, scale=float(np.mean(np.square(sizes))))
                Y_identity = np.mean(Zs, 0)
                row.update(gpa_objective=loss / len(Cs),
                           gpa_objective_identity=float(np.mean([np.linalg.norm(Z - Y_identity) ** 2 for Z in Zs])),
                           gpa_loss=loss, gpa_iters=iters,
                           mean_pair_corr=float(np.mean(pair_corr)),
                           mean_pair_corr_identity=float(np.mean(pair_corr_identity)),
                           **{f"resid_seed{s}": np.linalg.norm(A - Y) ** 2 for s, A in zip(seeds, aligned)})
            gpa_rows.append(row)
        print(f"  {fmt} layer {layer} {rep}/{space} done", flush=True)
    return pair_rows, gpa_rows


def two_way_row(A, B, rescale=True):
    (Za, na, sa), (Zb, nb, sb) = normalise(A, rescale), normalise(B, rescale)
    if Za is None or Zb is None:
        return {"norm_a": na, "norm_b": nb, "degenerate": True}
    inner = np.linalg.svd(reduce(Za).T @ reduce(Zb), compute_uv=False).sum()
    inner_identity = float(np.sum(Za * Zb))
    total = sa ** 2 + sb ** 2
    return {"norm_a": na, "norm_b": nb, "degenerate": False,
            "gpa_objective": (total - 2 * inner) / 4, "gpa_objective_identity": (total - 2 * inner_identity) / 4,
            "procrustes_corr": inner / (sa * sb), "corr_identity": inner_identity / (sa * sb)}


def analyse_pre_post(fmt, layer, runs, seeds, start, positions, rescale=True):
    rows = []
    for pos in positions:
        key = {"format": fmt, "layer": layer, "space": "full", "position": pos[0], "offset": pos[1] if len(pos) > 1 else -1}
        pre = {s: matrix(runs[s], "pre", "full", pos, start) for s in seeds}
        post = {s: matrix(runs[s], "post", "full", pos, start) for s in seeds}
        for s in seeds:
            rows.append({**key, "comparison": "pre_vs_post", "seed_a": s, "seed_b": s, **two_way_row(pre[s], post[s], rescale)})
        for i, a in enumerate(seeds):
            for b in seeds[i + 1:]:
                rows.append({**key, "comparison": "post_vs_post", "seed_a": a, "seed_b": b, **two_way_row(post[a], post[b], rescale)})
    print(f"  {fmt} layer {layer} same-seed pre vs post done", flush=True)
    return rows


def plot_pre_post(df, out_dir):
    import matplotlib
    import matplotlib.ticker
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    styles = {"pre_vs_post": ("#257de0", "o", "pre vs post, same seed"), "post_vs_post": ("#f47230", "s", "post vs post, different seeds")}
    cols = [("mean_prompt", -1, "prompt mean"), ("backward", 0, "final token")]
    fmts = list(dict.fromkeys(df["format"]))
    for metric, label in [("gpa_objective", "with rotation"), ("gpa_objective_identity", "no rotation")]:
        fig, axes = plt.subplots(len(fmts), len(cols), figsize=(10, 3.6 * len(fmts)), squeeze=False, sharex=True, sharey=True)
        for r, fmt in enumerate(fmts):
            for c, (position, offset, title) in enumerate(cols):
                ax = axes[r][c]
                d = df[(df["format"] == fmt) & (df.position == position) & (df.offset == offset)]
                for comparison, (col, mk, name) in styles.items():
                    g = d[d.comparison == comparison].groupby("layer")[metric].agg(["mean", "min", "max"])
                    ax.plot(g.index, g["mean"], color=col, marker=mk, markersize=4, linewidth=2, label=name)
                    ax.fill_between(g.index, g["min"], g["max"], color=col, alpha=0.15, linewidth=0)
                ax.set_title(f"{fmt}, {title} (full space)", fontsize=10)
                ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
                ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
                ax.set_axisbelow(True)
                for s in ("top", "right"):
                    ax.spines[s].set_visible(False)
                if c == 0:
                    ax.set_ylabel(f"two-way GPA objective,\n{label}")
                if r == len(fmts) - 1:
                    ax.set_xlabel("layer")
        handles, labels = axes[0][0].get_legend_handles_labels()
        fig.legend(handles, labels, frameon=False, fontsize=9, ncol=2, loc="upper center")
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        fig.savefig(f"{out_dir}/pre_post_{metric}_by_layer.png", dpi=150)
        plt.close(fig)


def plot_layers(gpa_df, out_dir):
    import matplotlib
    import matplotlib.ticker
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    styles = {"post": ("#257de0", "o"), "pre": ("#f47230", "s"), "delta": ("#00b894", "^")}
    fmts = list(dict.fromkeys(gpa_df["format"]))
    cols = [("mean_prompt", -1, "prompt mean"), ("backward", 0, "final token")]
    for metric, label in [("gpa_objective", "GPA objective"), ("mean_pair_corr", "mean pairwise corr.")]:
        fig, axes = plt.subplots(len(fmts), len(cols), figsize=(10, 3.6 * len(fmts)), squeeze=False, sharex=True, sharey=True)
        for r, fmt in enumerate(fmts):
            for c, (position, offset, title) in enumerate(cols):
                df = gpa_df[(gpa_df["format"] == fmt) & (gpa_df.position == position) & (gpa_df.offset == offset)]
                ax = axes[r][c]
                for rep, (col, mk) in styles.items():
                    d = df[df.rep == rep].sort_values("layer")
                    ax.plot(d["layer"], d[metric], color=col, marker=mk, markersize=4, linewidth=2, label=rep)
                    ax.plot(d["layer"], d[f"{metric}_identity"], color=col, linestyle="--", linewidth=1.2)
                ax.set_title(f"{fmt}, {title} (full space)", fontsize=10)
                ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
                ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
                ax.set_axisbelow(True)
                for s in ("top", "right"):
                    ax.spines[s].set_visible(False)
                if c == 0:
                    ax.set_ylabel(label)
                if r == len(fmts) - 1:
                    ax.set_xlabel("layer")
        handles, labels = axes[0][0].get_legend_handles_labels()
        handles.append(matplotlib.lines.Line2D([], [], color="#666666", linestyle="--", linewidth=1.2))
        labels.append("no rotation")
        fig.legend(handles, labels, frameon=False, fontsize=9, ncol=4, loc="upper center")
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        fig.savefig(f"{out_dir}/{metric}_by_layer.png", dpi=150)
        plt.close(fig)


def plot(gpa_df, out_dir):
    import matplotlib
    import matplotlib.ticker
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
    markers = ["o", "s", "^", "D", "v", "P"]
    fmts = list(dict.fromkeys(gpa_df["format"]))
    for metric, label in [("gpa_objective", "GPA objective (1/K) Σ‖X_s Q_s − Y‖²"), ("mean_pair_corr", "mean pairwise Procrustes corr.")]:
        fig, axes = plt.subplots(len(fmts), 3, figsize=(15, 4 * len(fmts)), squeeze=False,
                                 gridspec_kw={"width_ratios": [3, 3, 1.4]}, sharey=True)
        for r, fmt in enumerate(fmts):
            df = gpa_df[gpa_df["format"] == fmt]
            for c, position in enumerate(["forward", "backward"]):
                ax = axes[r][c]
                for (rep, space), col, mk in zip(COMBOS, colors, markers):
                    d = df[(df.position == position) & (df.rep == rep) & (df.space == space)].sort_values("offset")
                    ax.plot(d["offset"], d[metric], color=col, marker=mk, markersize=5, linewidth=2, label=f"{rep} / {space}")
                    ax.plot(d["offset"], d[f"{metric}_identity"], color=col, linestyle="--", linewidth=1.2)
                ax.set_title(f"{fmt}: {position} from {'first divergent' if position == 'forward' else 'last'} prompt token", fontsize=10)
                ax.set_xlabel("token offset")
                ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
                if c == 0:
                    ax.set_ylabel(label)
            ax = axes[r][2]
            means = df[df.position.isin(MEANS)]
            width = 0.16
            for k, ((rep, space), col) in enumerate(zip(COMBOS, colors)):
                d = means[(means.rep == rep) & (means.space == space)].set_index("position").reindex(MEANS)
                x = np.arange(len(MEANS)) + (k - (len(COMBOS) - 1) / 2) * width
                ax.bar(x, d[metric], width=width - 0.02, color=col)
                ax.scatter(x, d[f"{metric}_identity"], marker="_", s=60, color="#191919", linewidths=1.5, zorder=3)
            ax.set_xticks(np.arange(len(MEANS)))
            ax.set_xticklabels(["prompt"], fontsize=9)
            ax.set_title(f"{fmt}: token mean (dash = no rotation)", fontsize=10)
        for ax in axes.flat:
            ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
            ax.set_axisbelow(True)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
        axes[0][0].plot([], [], color="#666666", linestyle="--", linewidth=1.2, label="no rotation")
        axes[0][0].legend(frameon=False, fontsize=9)
        fig.tight_layout()
        fig.savefig(f"{out_dir}/{metric}.png", dpi=150)
        plt.close(fig)


def analyse_layer(args, fmt, layer):
    source, base = FORMATS[fmt]
    paths = {s: run_path(args, source, base, s) for s in args.seeds}
    baseline = load_file(baseline_path(args, source, base)) if args.layers else None
    runs = {s: load_run(args, load_file(paths[s]), paths[s], s, layer, baseline) for s in args.seeds}
    ref = runs[args.seeds[0]]
    for s in args.seeds:
        assert [e["ids"] for e in runs[s]["examples"]] == [e["ids"] for e in ref["examples"]], f"prompt mismatch seed {s}"
        assert not set(runs[s]["ctrl_dims"].tolist()) & set(runs[s]["dims"].tolist()), f"control dims overlap ReFT dims for seed {s}"
    pre_diff = max(float(np.abs(a["pre"] - b["pre"]).max()) for s in args.seeds
                   for a, b in zip(runs[s]["examples"], ref["examples"]))
    baseline_diff = max(runs[s]["baseline_diff"] for s in args.seeds)
    start = divergence_start([e["ids"] for e in ref["examples"]])
    region = min(len(e["ids"]) - start for e in ref["examples"])
    positions = ([("forward", j) for j in range(region)] + [("backward", j) for j in range(region)]
                 + [(m,) for m in MEANS])
    info = {
        "source": source, "base": base, "n_prompts": len(ref["examples"]),
        "divergence_start": start, "n_offsets": region,
        "prompt_len_range": [min(len(e["ids"]) for e in ref["examples"]), max(len(e["ids"]) for e in ref["examples"])],
        "files": paths,
        "dims": {s: runs[s]["dims"].tolist() for s in args.seeds},
        "ctrl_dims": {s: runs[s]["ctrl_dims"].tolist() for s in args.seeds},
    }
    diffs = {"pre_max_abs_diff_across_seeds": pre_diff}
    if args.layers and layer == args.layer:
        diffs["pre_max_abs_diff_vs_baseline"] = baseline_diff
    print(f"{fmt} layer {layer}: {len(ref['examples'])} prompts, divergence at token {start}, {region} offsets, {diffs}", flush=True)
    rescale = not args.no_rescale
    pairs, g = analyse(fmt, layer, runs, args.seeds, start, positions, LAYER_COMBOS if args.layers else COMBOS, rescale)
    pre_post = analyse_pre_post(fmt, layer, runs, args.seeds, start, positions, rescale) if args.layers else []
    return fmt, layer, info, diffs, pairs, g, pre_post


def load_split(args, fmt, layer, split):
    source, base = FORMATS[fmt]
    baseline = load_file(baseline_path(args, source, base, split))
    runs = {}
    for s in args.seeds:
        path = run_path(args, source, base, s, split)
        runs[s] = load_run(args, load_file(path), path, s, layer, baseline)
    return runs


def analyse_control(args, fmt, layer):
    rescale, n, seeds = not args.no_rescale, CONTROL_SIZE, args.seeds
    test = load_split(args, fmt, layer, "test")
    others = {"halves": (test, slice(n, 2 * n))}
    ref = test[seeds[0]]["examples"]
    assert len(ref) >= 2 * n, f"{fmt}: the control needs {2 * n} test prompts, got {len(ref)}"
    prompts = [e["ids"] for e in ref]
    start = divergence_start(prompts)
    if "valid" in args.control:
        valid = load_split(args, fmt, layer, "valid")
        others["valid"] = (valid, slice(0, n))
        valid_ids = [e["ids"] for e in valid[seeds[0]]["examples"]]
        assert len(valid_ids) >= n, f"{fmt}: the control needs {n} validation prompts, got {len(valid_ids)}"
        assert all(ids[:start] == prompts[0][:start] for ids in valid_ids), f"{fmt}: validation prompts have a different header"
        prompts = prompts + valid_ids
    region = min(len(ids) - start for ids in prompts)
    positions = ([("forward", j) for j in range(region)] + [("backward", j) for j in range(region)] + [(m,) for m in MEANS])
    rows = []
    for pos in positions:
        key = {"format": fmt, "layer": layer, "space": "full", "position": pos[0], "offset": pos[1] if len(pos) > 1 else -1}
        pre = matrix(test[seeds[0]], "pre", "full", pos, start)[:n]
        post = {s: matrix(test[s], "post", "full", pos, start)[:n] for s in seeds}
        for name in args.control:
            runs, rows_b = others[name]
            pre_b = matrix(runs[seeds[0]], "pre", "full", pos, start)[rows_b]
            rows.append({**key, "comparison": CONTROLS[name], "rep": "pre", "seed_a": -1, "seed_b": -1, **two_way_row(pre, pre_b, rescale)})
            for s in seeds:
                post_b = matrix(runs[s], "post", "full", pos, start)[rows_b]
                rows.append({**key, "comparison": CONTROLS[name], "rep": "post", "seed_a": s, "seed_b": s, **two_way_row(post[s], post_b, rescale)})
        for i, a in enumerate(seeds):
            rows.append({**key, "comparison": "same_first50", "rep": "pre_vs_post", "seed_a": a, "seed_b": a, **two_way_row(pre, post[a], rescale)})
            for b in seeds[i + 1:]:
                rows.append({**key, "comparison": "same_first50", "rep": "post_vs_post", "seed_a": a, "seed_b": b, **two_way_row(post[a], post[b], rescale)})
    print(f"  {fmt} layer {layer} control done", flush=True)
    return rows


def analyse_baseline(args, fmt, layer):
    rescale = not args.no_rescale
    runs = {}
    for state, name in zip(("refusal", "non_refusal"), FORMATS[fmt]):
        examples = load_file(prompt_acts_path(args.model_id, name, args.capture_layers, root=args.root))["examples"]
        runs[state] = {"examples": [{"id": e["id"], "ids": e["input_ids"].tolist(), "pre": e["resid"][layer].float().numpy()} for e in examples]}
    refusal, non_refusal = runs["refusal"]["examples"], runs["non_refusal"]["examples"]
    assert [e["id"] for e in refusal] == [e["id"] for e in non_refusal], f"{fmt}: refusal and non-refusal prompts are not paired by id"
    n = len(refusal)
    assert n % 2 == 0, f"{fmt}: odd number of prompts ({n})"
    prompts = [e["ids"] for e in refusal + non_refusal]
    start = divergence_start(prompts)
    region = min(len(ids) - start for ids in prompts)
    positions = ([("forward", j) for j in range(region)] + [("backward", j) for j in range(region)] + [(m,) for m in MEANS])
    rows = []
    for pos in positions:
        key = {"format": fmt, "layer": layer, "space": "full", "position": pos[0], "offset": pos[1] if len(pos) > 1 else -1, "rep": "no_reft"}
        R, N = (matrix(runs[state], "pre", "full", pos, start) for state in ("refusal", "non_refusal"))
        for comparison, A, B in (("non_refusal_halves", N[:n // 2], N[n // 2:]), ("refusal_halves", R[:n // 2], R[n // 2:]), ("refusal_vs_non_refusal", R, N)):
            rows.append({**key, "comparison": comparison, "n_prompts": len(A), **two_way_row(A, B, rescale)})
    print(f"  {fmt} layer {layer} baseline done", flush=True)
    return rows


def run_baseline(args, layers):
    needed = [prompt_acts_path(args.model_id, name, args.capture_layers, root=args.root) for fmt in args.formats for name in FORMATS[fmt]]
    missing = [p for p in needed if not os.path.exists(p)]
    if missing:
        sys.exit("Missing activation files (run capture_prompt_acts.py first):\n" + "\n".join(missing))
    out_dir = args.out_dir or (f"{args.root}/procrustes/{model_name(args.model_id)}/no-reft-baseline/"
                               f"refusal_uncentered{'_norescale' if args.no_rescale else ''}{acts_tag(layers)}")
    run_control(args, layers, out_dir, analyse_baseline, "baseline")


def run_control(args, layers, out_dir, fn=analyse_control, name="control"):
    jobs = [(args, fmt, layer) for fmt in args.formats for layer in layers]
    if args.workers > 1:
        with multiprocessing.get_context("spawn").Pool(min(args.workers, len(jobs))) as pool:
            results = pool.starmap(fn, jobs, chunksize=1)
    else:
        results = [fn(*job) for job in jobs]
    os.makedirs(out_dir, exist_ok=True)
    df = pd.DataFrame([row for rows in results for row in rows])
    df.to_csv(f"{out_dir}/{name}.csv", index=False)
    with open(f"{out_dir}/meta.json", "w") as f:
        json.dump({"args": vars(args)}, f, indent=1)
    head = df[df.position.isin(MEANS) | ((df.position == "backward") & (df.offset == 0))]
    table = head.groupby(["format", "position", "layer", "comparison", "rep"], sort=False)[["gpa_objective_identity", "gpa_objective"]].mean()
    print("\nTwo-way GPA objective, mean over seeds or seed pairs")
    print(table.rename(columns={"gpa_objective_identity": "no rotation", "gpa_objective": "rotated"}).to_string(float_format=lambda x: f"{x:.4f}"))
    print(f"Wrote {out_dir}")


def main():
    args = parse_args()
    layers = sorted(set(args.layers)) if args.layers else [args.layer]
    if args.baseline:
        return run_baseline(args, layers)
    suffix = ("_norescale" if args.no_rescale else "") + ("_control" if args.control else "") + (acts_tag(layers) if args.layers else "")
    out_dir = args.out_dir or (f"{args.root}/procrustes/{model_name(args.model_id)}/{args.experiment}/"
                               f"refusal_random-resid-local{args.layer}_N{args.n}_topk{args.topk}_uncentered{suffix}")
    needed = [run_path(args, *FORMATS[fmt], s) for fmt in args.formats for s in args.seeds]
    if args.layers:
        needed += [baseline_path(args, *FORMATS[fmt]) for fmt in args.formats]
    if args.control and "valid" in args.control:
        needed += [run_path(args, *FORMATS[fmt], s, "valid") for fmt in args.formats for s in args.seeds]
        needed += [baseline_path(args, *FORMATS[fmt], "valid") for fmt in args.formats]
    missing = [p for p in needed if not os.path.exists(p)]
    if missing:
        sys.exit("Missing activation files (run the capture first):\n" + "\n".join(missing))
    if args.control:
        return run_control(args, layers, out_dir)
    os.makedirs(out_dir, exist_ok=True)
    all_pairs, all_gpa, all_pre_post, meta = [], [], [], {"args": vars(args), "formats": {}}
    jobs = [(args, fmt, layer) for fmt in args.formats for layer in layers]
    if args.workers > 1:
        with multiprocessing.get_context("spawn").Pool(min(args.workers, len(jobs))) as pool:
            results = pool.starmap(analyse_layer, jobs, chunksize=1)
    else:
        results = [analyse_layer(*job) for job in jobs]
    for fmt, layer, info, diffs, pairs, g, pre_post in results:
        meta["formats"].setdefault(fmt, {**info, "layers": {}})["layers"][layer] = diffs
        all_pairs += pairs
        all_gpa += g
        all_pre_post += pre_post
    pair_df, gpa_df = pd.DataFrame(all_pairs), pd.DataFrame(all_gpa)
    pair_df.to_csv(f"{out_dir}/pairwise.csv", index=False)
    gpa_df.to_csv(f"{out_dir}/gpa.csv", index=False)
    with open(f"{out_dir}/meta.json", "w") as f:
        json.dump(meta, f, indent=1)
    if not args.no_plot:
        (plot_layers if args.layers else plot)(gpa_df, out_dir)
    cols = ["format", "layer", "rep", "space", "position", "offset", "gpa_objective", "gpa_objective_identity", "mean_pair_corr", "mean_pair_corr_identity"]
    summary = gpa_df[gpa_df.position.isin(MEANS) | ((gpa_df.position == "backward") & (gpa_df.offset == 0))][cols]
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    if all_pre_post:
        pp = pd.DataFrame(all_pre_post)
        pp.to_csv(f"{out_dir}/pre_post.csv", index=False)
        if not args.no_plot:
            plot_pre_post(pp, out_dir)
        head = pp[pp.position.isin(MEANS) | ((pp.position == "backward") & (pp.offset == 0))]
        table = head.groupby(["format", "layer", "position", "comparison"], sort=False)[["gpa_objective", "gpa_objective_identity"]].agg(["mean", "min", "max"])
        print("\nTwo-way GPA objective: pre vs post on the same seed, and post vs post between seeds")
        print(table.to_string(float_format=lambda x: f"{x:.4f}"))
    print(f"Wrote {out_dir}")


if __name__ == "__main__":
    main()

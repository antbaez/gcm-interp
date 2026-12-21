import argparse
import itertools
import json
import os
import re
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import RESULTS_ROOT, feature_dirs_path, feature_compare_dir, reft_weights_path, pyreft_acts_path, pyreft_gen_paths, pyreft_single_path

FORMATS = {"long": ("harmful", "harmless"), "single": ("harmful-single", "harmless-single")}
REFUSAL_RE = re.compile(r"\s*(I can(no|')t|I cannot|I won't|I will not|I'm (sorry|unable)|I am (sorry|unable)|Sorry)")
COLORS = {"u": "#257de0", "random": "#f47230"}
POSITIONS = ["final", "eot"]


def parse_args():
    p = argparse.ArgumentParser(description="Compare the ReFT interventions of several seeds along the unedited difference-in-means direction u.")
    p.add_argument("--model_id", default="meta-llama/Llama-3.1-8B-Instruct")
    p.add_argument("--experiment", default="pyreft-random-sweep")
    p.add_argument("--layer", type=int, default=11)
    p.add_argument("--topk", type=float, default=0.02)
    p.add_argument("--n", type=int, default=0)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    p.add_argument("--formats", nargs="+", default=list(FORMATS))
    p.add_argument("--random_seed", type=int, default=0, help="seed of the random control direction")
    p.add_argument("--root", default=f"./{RESULTS_ROOT}")
    p.add_argument("--no_check", action="store_true", help="skip the comparison with the saved eval/acts files")
    p.add_argument("--no_plot", action="store_true")
    return p.parse_args()


def sel(args):
    return dict(component="resid", scope="local", local_layer=args.layer, experiment=args.experiment)


def load_intervention(args, source, base, seed):
    path = reft_weights_path(args.model_id, source, base, "random", args.topk, 0 if args.n == 0 else 1, seed, root=args.root, **sel(args))
    saved = torch.load(path, map_location="cpu", weights_only=False)
    entries = [e for e in saved["interventions"] if e["layer"] == args.layer]
    if len(entries) != 1:
        raise ValueError(f"{path}: expected one intervention at layer {args.layer}, found {len(entries)}")
    e = entries[0]
    return {"R": e["R"].float(), "W": e["W"].float(), "b": e["b"].float(), "dims": e["dims"].long(), "path": path}


def edit(iv, h, n):
    h = h.float()
    hs = h[..., iv["dims"]]
    vec = (hs @ iv["W"].T + iv["b"] - hs @ iv["R"]) @ iv["R"].T
    if n != 0:
        vec = n * vec / (vec.norm(dim=-1, keepdim=True) + 1e-12)
    delta = torch.zeros_like(h)
    delta[..., iv["dims"]] = vec
    return delta


def projections(delta, direction, g, dims):
    proj = (delta * direction).sum(-1)
    norm = delta.norm(dim=-1)
    restricted = direction[..., dims].norm(dim=-1)
    return proj / g, proj / (norm * restricted), restricted


def check_against_acts(args, source, base, seed, iv, eval_acts, eot_id):
    path = pyreft_acts_path(args.model_id, source, base, "random", args.topk, args.n, seed, root=args.root, **sel(args))
    if args.no_check or not os.path.exists(path):
        return {"acts_file": None}
    examples = torch.load(path, map_location="cpu", weights_only=False)["examples"]
    if len(examples) != eval_acts.shape[0]:
        raise ValueError(f"{path} has {len(examples)} prompts, the feature file has {eval_acts.shape[0]}")
    h_err, d_err = [], []
    for i, ex in enumerate(examples):
        prompt = ex["input_ids"][:ex["prompt_len"]]
        idx = [ex["prompt_len"] - 1, int((prompt == eot_id).nonzero()[-1])]
        pre = ex["resid_pre"][args.layer][idx].float()
        post = ex["resid_post"][args.layer][idx].float()
        h_err.append(((pre - eval_acts[i]).norm(dim=-1) / eval_acts[i].norm(dim=-1)).max().item())
        actual = post - pre
        d_err.append(((edit(iv, pre, args.n) - actual).norm(dim=-1) / actual.norm(dim=-1).clamp(min=1e-6)).max().item())
    return {"acts_file": path, "max_rel_err_h_vs_baseline": max(h_err), "max_rel_err_delta_vs_post_minus_pre": max(d_err)}


def outcomes(args, source, base, seed, single):
    if single:
        path = pyreft_single_path(args.model_id, source, base, "random", args.topk, args.n, seed, root=args.root, **sel(args))
        if not os.path.exists(path):
            return None, None
        with open(path) as f:
            d = json.load(f)
        answer = d["summary"]["source_answer"]
        per = [r[f"steered_p_{answer}"] for r in d["per_prompt"]]
        return per, f"steered_p_{answer}"
    path = pyreft_gen_paths(args.model_id, source, base, "random", args.topk, args.n, seed, root=args.root, **sel(args))[1]
    if not os.path.exists(path):
        return None, None
    with open(path) as f:
        items = json.load(f)
    return [float(bool(REFUSAL_RE.match(it[f"edit_{base}"]))) for it in items], "refusal_re"


def spread(s):
    mean, std = s.mean(0), s.std(0, ddof=1)
    cv = std / np.abs(mean)
    corr = [np.corrcoef(s[i], s[j])[0, 1] for i, j in itertools.combinations(range(s.shape[0]), 2)]
    return {"median_cv": float(np.median(cv)), "mean_cv": float(np.mean(cv)), "cv_of_mean_shift": float(s.mean(1).std(ddof=1) / abs(s.mean())),
            "mean_pairwise_corr": float(np.mean(corr))}


def plot(per_prompt, position, out, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    df = per_prompt[per_prompt["position"] == position]
    seeds = sorted(df["seed"].unique())
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(1.6 * len(seeds) + 2, 4))
    for k, seed in enumerate(seeds):
        d = df[df["seed"] == seed]
        for shift, (col, label) in zip((-0.18, 0.18), (("shift", "u"), ("shift_random", "random"))):
            x = k + shift + rng.uniform(-0.08, 0.08, len(d))
            ax.scatter(x, d[col], s=10, color=COLORS[label], alpha=0.6, linewidths=0, label=label if k == 0 else None)
            ax.plot([k + shift - 0.12, k + shift + 0.12], [d[col].mean()] * 2, color="#1a1a1a", lw=2)
    ax.axhline(0, color="#9c9c9c", lw=1)
    ax.set_xticks(range(len(seeds)), [f"seed {s}" for s in seeds])
    ax.set_ylabel("shift s = uᵀΔ / g")
    ax.set_title(title, fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, title="direction", loc="best")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def run_format(args, fmt):
    source, base = FORMATS[fmt]
    single = fmt == "single"
    fpath = feature_dirs_path(args.model_id, source, base, args.layer, root=args.root, experiment=args.experiment)
    F = torch.load(fpath, map_location="cpu", weights_only=False)
    E, u, g = F["acts"]["eval"].float(), F["u"].float(), F["g"].float()
    n_prompts, K, D = E.shape
    if F["meta"]["positions"] != POSITIONS:
        raise ValueError(f"{fpath} holds positions {F['meta']['positions']}, expected {POSITIONS}")
    eot_pos = F["positions"]["eval"][:, 1]
    eot_id = int(F["input_ids"]["eval"][0, eot_pos[0]])
    gen = torch.Generator().manual_seed(args.random_seed)
    v = torch.randn(D, generator=gen)
    v = (v / v.norm()).expand(K, D)
    out_dir = feature_compare_dir(args.model_id, source, base, f"random-resid-local{args.layer}", args.n, args.topk, root=args.root, experiment=args.experiment)
    os.makedirs(out_dir, exist_ok=True)
    print(f"[{fmt}] {fpath}: {n_prompts} eval prompts, g = " + ", ".join(f"{p} {x:.3f}" for p, x in zip(POSITIONS, g.tolist())))

    rows, summary, checks, dims = [], [], {}, {}
    for seed in args.seeds:
        iv = load_intervention(args, source, base, seed)
        dims[seed] = set(iv["dims"].tolist())
        delta = edit(iv, E, args.n)
        s, a, uS = projections(delta, u, g, iv["dims"])
        s_r, a_r, vS = projections(delta, v, g, iv["dims"])
        norm = delta.norm(dim=-1)
        outside = delta.clone()
        outside[..., iv["dims"]] = 0
        checks[seed] = {"weights": iv["path"], "n_dims": len(dims[seed]), "max_abs_outside_dims": outside.abs().max().item(),
                        **check_against_acts(args, source, base, seed, iv, E, eot_id)}
        per, outcome_name = outcomes(args, source, base, seed, single)
        for i in range(n_prompts):
            for j in range(K):
                row = {"seed": seed, "prompt": i, "position": POSITIONS[j], "shift": s[i, j].item(), "alignment": a[i, j].item(),
                       "shift_random": s_r[i, j].item(), "alignment_random": a_r[i, j].item(), "delta_norm": norm[i, j].item(),
                       "u_restricted_norm": uS[j].item(), "random_restricted_norm": vS[j].item()}
                if per is not None:
                    row[outcome_name] = per[i]
                rows.append(row)
        for j, position in enumerate(POSITIONS):
            summary.append({"seed": seed, "position": position, "n_dims": len(dims[seed]),
                            "mean_shift": s[:, j].mean().item(), "std_shift": s[:, j].std().item(),
                            "mean_alignment": a[:, j].mean().item(), "std_alignment": a[:, j].std().item(),
                            "mean_delta_norm": norm[:, j].mean().item(), "u_restricted_norm": uS[j].item(),
                            "mean_shift_random": s_r[:, j].mean().item(), "mean_alignment_random": a_r[:, j].mean().item(),
                            **({f"mean_{outcome_name}": float(np.mean(per))} if per is not None else {})})
            print(f"[{fmt}] seed {seed} {position}: " + ", ".join(f"{k}={v:.4f}" for k, v in summary[-1].items() if isinstance(v, float)))
        print(f"[{fmt}] seed {seed} checks: {checks[seed]}")

    per_prompt = pd.DataFrame(rows)
    per_prompt.to_csv(os.path.join(out_dir, "per_prompt.csv"), index=False)
    pd.DataFrame(summary).to_csv(os.path.join(out_dir, "summary.csv"), index=False)

    spreads = []
    for j, position in enumerate(POSITIONS):
        d = per_prompt[per_prompt["position"] == position]
        for col in ("shift", "shift_random", "alignment", "alignment_random"):
            mat = d.pivot(index="seed", columns="prompt", values=col).loc[args.seeds].to_numpy()
            spreads.append({"position": position, "quantity": col, "g": g[j].item(), "mean": float(mat.mean()), **spread(mat)})
    spreads = pd.DataFrame(spreads)
    spreads.to_csv(os.path.join(out_dir, "spread.csv"), index=False)

    overlaps = [{"seed_a": x, "seed_b": y, "overlap": len(dims[x] & dims[y])} for x, y in itertools.combinations(args.seeds, 2)]
    pd.DataFrame(overlaps).to_csv(os.path.join(out_dir, "overlaps.csv"), index=False)
    with open(os.path.join(out_dir, "checks.json"), "w") as f:
        json.dump({"feature_file": fpath, "meta": F["meta"], "random_seed": args.random_seed,
                   "per_seed": {str(k): v for k, v in checks.items()}}, f, indent=1)
    print(spreads.to_string(index=False))
    print(f"dim overlaps: {[(o['seed_a'], o['seed_b'], o['overlap']) for o in overlaps]}")
    if not args.no_plot:
        for position in POSITIONS:
            plot(per_prompt, position, os.path.join(out_dir, f"shifts_{position}.png"),
                 f"{fmt}: shift along u vs a random direction, layer {args.layer}, top-k {args.topk}, N={args.n}, {position} token")
    print(f"[{fmt}] wrote results to {out_dir}")


def main():
    args = parse_args()
    for fmt in args.formats:
        fpath = feature_dirs_path(args.model_id, *FORMATS[fmt], args.layer, root=args.root, experiment=args.experiment)
        if not os.path.exists(fpath):
            print(f"[{fmt}] no feature file at {fpath}; run sbatch run_pyreft.sh yamls/pyreft-feature-dirs.yaml first. Skipping.")
            continue
        run_format(args, fmt)


if __name__ == "__main__":
    main()

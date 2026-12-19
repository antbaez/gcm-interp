import os
import json
import torch
import einops
import pandas as pd
import matplotlib.pyplot as plt
import random
from paths import topk_csv_name, head_scores_path, num_selected

def load_logits(config, data_handler, which_patch, model_handler, scores_dir=None, use_cache=True):
    if scores_dir is None:
        scores_dir = config.get_output_prefix().replace('normalized-results', 'runs')
    logits_path = f"{scores_dir}/{which_patch}"
    # print('Loading logits from:', logits_path)
    all_logits = None

    name = 'probes' if config.args.patch_algo == 'probes' else 'numerator_1'
    if use_cache and os.path.exists(f"{scores_dir}/eval/{name}_{which_patch}.pt"):
        all_logits = torch.load(f"{scores_dir}/eval/{name}_{which_patch}.pt")
    else:
        print('Computing logits afresh from {}.'.format(logits_path))
        if config.args.patch_algo != 'probes':
            for i in range(data_handler.LEN):
                try:
                    with open(head_scores_path(scores_dir, which_patch, i), 'rb') as f:
                        logits = torch.load(f)
                        # print('atp-zero', logits.shape)
                        logits = logits.squeeze().unsqueeze(-1) if 'atp' in config.args.patch_algo else logits
                        all_logits = logits if all_logits is None else torch.cat([all_logits, logits], dim=-1)
                except Exception as e:
                    print(f"Could not load logits from {head_scores_path(scores_dir, which_patch, i)}, skipping this file. ", e)
                    continue

            # print('patcher ', all_logits.shape)
            name = 'numerator_1'
            if 'atp' in config.args.patch_algo:
                # print('all_logits ', all_logits.shape)
                # all_logits = all_logits.sum(dim=1)
                all_logits = einops.reduce(all_logits, 'l (n m) b -> l n b', 'sum', n=model_handler.num_heads)
            if config.args.patch_algo == 'acp':
                # print('all_logits before squeeze ', all_logits.shape)
                all_logits = all_logits.squeeze()
                # print('all_logits after squeeze ', all_logits.shape)
                base_des_post_patch = all_logits[0,...]
                base_undes_post_patch = all_logits[1,...]
                all_logits = (base_undes_post_patch - base_des_post_patch)
                # print('all_logits final ', all_logits.shape)
        else:
            name = 'probes'
            with open(f'{logits_path}.json', 'r') as f:
                raw_logits = json.load(f)
            logits = [[float(head_val) for head_val in layer_dict.values()] for layer_dict in raw_logits.values()]
            all_logits = torch.tensor(logits)
        plot_logit_metrics(config, model_handler, all_logits, name, which_patch)
        os.makedirs(f"{config.get_output_prefix()}/eval_test/", exist_ok=True)
        torch.save(all_logits, f"{config.get_output_prefix()}/eval_test/{name}_{which_patch}.pt")
    return all_logits

def get_top_k_layer_and_head(patches, top_k, patch_algo, scope='global', local_layer=11):
    if isinstance(patches, str):
        patches = torch.load(patches)
    patches = patches.to(torch.float32)
    if patch_algo != 'probes':
        patches = patches.mean(dim=-1)
    num_layers, units = patches.shape[0], patches.shape[1]
    n = num_selected(top_k, units, num_layers, scope)
    if scope == 'local':
        top_values, neuron_indices = patches[local_layer].topk(k=n)
        layer_indices = torch.full_like(neuron_indices, local_layer)
    else:
        top_values, top_indices = patches.reshape(-1).topk(k=n)
        layer_indices = top_indices // units
        neuron_indices = top_indices % units
    df = pd.DataFrame({
        'layer': layer_indices.numpy(),
        'neuron': neuron_indices.numpy(),
        'value': top_values.numpy()
    })
    return df.sort_values(by=['layer', 'neuron'])

def topk_csv_path(config, topk):
    return f"{config.get_output_prefix()}/eval_test/{topk_csv_name(config.args.patch_algo, topk)}"

def units_per_layer(model_config, component):
    return {
        'heads': model_config.num_attention_heads,
        'mlp': model_config.intermediate_size,
        'resid': model_config.hidden_size,
    }[component]


def save_random_topk_csvs(config, model_config):
    os.makedirs(f"{config.get_output_prefix()}/eval_test/", exist_ok=True)
    args = config.args
    units = units_per_layer(model_config, args.component)
    for topk in args.topk_vals:
        path = topk_csv_path(config, topk)
        if os.path.exists(path):
            print(f"Keeping existing random {args.component} units at {path}")
            continue
        df = retrieve_random_k(model_config.num_hidden_layers, units, topk, args.scope, args.local_layer)
        df.to_csv(path, index=False)
        print(f"Saved {len(df)} random {args.component} units ({args.scope}) to {path}")


def save_topk_csvs(config, data_handler, model_handler, which_patch='heads'):
    os.makedirs(f"{config.get_output_prefix()}/eval_test/", exist_ok=True)
    algo = config.args.patch_algo

    if algo == 'random':
        save_random_topk_csvs(config, model_handler.model.config)
        return

    scores_prefix = config.get_scores_prefix()
    if algo == 'probes':
        expected = [f"{scores_prefix}/{which_patch}.json"]
    else:
        expected = [head_scores_path(scores_prefix, which_patch, i) for i in range(0, data_handler.LEN, config.args.batch_size)]
    missing = [f for f in expected if not os.path.exists(f)]
    if missing:
        print(f"WARNING: not writing top-k CSVs, {len(missing)} head-score files are missing (e.g. {missing[0]}). Finish patching first"
              + (" (local scope reads the global run's scores)." if config.args.scope == 'local' else "."))
        return

    logits = load_logits(config, data_handler, which_patch, model_handler, scores_dir=scores_prefix, use_cache=False)
    for topk in config.args.topk_vals:
        path = topk_csv_path(config, topk)
        get_top_k_layer_and_head(logits, topk, algo, config.args.scope, config.args.local_layer).to_csv(path, index=False)
        print(f"Saved top-k heads to {path}")

def retrieve_random_k(num_layers, units, k, scope='global', local_layer=11):
    n = num_selected(k, units, num_layers, scope)
    if scope == 'local':
        selected = [(local_layer, u) for u in random.sample(range(units), n)]
    else:
        selected = [divmod(i, units) for i in random.sample(range(num_layers * units), n)]
    df = pd.DataFrame(selected, columns=['layer', 'neuron'])
    return df.sort_values(by=['layer', 'neuron'])

def plot_logit_metrics(config, model_handler, metric, name, which_patch):
    metric = metric.to(torch.float32)
    if config.args.patch_algo != 'probes':
        metric = metric.mean(dim=-1)

    plt.imshow(metric, cmap="viridis")
    plt.colorbar(label='Indirect Effect size')
    plt.ylabel("Layers")
    plt.xlabel("Heads")
    plt.grid(True)
    titles = {
        "numerator_1": f"Post-patch logit difference: {config.args.base}",
        "probes": f"Probes accuracy between desired and undesired responses {config.args.base}"
    }
    plt.title(titles.get(name, name))
    plt.xticks(ticks=range(model_handler.num_heads))
    plt.yticks(ticks=range(model_handler.model.config.num_hidden_layers))
    plt.tight_layout()
    os.makedirs(f'{config.get_output_prefix()}/eval/', exist_ok=True)
    plt.savefig(f"{config.get_output_prefix()}/eval/{name}_heatmap.png")
    plt.close()

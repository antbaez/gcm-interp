import os
import pyreft
import torch
from tqdm import trange
import torch
from collections import OrderedDict

from pyvene import (
    ConstantSourceIntervention,
    SourcelessIntervention,
    TrainableIntervention,
    DistributedRepresentationIntervention,
)
from transformers.activations import ACT2FN

class LowRankRotateLayer(torch.nn.Module):
    """A linear transformation with orthogonal initialization."""

    def __init__(self, n, m, init_orth=True):
        super().__init__()
        # n > m
        self.weight = torch.nn.Parameter(torch.empty(n, m), requires_grad=True)
        if init_orth:
            torch.nn.init.orthogonal_(self.weight)

    def forward(self, x):
        return torch.matmul(x.to(self.weight.dtype), self.weight)


class SteeringLoreftIntervention(
    SourcelessIntervention,
    TrainableIntervention, 
    DistributedRepresentationIntervention
):
    """
    LoReFT(h) = h + R^T(Wh + b − Rh)

    S is the steering factor N. For S >= 1 the edit is unit-normalised and scaled: h + S * unit(R^T(Wh + b − Rh)).
    With rank 1 that is h ± S·r, and W, b only set the sign, so they get no gradient.
    S = 0 means no normalisation (plain LoReFT, h + R^T(Wh + b − Rh)), not "no intervention"; train and generate with
    the same S convention (reft_train(S=0) for N = 0).
    """
    def __init__(self, **kwargs):
        super().__init__(**kwargs, keep_last_dim=True)
        rotate_layer = LowRankRotateLayer(
            self.embed_dim, kwargs["low_rank_dimension"], init_orth=True)
        self.rotate_layer = torch.nn.utils.parametrizations.orthogonal(rotate_layer)
        self.learned_source = torch.nn.Linear(
            self.embed_dim, kwargs["low_rank_dimension"]).to(
            kwargs["dtype"] if "dtype" in kwargs else torch.bfloat16)
        self.dropout = torch.nn.Dropout(kwargs["dropout"] if "dropout" in kwargs else 0.0)
        self.act_fn = ACT2FN["linear"] if "act_fn" not in kwargs or kwargs["act_fn"] is None else ACT2FN[kwargs["act_fn"]]
        
    def steering_edit(self, base, S):
        rotated_base = self.rotate_layer(base)
        steering_vector = torch.matmul(
            (self.act_fn(self.learned_source(base)) - rotated_base), self.rotate_layer.weight.T
        )
        if S == 0:
            return steering_vector
        eps = 1e-12
        return S * steering_vector / (torch.norm(steering_vector, dim=-1, keepdim=True) + eps)

    def forward(
        self, base, source=None, subspaces=None, S=1, prompt_mask=None
    ):
        # print(f"SteeringLoreftIntervention forward with S={S}")
        # if  S != 1:
        #     print(f"SteeringLoreftIntervention scaling with S={S}")
        steering_vector = self.steering_edit(base, S) # [B, 1, T, D]
        if prompt_mask is not None:
            steering_vector = steering_vector * prompt_mask[:, None, :, None].to(steering_vector.dtype)
        output = base + steering_vector
        return self.dropout(output.to(base.dtype))

    def state_dict(self, *args, **kwargs):
        """
        Overwrite for data-efficiency.
        """
        state_dict = OrderedDict()
        for k, v in self.learned_source.state_dict().items():
            state_dict[k] = v
        state_dict["rotate_layer"] = self.rotate_layer.weight.data
        return state_dict

    def load_state_dict(self, state_dict, *args, **kwargs):
        """
        Overwrite for data-efficiency.
        """
        self.learned_source.load_state_dict(state_dict, strict=False)

        # Caveat: without creating a new layer, it might not work (still not sure why)
        # We have to recreate a layer, and load back the columns.
        overload_w = state_dict["rotate_layer"].to(
            self.learned_source.weight.device)
        overload_w_width = overload_w.shape[-1]
        rotate_layer = LowRankRotateLayer(
            self.embed_dim, overload_w_width, init_orth=True).to(
            self.learned_source.weight.device)
        self.rotate_layer = torch.nn.utils.parametrizations.orthogonal(rotate_layer)
        self.rotate_layer.parametrizations.weight[0].base[:,:overload_w_width] = overload_w
        assert torch.allclose(self.rotate_layer.weight.data, overload_w.data) == True # we must match!
        
        return

class MaskedSteeringLoreftIntervention(SteeringLoreftIntervention):
    """
    LoReFT restricted to the coordinates `dims` of the hooked vector: h[dims] += S * unit(R^T(W h[dims] + b - R h[dims])),
    or the unnormalised h[dims] += R^T(W h[dims] + b - R h[dims]) when S = 0 (see SteeringLoreftIntervention).
    """
    def __init__(self, dims, **kwargs):
        super().__init__(embed_dim=len(dims), **kwargs)
        self.register_buffer("dims", torch.tensor(sorted(dims), dtype=torch.long), persistent=False)

    def forward(
        self, base, source=None, subspaces=None, S=1, prompt_mask=None
    ):
        dims = self.dims.to(base.device)
        selected = base.index_select(-1, dims)
        steering_vector = self.steering_edit(selected, S) # [B, T, d]
        if prompt_mask is not None:
            steering_vector = steering_vector * prompt_mask[:, :, None].to(steering_vector.dtype)
        output = base.clone()
        output[..., dims] = (selected + steering_vector).to(base.dtype)
        return self.dropout(output)


def reft_component(component, layer):
    return {
        'mlp': f"model.layers[{layer}].mlp.down_proj.input",
        'resid': "block_output",
    }[component]


def layer_dims(topk_df):
    groups = {}
    for _, row in topk_df.iterrows():
        groups.setdefault(int(row['layer']), []).append(int(row['neuron']))
    return sorted(groups.items())


def get_reft_layers_config(topk_df, model, component='heads'):
    representations = []
    if component == 'heads':
        for _, row in topk_df.iterrows():
            layer = row['layer']
            representations.append({
                "layer": int(layer),
                "component": "head_attention_value_output",
                "unit": f"h.pos",
                "low_rank_dimension": 1,
                "intervention": SteeringLoreftIntervention(embed_dim=model.config.hidden_size // model.config.num_attention_heads,
                                                         low_rank_dimension=1)
            })
        return pyreft.ReftConfig(representations=representations)
    for layer, dims in layer_dims(topk_df):
        representations.append({
            "layer": layer,
            "component": reft_component(component, layer),
            "unit": "pos",
            "low_rank_dimension": 1,
            "intervention": MaskedSteeringLoreftIntervention(dims=dims, low_rank_dimension=1)
        })
    return pyreft.ReftConfig(representations=representations)

def save_reft_weights(reft_model, topk_df, component, path, **meta):
    if component == 'heads':
        units = [{"layer": int(r['layer']), "head": int(r['neuron'])} for _, r in topk_df.iterrows()]
    else:
        units = [{"layer": layer} for layer, _ in layer_dims(topk_df)]
    interventions = list(reft_model.interventions.items())
    assert len(interventions) == len(units), f"{len(interventions)} interventions for {len(units)} units"
    entries = []
    for (key, iv), unit in zip(interventions, units):
        iv = iv[0] if isinstance(iv, (tuple, list)) else iv
        entry = {"key": key, **unit,
                 "R": iv.rotate_layer.weight.detach().float().cpu(),
                 "W": iv.learned_source.weight.detach().float().cpu(),
                 "b": iv.learned_source.bias.detach().float().cpu()}
        if component != 'heads':
            entry["dims"] = iv.dims.detach().cpu()
        entries.append(entry)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({"component": component, **meta, "interventions": entries}, path)
    print(f"Saved {len(entries)} ReFT interventions to {path}")

def load_reft_weights(reft_model, topk_df, component, path):
    saved = torch.load(path, map_location='cpu')
    if saved["component"] != component:
        raise ValueError(f"{path} holds {saved['component']} interventions, expected {component}")
    entries = saved["interventions"]
    interventions = list(reft_model.interventions.items())
    if len(entries) != len(interventions):
        raise ValueError(f"{path} holds {len(entries)} interventions, the top-k CSV gives {len(interventions)}")
    for (key, iv), entry in zip(interventions, entries):
        iv = iv[0] if isinstance(iv, (tuple, list)) else iv
        if component != 'heads' and not torch.equal(iv.dims.cpu(), entry["dims"]):
            raise ValueError(f"{path}: dims of {entry['key']} do not match the top-k CSV")
        iv.load_state_dict({"weight": entry["W"], "bias": entry["b"], "rotate_layer": entry["R"]})
        if not torch.allclose(iv.rotate_layer.weight.detach().float().cpu(), entry["R"], atol=1e-5):
            raise ValueError(f"{path}: R of {entry['key']} did not load")
    print(f"Loaded {len(entries)} ReFT interventions from {path}")
    return saved

def get_intervention_locations(topk_df, input_ids, component='heads'):
    """
    Helper method for getting intervention locations for specific attention heads + token positions

    input_ids : (batch_size, seq_len)

    returns: (num_interventions, 2, batch_size, seq_len)
    """
    tokens = list(range(input_ids.shape[-1]))
    if component != 'heads':
        return [[tokens] * input_ids.shape[0] for _ in layer_dims(topk_df)]
    heads = []
    for _, row in topk_df.iterrows():
        heads.append(int(row['neuron']))
    return [ # intervention layer
        [ # unit/position layer
            [ # token layer
                [head]
            ] * input_ids.shape[0], # batch layer
            [ # token layer
                tokens
            ] * input_ids.shape[0] # batch layer
        ]
    for head in heads]

def reft_train(
    topk_df, pv_model, cf_data, labels, prompt_mask,
    batch_size=8, lr=0.0001, num_epochs=10, device='cuda', display_bar=True, component='heads', S=1
):
    pv_model.train()
    optimizer = torch.optim.Adam(pv_model.parameters(), lr=lr)

    tolerance = 1e-4       # Minimum loss change to be considered an improvement
    patience = 5        # How many epochs to wait for improvement before stopping
    max_epochs = 500        # Just in case convergence is never reached

    best_loss = float('inf')
    no_improve_epochs = 0
    epoch = 0

    print('Number of samples ', cf_data['input_ids'].shape[0])
    while epoch < max_epochs:
        epoch += 1
        epoch_loss = 0.0
        num_batches = 0

        with trange(0, len(cf_data['input_ids']), batch_size, desc=f'Training (Epoch {epoch})', disable=not display_bar) as progress_bar:
            print('Trange ', progress_bar)
            for batch_index in progress_bar:
                optimizer.zero_grad()

                batch = {
                    'input_ids': cf_data['input_ids'][batch_index:batch_index+batch_size],
                    'attention_mask': cf_data['attention_mask'][batch_index:batch_index+batch_size]
                }

                base_ids = batch['input_ids']
                base_attn_mask = batch['attention_mask']
                base = {
                    'input_ids': base_ids.to(device),
                    'attention_mask': base_attn_mask.to(device)
                }
                batch_labels = labels[batch_index:batch_index+batch_size]
                base_intervention_locations = get_intervention_locations(topk_df, base_ids, component)
                _, cf_outputs = pv_model(
                    base,
                    None,
                    {
                        'sources->base': (
                            None,  # copy from
                            base_intervention_locations  # paste to
                        )
                    },
                    labels=batch_labels.to(device),
                    intervention_additional_kwargs={'prompt_mask': prompt_mask[batch_index:batch_index+batch_size].to(device), 'S': S}
                )

                loss_value = cf_outputs.loss.item()
                epoch_loss += loss_value
                num_batches += 1

                progress_bar.set_postfix({'loss': loss_value})
                cf_outputs.loss.backward()
                optimizer.step()

        avg_loss = epoch_loss / num_batches
        print(f"Epoch {epoch} - Average Loss: {avg_loss:.6f}")

        if avg_loss < best_loss - tolerance:
            best_loss = avg_loss
            no_improve_epochs = 0
        else:
            no_improve_epochs += 1
            if no_improve_epochs >= patience:
                print(f"Stopping early after {epoch} epochs due to convergence.")
                break
    pv_model.train_info = {"epochs": epoch, "final_loss": avg_loss, "best_loss": best_loss}
    return pv_model
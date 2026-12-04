from pathlib import Path
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

# Import the structural attention layers directly from the upstream snapshot.
pmsa_root = Path(__file__).resolve().parents[2] / 'PMSA' / 'PMSA-main'
sys.path.insert(0, str(pmsa_root))
from MOTSP.POMO.MOTSPModel import (
    Feed_Forward_Module, TSP_Encoder, _get_encoding, multi_head_attention, reshape_by_heads,
)


class ObjectiveAdapter(nn.Module):
    """One PMSA preference token for distance, makespan and vehicle count."""

    def __init__(self, embedding_dim):
        super().__init__()
        width = max(1, embedding_dim // 4)
        self.linear = nn.Linear(3, embedding_dim)
        self.graph = nn.Linear(embedding_dim, width)
        self.objective = nn.Embedding(3, width)
        self.single = nn.Linear(width, embedding_dim, bias=False)
        self.pair = nn.Linear(width, embedding_dim, bias=False)
        self.triple = nn.Linear(width, embedding_dim, bias=False)

    def forward(self, pref, nodes):
        context = self.graph(nodes.mean(dim=1))
        distance, makespan, vehicles = self.objective.weight.unbind()
        pair_ids = torch.stack((distance + makespan, distance + vehicles, makespan + vehicles))
        wd, wm, wv = pref.unbind(dim=-1)
        pair_weights = 4 * torch.stack((wd * wm, wd * wv, wm * wv), dim=-1)

        singles = F.relu(context[:, None, :] + self.objective.weight)
        pairs = F.relu(context[:, None, :] + pair_ids / 2)
        triple = F.relu(context + self.objective.weight.mean(dim=0))
        token = self.linear(pref) + self.single((pref[:, :, None] * singles).sum(dim=1))
        token = token + self.pair((pair_weights[:, :, None] * pairs).sum(dim=1))
        return token + (27 * wd * wm * wv)[:, None] * self.triple(triple)


class CVRPEncoder(TSP_Encoder):
    def __init__(self, **model_params):
        super().__init__(**model_params)
        self.embedding_pref = ObjectiveAdapter(model_params['embedding_dim'])

    def forward(self, env, pref):
        batch_size, num_nodes, _ = env.xy.shape
        pref = pref.expand(batch_size, 3)
        depot = env.demand.new_zeros(num_nodes)
        depot[0] = 1
        node_features = torch.cat((env.xy, env.demand[:, :, None],
                                   depot.expand(batch_size, -1)[:, :, None]), dim=-1)
        nodes = self.embedding(node_features)
        token = self.embedding_pref(pref, nodes)
        out = torch.cat((nodes, token[:, None, :]), dim=1)

        # D and M share the physical metric. Only leaving the depot starts a vehicle.
        departure_cost = pref[:, 2, None, None] * depot[:, None] * (1 - depot[None, :])
        edges = torch.stack((env.distance, departure_cost), dim=-1)
        edges = F.pad(self.edge_embedding_proj(edges), (0, 0, 0, 1, 0, 1))
        for layer in self.layers:
            out, edges = layer(out, edges)
        return out


class CVRPModel(nn.Module):
    def __init__(self, **model_params):
        super().__init__()
        params = dict(embedding_dim=128, encoder_layer_num=6, head_num=8,
                      qkv_dim=16, ff_hidden_dim=512, logit_clipping=10)
        params.update(model_params)
        self.model_params = params
        embedding_dim = params['embedding_dim']
        self.head_num = params['head_num']
        attention_dim = self.head_num * params['qkv_dim']
        self.encoder = CVRPEncoder(**params)
        self.context = nn.Linear(embedding_dim + 4, embedding_dim)
        self.Wq = nn.Linear(embedding_dim, attention_dim, bias=False)
        self.Wk = nn.Linear(embedding_dim, attention_dim, bias=False)
        self.Wv = nn.Linear(embedding_dim, attention_dim, bias=False)
        self.multi_head_combine = nn.Linear(attention_dim, embedding_dim)
        self.feed_forward = Feed_Forward_Module(**params)

    def pre_forward(self, env, pref):
        encoded = self.encoder(env, pref)
        self.k = reshape_by_heads(self.Wk(encoded), self.head_num)
        self.v = reshape_by_heads(self.Wv(encoded), self.head_num)
        # The glimpse attends to the preference token, but the pointer cannot select it.
        self.nodes = encoded[:, :-1]
        self.pointer_key = self.nodes.transpose(1, 2)

    def forward(self, env, greedy=False):
        batch_size = env.xy.size(0)
        if env.step_count < 2:
            if env.step_count == 0:
                selected = torch.zeros(batch_size, env.pomo_size, dtype=torch.long,
                                       device=env.xy.device)
            else:
                selected = torch.arange(1, env.pomo_size + 1, device=env.xy.device)
                selected = selected.expand(batch_size, -1)
            return selected, env.xy.new_ones(selected.shape)

        last_node = _get_encoding(self.nodes, env.current_node)
        state = torch.stack((env.load, env.route_length, env.max_length,
                             env.remaining_demand), dim=-1)
        context = self.context(torch.cat((last_node, state), dim=-1))
        q = reshape_by_heads(self.Wq(context), self.head_num)
        glimpse_mask = F.pad(env.ninf_mask, (0, 1), value=0)
        glimpse, _ = multi_head_attention(q, self.k, self.v, rank3_ninf_mask=glimpse_mask)
        query = context + self.multi_head_combine(glimpse)
        query = query + self.feed_forward(query)
        scores = torch.matmul(query, self.pointer_key) / self.nodes.size(-1) ** 0.5
        logits = self.model_params['logit_clipping'] * torch.tanh(scores)
        probs = F.softmax(logits + env.ninf_mask, dim=-1)
        if greedy:
            selected = probs.argmax(dim=-1)
        else:
            selected = probs.reshape(-1, probs.size(-1)).multinomial(1).view(batch_size, -1)
        return selected, probs.gather(-1, selected[:, :, None]).squeeze(-1)

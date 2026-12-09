"""Objective conditioning for the WE-CA encoder and POMO decoder."""
import sys
from copy import deepcopy
from pathlib import Path

import torch
from torch import nn


POMO = Path(__file__).resolve().parents[1] / 'WE-CA/WE-CA/MOCVRP/POMO'
sys.path[:0] = [str(POMO), str(POMO.parent), str(POMO.parents[1])]
from MOCVRPEnv import CVRPEnv
from MOCVRPModel import CVRPModel, FiLM, _get_encoding, multi_head_attention, reshape_by_heads


ENCODERS = ('original', 'dual_summary')
DECODERS = ('original', 'history', 'dual', 'dual_history', 'dual_equal', 'anchor', 'conflict')
HISTORY_DECODERS = ('history', 'dual_history', 'dual_equal')


def adapter(dim):
    layers = nn.Sequential(nn.Linear(dim, dim // 4), nn.ReLU(), nn.Linear(dim // 4, dim))
    nn.init.zeros_(layers[-1].weight)
    nn.init.zeros_(layers[-1].bias)
    return layers


class ObjectiveEncoder(nn.Module):
    def __init__(self, encoder, variant, mode='original'):
        super().__init__()
        self.embedding_depot = encoder.embedding_depot
        self.embedding_node = encoder.embedding_node
        self.embedding_pref = encoder.embedding_pref
        self.layers = encoder.layers
        self.variant = variant
        dim = self.embedding_node.out_features
        if variant == 'task':
            self.task_endpoint_width = 0.05
            self.task_embedding = nn.Parameter(torch.zeros(3, dim))
        elif variant == 'po':
            self.distance_adapter = adapter(dim)
            self.makespan_adapter = adapter(dim)
            self.joint_adapter = adapter(dim)
        else:
            raise ValueError(f'Unknown encoder variant: {variant}')
        self.summary_queries = None
        if mode == 'dual_summary':
            self.summary_queries = nn.Parameter(torch.randn(2, dim))
            self.summary_film = FiLM(dim, dim)
            nn.init.zeros_(self.summary_film.gb_weights.weight)

    def forward(self, depot_xy, node_xy_demand, pref):
        depot = self.embedding_depot(depot_xy)
        wd, wm = pref.unbind()
        if self.variant == 'task':
            # Bin only the task ID. WE-CA still receives the sampled preference.
            width = self.task_endpoint_width
            task = torch.where(wm <= width, 0, torch.where(wd <= width, 1, 2))
            depot = depot + self.task_embedding[task]
        nodes = torch.cat((depot, self.embedding_node(node_xy_demand)), dim=1)
        if self.variant == 'po':
            physical_nodes = nodes
            nodes = (nodes + wd * self.distance_adapter(nodes) + wm * self.makespan_adapter(nodes)
                     + (4 * wd * wm) * self.joint_adapter(nodes))
            if self.summary_queries is not None:
                # The two queries read the depot and customers once per graph.
                scores = self.summary_queries @ physical_nodes.transpose(1, 2)
                attention = (scores / physical_nodes.size(-1)**0.5).softmax(dim=-1)
                summaries = attention @ physical_nodes
                context = (pref @ summaries).unsqueeze(1)
                nodes = nodes + self.summary_film(context, nodes)

        # WE-CA's native preference token and its FiLM attention layers.
        embedded_pref = self.embedding_pref(pref)[None, None, :].expand(nodes.size(0), 1, -1)
        out = torch.cat((nodes, embedded_pref), dim=1)
        for layer in self.layers:
            out = layer(out)
        return out


class RouteHistoryEnv(CVRPEnv):
    def reset(self):
        result = super().reset()
        self.step_state.current_route_length = torch.zeros_like(self.load)
        self.step_state.longest_closed_route = torch.zeros_like(self.load)
        return result

    def step(self, selected):
        state = self.step_state
        if self.current_node is not None:
            last_xy = self.depot_node_xy[self.BATCH_IDX, self.current_node]
            next_xy = self.depot_node_xy[self.BATCH_IDX, selected]
            length = state.current_route_length + (next_xy - last_xy).norm(dim=-1)
            at_depot = selected == 0
            state.longest_closed_route = torch.where(
                at_depot, torch.maximum(length, state.longest_closed_route), state.longest_closed_route)
            state.current_route_length = length.masked_fill(at_depot, 0)
        return super().step(selected)


def make_env(decoder='original', **env_params):
    env_class = RouteHistoryEnv if decoder in HISTORY_DECODERS else CVRPEnv
    return env_class(**env_params)


def query_residual(input_dim, output_dim):
    layers = nn.Sequential(nn.Linear(input_dim, 16, bias=False), nn.Linear(16, output_dim, bias=False))
    nn.init.zeros_(layers[-1].weight)
    return layers


class AnchorLinear(nn.Module):
    def __init__(self, projection):
        super().__init__()
        self.center = projection
        self.distance = deepcopy(projection)
        self.makespan = deepcopy(projection)

    def select(self, distance_side, amount):
        endpoint = self.distance if distance_side else self.makespan
        if amount == 0 or amount == 1:
            # Only the selected anchor participates in the optimizer update.
            layer = self.center if amount == 0 else endpoint
            self.effective = (layer.weight, layer.bias)
        else:
            weight = torch.lerp(self.center.weight, endpoint.weight, amount)
            bias = (torch.lerp(self.center.bias, endpoint.bias, amount)
                    if self.center.bias is not None else None)
            self.effective = (weight, bias)

    def forward(self, x):
        return torch.nn.functional.linear(x, *self.effective)


class AnchorModel(CVRPModel):
    projections = ('Wq_last', 'Wk', 'Wv', 'multi_head_combine')

    def __init__(self, encoder, **model_params):
        super().__init__(**model_params)
        self.encoder = ObjectiveEncoder(self.encoder, 'po', encoder)
        for name in self.projections:
            setattr(self.decoder, name, AnchorLinear(getattr(self.decoder, name)))

    def pre_forward(self, reset_state, pref):
        wd, wm = pref.tolist()
        # For normalized preferences the endpoint weight is |wd-wm|, the rest is central.
        for name in self.projections:
            getattr(self.decoder, name).select(wd >= wm, abs(wd - wm))
        super().pre_forward(reset_state, pref)


class ObjectiveModel(CVRPModel):
    def __init__(self, decoder, encoder='original', **model_params):
        super().__init__(**model_params)
        self.encoder = ObjectiveEncoder(self.encoder, 'po', encoder)
        self.decoder_mode = decoder
        in_dim = self.decoder.Wq_last.in_features
        out_dim = self.decoder.Wq_last.out_features
        if decoder == 'history':
            self.history_query = nn.Linear(2, out_dim, bias=False)
            nn.init.zeros_(self.history_query.weight)
        elif decoder == 'conflict':
            dim = self.decoder.multi_head_combine.out_features
            self.conflict_queries = nn.ModuleList(nn.Linear(dim, 16, bias=False) for _ in range(2))
            self.conflict_keys = nn.ModuleList(nn.Linear(dim, 16, bias=False) for _ in range(2))
            for key in self.conflict_keys:
                nn.init.zeros_(key.weight)
        else:
            self.distance_query = query_residual(in_dim, out_dim)
            self.makespan_query = query_residual(in_dim + (2 if decoder in HISTORY_DECODERS else 0), out_dim)

    def pre_forward(self, reset_state, pref):
        super().pre_forward(reset_state, pref)
        # One weight vector per rollout. Decide which attention to run only once.
        self.weights = (0.5, 0.5) if self.decoder_mode == 'dual_equal' else pref.tolist()
        if self.decoder_mode == 'conflict':
            nodes = self.encoded_nodes[:, :-1].detach()  # includes depot, excludes preference token
            self.active_heads = [(w, query, key(nodes).transpose(1, 2))
                                 for w, query, key in zip(self.weights, self.conflict_queries, self.conflict_keys) if w]

    def probabilities(self, state, last, split_grad=False):
        decoder = self.decoder
        x = torch.cat((last, state.load[:, :, None]), dim=-1)
        base = decoder.Wq_last(x)
        mask = torch.nn.functional.pad(state.ninf_mask, (0, 1))  # WE-CA preference token is visible

        def read(query):
            heads = reshape_by_heads(query, head_num=self.model_params['head_num'])
            return multi_head_attention(heads, decoder.k, decoder.v, rank3_ninf_mask=mask)

        if self.decoder_mode in HISTORY_DECODERS:
            history = torch.stack((state.current_route_length, state.longest_closed_route), dim=-1)
        if self.decoder_mode == 'history':
            context = read(base + self.history_query(history))
        elif self.decoder_mode == 'conflict':
            context = read(base)
        else:
            wd, wm = self.weights
            if wd:
                context = read(base + self.distance_query(x))
            if wm:
                m_input = torch.cat((x, history), dim=-1) if self.decoder_mode in HISTORY_DECODERS else x
                m_context = read(base + self.makespan_query(m_input))
                context = torch.lerp(context, m_context, wm) if wd else m_context

        context = decoder.multi_head_combine(context)
        score = torch.matmul(context, decoder.single_head_key)
        scaled = score / self.model_params['sqrt_embedding_dim']

        def distribution(score):
            logits = self.model_params['logit_clipping'] * score.tanh()
            return (logits + state.ninf_mask).softmax(dim=-1)

        if self.decoder_mode == 'conflict':
            residual = sum(w * (query(context.detach()) @ keys) / keys.size(1)**0.5
                           for w, query, keys in self.active_heads)
            if split_grad:
                # Same policy and sampled action; only the residual's gradient differs.
                return distribution(scaled + residual), distribution(scaled + residual.detach())
            scaled = scaled + residual
        return distribution(scaled)

    def forward(self, state):
        split_grad = self.training and self.decoder_mode == 'conflict'
        if state.selected_count < 2:
            selected, prob = super().forward(state)
            return selected, prob.unsqueeze(-1).expand(*prob.shape, 2) if split_grad else prob
        last = _get_encoding(self.encoded_nodes, state.current_node)
        probs = self.probabilities(state, last, split_grad=split_grad)
        if split_grad:
            probs, trunk_probs = probs
        if self.training or self.model_params['eval_type'] == 'softmax':
            while True:
                with torch.no_grad():
                    selected = probs.flatten(0, 1).multinomial(1).view_as(state.current_node)
                prob = probs[state.BATCH_IDX, state.POMO_IDX, selected]
                if (prob != 0).all():
                    if split_grad:
                        trunk_prob = trunk_probs[state.BATCH_IDX, state.POMO_IDX, selected]
                        prob = torch.stack((prob, trunk_prob), dim=-1)
                    return selected, prob
        return probs.argmax(dim=-1), None


def action_probs(model, state):
    last = _get_encoding(model.encoded_nodes, state.current_node)
    if isinstance(model, ObjectiveModel):
        return model.probabilities(state, last)
    return model.decoder(last, state.load, ninf_mask=state.ninf_mask)


def make_model(variant, decoder='original', encoder='original', omit_adapter=False, **model_params):
    if encoder not in ENCODERS or (encoder != 'original' and variant != 'po'):
        raise ValueError(f'Unsupported {variant=} with {encoder=}')
    if decoder != 'original':
        if variant != 'po' or decoder not in DECODERS:
            raise ValueError(f'Unsupported {variant=} with {decoder=}')
        if decoder == 'anchor':
            return AnchorModel(encoder, **model_params)
        return ObjectiveModel(decoder, encoder, **model_params)
    model = CVRPModel(**model_params)
    if variant != 'boundary' and not omit_adapter:
        model.encoder = ObjectiveEncoder(model.encoder, variant, encoder)
    return model

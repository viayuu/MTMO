import torch
import torch.nn as nn
import torch.nn.functional as F


class TSPModel(nn.Module):

    def __init__(self, **model_params):
        super().__init__()
        self.model_params = model_params

        self.encoder = TSP_Encoder(**model_params)
        self.decoder = TSP_Decoder(**model_params)
        self.encoded_nodes = None
        # shape: (batch, problem, EMBEDDING_DIM)

    def pre_forward(self, reset_state, pref,x_edges_values):
        self.encoded_nodes = self.encoder(reset_state.problems, pref, x_edges_values)
        # shape: (batch, problem, EMBEDDING_DIM)
        self.decoder.set_kv(self.encoded_nodes)

    def forward(self, state, route=None, return_probs=False, selected_count=None):
        batch_size = state.BATCH_IDX.size(0)
        pomo_size = state.BATCH_IDX.size(1)

        if state.current_node is None:
            selected = torch.arange(pomo_size)[None, :].expand(batch_size, pomo_size)
            prob = torch.ones(size=(batch_size, pomo_size))
            if return_probs:
                probs = torch.ones(size=(batch_size, pomo_size, self.encoded_nodes.size(1)))

            encoded_first_node = _get_encoding(self.encoded_nodes, selected)
            # shape: (batch, pomo, embedding)
            self.decoder.set_q1(encoded_first_node)

        else:
            encoded_last_node = _get_encoding(self.encoded_nodes, state.current_node)
            # shape: (batch, pomo, embedding)
            probs = self.decoder(encoded_last_node, ninf_mask=state.ninf_mask)
            # shape: (batch, pomo, problem)

            if route is None:
                if self.training or self.model_params['eval_type'] == 'softmax':
                    selected = probs.reshape(batch_size * pomo_size, -1).multinomial(1) \
                        .squeeze(dim=1).reshape(batch_size, pomo_size)
                    # shape: (batch, pomo)

                    prob = probs[state.BATCH_IDX, state.POMO_IDX, selected] \
                        .reshape(batch_size, pomo_size)
                    # shape: (batch, pomo)

                else:
                    selected = probs.argmax(dim=2)
                    # shape: (batch, pomo)
                    prob = None
            else:
                selected = route[:, :, selected_count].reshape(batch_size, pomo_size).long()
                prob = probs[state.BATCH_IDX, state.POMO_IDX, selected].reshape(batch_size, pomo_size)

        if return_probs:
            return selected, prob, probs
        return selected, prob

def _get_encoding(encoded_nodes, node_index_to_pick):
    # encoded_nodes.shape: (batch, problem, embedding)
    # node_index_to_pick.shape: (batch, pomo)

    batch_size = node_index_to_pick.size(0)
    pomo_size = node_index_to_pick.size(1)
    embedding_dim = encoded_nodes.size(2)

    gathering_index = node_index_to_pick[:, :, None].expand(batch_size, pomo_size, embedding_dim)
    # shape: (batch, pomo, embedding)

    picked_nodes = encoded_nodes.gather(dim=1, index=gathering_index)
    # shape: (batch, pomo, embedding)

    return picked_nodes


########################################
# ENCODER
########################################

class TSP_Encoder(nn.Module):
    def __init__(self, **model_params):
        super().__init__()
        self.model_params = model_params
        embedding_dim = self.model_params['embedding_dim']
        encoder_layer_num = self.model_params['encoder_layer_num']
        head_num = self.model_params['head_num'] 

        self.embedding_pref = nn.Linear(2, embedding_dim)
        self.embedding = nn.Linear(4, embedding_dim)
                 
        self.layers = nn.ModuleList([EncoderLayer(**model_params) for _ in range(encoder_layer_num)])

        self.edge_embedding_proj = nn.Sequential(
            nn.Linear(2, embedding_dim // 2),
            nn.ReLU(),
            nn.Linear(embedding_dim // 2, head_num) 
        )

    def forward(self, data, pref, x_edges_values):
        # pref: [B, 2] -> [B, 1, 128]
        embedded_pref = self.embedding_pref(pref)[None, None, :].repeat(data.shape[0], 1, 1)
        # data: [B, N, 4] -> [B, N, 128]
        embedded_input = self.embedding(data) 
        # out: [B, N+1, 128]
        out = torch.cat((embedded_input, embedded_pref), dim=1) 

        struc_feat = self.edge_embedding_proj(x_edges_values) 
        biased_feat = struc_feat 
        edge_stream = biased_feat.permute(0, 3, 1, 2)
        edge_stream = F.pad(edge_stream, (0, 1, 0, 1), value=0)
        edge_stream = edge_stream.permute(0, 2, 3, 1)
        for layer in self.layers:
            out, edge_stream = layer(
                input1=out, 
                edge_stream=edge_stream
            )

        return out


class FiLM(nn.Module):
    """ Feature-wise Linear Modulation (FiLM) layer"""

    def __init__(self, input_size, output_size):
        """
        :param input_size: feature size of x_cond
        :param output_size: feature size of x_to_film
        """
        super(FiLM, self).__init__()
        self.input_size = input_size
        self.output_size = output_size
        film_output_size = self.output_size * 2
        self.gb_weights = nn.Linear(self.input_size, film_output_size, bias=False)

    def forward(self, x_cond, x_to_film):
        gb = self.gb_weights(x_cond)
        gamma, beta = torch.chunk(gb, 2, dim=-1)
        out = gamma * x_to_film + beta
        return out

class EncoderLayer(nn.Module):
    def __init__(self, **model_params):
        super().__init__()
        self.model_params = model_params
        embedding_dim = self.model_params['embedding_dim'] 
        head_num = self.model_params['head_num']           
        qkv_dim = self.model_params['qkv_dim']

        self.Wq = nn.Linear(embedding_dim, head_num * qkv_dim, bias=False)
        self.Wk = nn.Linear(embedding_dim, head_num * qkv_dim, bias=False)
        self.Wv = nn.Linear(embedding_dim, head_num * qkv_dim, bias=False)
        self.multi_head_combine = nn.Linear(head_num * qkv_dim, embedding_dim)
        self.addAndNormalization1 = Add_And_Normalization_Module(**model_params)
        self.feedForward = Feed_Forward_Module(**model_params)
        self.addAndNormalization2 = Add_And_Normalization_Module(**model_params)
        self.node_conditional_alignment = FiLM(embedding_dim, embedding_dim)

        self.pref_compress_proj = nn.Linear(embedding_dim, head_num)
        edge_dim = head_num 
        self.edge_to_bias_proj = nn.Linear(edge_dim, head_num)
        self.attn_weights_to_edge_proj = nn.Linear(head_num, edge_dim)
        self.edge_norm1 = nn.LayerNorm(edge_dim)
        self.edge_norm2 = nn.LayerNorm(edge_dim)
        self.edge_ffn_light = nn.Sequential(
            nn.Linear(edge_dim, edge_dim * 2),
            nn.ReLU(),
            nn.Linear(edge_dim * 2, edge_dim)
        )

    def forward(self, input1, edge_stream):
        # input1: (B, N, 128)
        # edge_stream: (B, N, N, 8)
        
        # --- Node Process ---
        input = input1.clone()
        input[:, :-1] = self.node_conditional_alignment(
            x_cond=input1[:, -1, None].repeat(1, input1.shape[1] - 1, 1), 
            x_to_film=input1[:, :-1]
        )
        pref_emb=self.pref_compress_proj(input1[:, -1:])
        edge_stream=edge_stream *pref_emb.unsqueeze(1)
        head_num = self.model_params['head_num']
        q = reshape_by_heads(self.Wq(input), head_num=head_num)
        k = reshape_by_heads(self.Wk(input), head_num=head_num)
        v = reshape_by_heads(self.Wv(input), head_num=head_num)

        # --- 2. Generate Bias ---
        # bias: (B, N, N, 8) -> linear -> permute -> (B, 8, N, N)
        bias = self.edge_to_bias_proj(edge_stream).permute(0, 3, 1, 2) 
        # --- 3. Attention ---
        out_concat, attn_weights = multi_head_attention(q, k, v, attn_bias=bias)

        # --- 4. Node Update ---
        multi_head_out = self.multi_head_combine(out_concat)
        out1 = self.addAndNormalization1(input1, multi_head_out)
        out2 = self.feedForward(out1)
        out3 = self.addAndNormalization2(out1, out2)

        # --- 5. Edge Update ---
        
        # attn_weights: (B, Head, N, N) -> permute -> (B, N, N, Head)
        attn_weights_permuted = attn_weights.permute(0, 2, 3, 1)
        edge_update_signal = self.attn_weights_to_edge_proj(attn_weights_permuted)
        
        # Residual + Norm
        edge_mid = self.edge_norm1(edge_stream + edge_update_signal)
        
        # FFN
        edge_ffn_out = self.edge_ffn_light(edge_mid)
        next_edge_stream = self.edge_norm2(edge_mid + edge_ffn_out)

        return out3, next_edge_stream


########################################
# DECODER
########################################

class TSP_Decoder(nn.Module):
    def __init__(self, **model_params):
        super().__init__()
        self.model_params = model_params
        embedding_dim = self.model_params['embedding_dim']
        head_num = self.model_params['head_num']
        qkv_dim = self.model_params['qkv_dim']

        self.Wq_first = nn.Linear(embedding_dim, head_num * qkv_dim, bias=False)
        self.Wq_last = nn.Linear(embedding_dim, head_num * qkv_dim, bias=False)
        self.Wk = nn.Linear(embedding_dim, head_num * qkv_dim, bias=False)
        self.Wv = nn.Linear(embedding_dim, head_num * qkv_dim, bias=False)

        self.multi_head_combine = nn.Linear(head_num * qkv_dim, embedding_dim)

        self.k = None  # saved key, for multi-head attention
        self.v = None  # saved value, for multi-head_attention
        self.single_head_key = None  # saved, for single-head attention
        self.q_first = None  # saved q1, for multi-head attention

        self.feedForward=Feed_Forward_Module(**model_params)

    def set_kv(self, encoded_nodes):
        # encoded_nodes.shape: (batch, problem, embedding)
        head_num = self.model_params['head_num']

        self.k = reshape_by_heads(self.Wk(encoded_nodes), head_num=head_num)
        self.v = reshape_by_heads(self.Wv(encoded_nodes), head_num=head_num)

        # shape: (batch, head_num, pomo, qkv_dim)
        self.single_head_key = encoded_nodes[:, :-1].transpose(1, 2)
        # shape: (batch, embedding, problem)

    def set_q1(self, encoded_q1):
        # encoded_q.shape: (batch, n, embedding)  # n can be 1 or pomo
        head_num = self.model_params['head_num']

        self.q_first = reshape_by_heads(self.Wq_first(encoded_q1), head_num=head_num)
        # shape: (batch, head_num, n, qkv_dim)

    def forward(self, encoded_last_node, ninf_mask):
        # encoded_last_node.shape: (batch, pomo, embedding)
        # ninf_mask.shape: (batch, pomo, problem)

        embedding_dim = self.model_params['embedding_dim']
        head_num = self.model_params['head_num']
        qkv_dim = self.model_params['qkv_dim']

        head_num = self.model_params['head_num']

        #  Multi-Head Attention
        #######################################################
        q_last = reshape_by_heads(self.Wq_last(encoded_last_node), head_num=head_num)

        q = self.q_first + q_last
        # shape: (batch, head_num, pomo, qkv_dim)

        out_concat, _ = multi_head_attention(q, self.k, self.v, rank3_ninf_mask=torch.cat((ninf_mask, torch.zeros(ninf_mask.shape[0], ninf_mask.shape[1], 1)), dim=-1))
        # shape: (batch, pomo, head_num*qkv_dim)

        mh_atten_out = self.multi_head_combine(out_concat)
        batch = q.size(0)
        head_num = q.size(1)
        n = q.size(2)
        key_dim = q.size(3)
        q0 = q.transpose(1, 2)  # shape: (batch, n, head_num, key_dim)
        q0 = q0.reshape(batch, n, head_num * key_dim)
        #  Single-Head Attention, for probability calculation
        #######################################################
        mh_atten_out = mh_atten_out + q0 
        mh_atten_out = mh_atten_out + self.feedForward(mh_atten_out)
        #  Single-Head Attention, for probability calculation
        #######################################################
        score = torch.matmul(mh_atten_out, self.single_head_key)
        # shape: (batch, pomo, problem)

        sqrt_embedding_dim = self.model_params['sqrt_embedding_dim']
        logit_clipping = self.model_params['logit_clipping']

        score_scaled = score / sqrt_embedding_dim
        # shape: (batch, pomo, problem)

        score_clipped = logit_clipping * torch.tanh(score_scaled)

        score_masked = score_clipped + ninf_mask

        probs = F.softmax(score_masked, dim=2)
        # shape: (batch, pomo, problem)

        return probs


########################################
# NN SUB CLASS / FUNCTIONS
########################################

def reshape_by_heads(qkv, head_num):
    # q.shape: (batch, n, head_num*key_dim)   : n can be either 1 or PROBLEM_SIZE

    batch_s = qkv.size(0)
    n = qkv.size(1)

    q_reshaped = qkv.reshape(batch_s, n, head_num, -1)
    # shape: (batch, n, head_num, key_dim)

    q_transposed = q_reshaped.transpose(1, 2)
    # shape: (batch, head_num, n, key_dim)

    return q_transposed


def multi_head_attention(q, k, v, rank2_ninf_mask=None, rank3_ninf_mask=None, attn_bias=None):
    # q shape: (batch, head_num, n, key_dim)
    # k, v shape: (batch, head_num, problem, key_dim)


    batch_s = q.size(0)
    head_num = q.size(1)
    n = q.size(2)
    key_dim = q.size(3)

    input_s = k.size(2)

    score = torch.matmul(q, k.transpose(2, 3))
    # shape: (batch, head_num, n, problem)
    
    score_scaled = score / torch.sqrt(torch.tensor(key_dim, dtype=torch.float))
    
    if attn_bias is not None:      
        score_scaled = score_scaled + attn_bias

    if rank2_ninf_mask is not None:
        score_scaled = score_scaled + rank2_ninf_mask[:, None, None, :].expand(batch_s, head_num, n, input_s)
    if rank3_ninf_mask is not None:
        score_scaled = score_scaled + rank3_ninf_mask[:, None, :, :].expand(batch_s, head_num, n, input_s)

    weights = nn.Softmax(dim=3)(score_scaled)
    # shape: (batch, head_num, n, problem)
    out = torch.matmul(weights, v)
    # shape: (batch, head_num, n, key_dim)

    out_transposed = out.transpose(1, 2)
    # shape: (batch, n, head_num, key_dim)

    out_concat = out_transposed.reshape(batch_s, n, head_num * key_dim)
    # shape: (batch, n, head_num*key_dim)

    return out_concat, weights


class Add_And_Normalization_Module(nn.Module):
    def __init__(self, **model_params):
        super().__init__()
        embedding_dim = model_params['embedding_dim']
        self.norm = nn.InstanceNorm1d(embedding_dim, affine=True, track_running_stats=False)

    def forward(self, input1, input2):
        # input.shape: (batch, problem, embedding)

        added = input1 + input2
        # shape: (batch, problem, embedding)

        transposed = added.transpose(1, 2)
        # shape: (batch, embedding, problem)

        normalized = self.norm(transposed)
        # shape: (batch, embedding, problem)

        back_trans = normalized.transpose(1, 2)
        # shape: (batch, problem, embedding)

        return back_trans


class Feed_Forward_Module(nn.Module):
    def __init__(self, **model_params):
        super().__init__()
        embedding_dim = model_params['embedding_dim']
        ff_hidden_dim = model_params['ff_hidden_dim']

        self.W1 = nn.Linear(embedding_dim, ff_hidden_dim)
        self.W2 = nn.Linear(ff_hidden_dim, embedding_dim)

    def forward(self, input1):
        # input.shape: (batch, problem, embedding)

        return self.W2(F.relu(self.W1(input1)))
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.weight_norm import weight_norm
from torch_geometric.nn import GCNConv



# ════════════════════════════════════════════════════════════════
# Shared building-block modules
# ════════════════════════════════════════════════════════════════
class FeatureEncoder(nn.Module):
    def __init__(self, in_dim, out_dim, dropout=0.3):
        super().__init__()
        self.fc = nn.Linear(in_dim, out_dim)
        self.bn = nn.BatchNorm1d(out_dim)
        self.ln = nn.LayerNorm(out_dim)
        self.dp = dropout
    def forward(self, x):
        return F.dropout(self.ln(self.bn(F.relu(self.fc(x)))),
                         self.dp, self.training)


# ════════════════════════════════════════════════════════════════
# RGCN encoder (with optional intermediate-embedding return)
# ════════════════════════════════════════════════════════════════
class RGCNLayer(nn.Module):
    def __init__(self, in_d, out_d, nr, dp=0.3):
        super().__init__()
        self.nr = nr; self.dp = dp
        self.W  = nn.Parameter(torch.Tensor(nr, in_d, out_d))
        self.Ws = nn.Linear(in_d, out_d, bias=True)
        self.bn = nn.BatchNorm1d(out_d)
        self.ln = nn.LayerNorm(out_d)
        nn.init.xavier_uniform_(self.W.data)
    def forward(self, h, eis, nms):
        agg = self.Ws(h)
        for r in range(self.nr):
            ei, nm = eis[r], nms[r]
            if ei.shape[1] == 0: continue
            msg = (h[ei[0]] @ self.W[r]) * nm.unsqueeze(1)
            agg = agg.index_add(0, ei[1], msg)
        return F.dropout(self.ln(self.bn(F.relu(agg))),
                         self.dp, self.training)


class RGCN(nn.Module):
    def __init__(self, in_d, hd, nr, nl=2, dp=0.3):
        super().__init__()
        dims = [in_d] + [hd]*nl
        self.layers = nn.ModuleList(
            [RGCNLayer(dims[i], dims[i+1], nr, dp) for i in range(nl)])

    def forward(self, h, eis, nms, return_all=False):
        """
        Parameters
        ----------
        return_all : bool
            If True, return (final_h, [h_layer0, h_layer1, …]) where
            h_layer0 is the *input* to the first layer (pre-convolution)
            and subsequent entries are the outputs of each layer.
        """
        hiddens = [h]               # layer-0 = input embedding
        for layer in self.layers:
            h = layer(h, eis, nms)
            hiddens.append(h)
        if return_all:
            return h, hiddens       # hiddens[0]=pre-RGCN, hiddens[k]=after layer k
        return h


# ════════════════════════════════════════════════════════════════
# Attention gate between RGCN output and DistMult / ComplEx
# ════════════════════════════════════════════════════════════════
class RGCNDecoderAttention(nn.Module):
    """Per-dimension attention gate for interpretability (HIN-MTDTI style).

    Given head embedding h and tail embedding t from the RGCN, produces a
    soft gate  α ∈ (0,1)^d  that weights each embedding dimension before
    it is passed to the decoder.

    α = σ(W_h · h  +  W_t · t  +  b)

    Returns
    -------
    h_gated : Tensor  (N, d)  – h * α
    t_gated : Tensor  (N, d)  – t * α
    attn    : Tensor  (N, d)  – the gate α itself (for visualization)
    """
    def __init__(self, dim):
        super().__init__()
        self.Wh = nn.Linear(dim, dim, bias=False)
        self.Wt = nn.Linear(dim, dim, bias=False)
        self.b  = nn.Parameter(torch.zeros(dim))

    def forward(self, h, t):
        attn    = torch.sigmoid(self.Wh(h) + self.Wt(t) + self.b)
        return h * attn, t * attn, attn


# ════════════════════════════════════════════════════════════════
# Homoscedastic uncertainty multi-task loss weighting
# Kendall et al. "Multi-Task Learning Using Uncertainty to Weigh
# Losses for Scene Geometry and Semantics", CVPR 2018.
# ════════════════════════════════════════════════════════════════
class UncertaintyWeighting(nn.Module):
    """Learns per-task log-variance σ_i² to balance n_tasks losses.

    L_total = Σ_i  [ exp(−s_i) · L_i  +  s_i ]
    where  s_i = log σ_i²  is a trainable scalar (initialised to 0).

    Interpretation:
      - Large σ_i  →  low weight on task i  (noisy / less informative)
      - Small σ_i  →  high weight on task i
    The regulariser +s_i prevents σ_i → ∞.
    """
    def __init__(self, n_tasks: int = 3):
        super().__init__()
        # log_vars[0]=DTI, [1]=DDI, [2]=TTI
        self.log_vars = nn.Parameter(torch.zeros(n_tasks))

    def forward(self, *losses):
        """losses: sequence of scalar tensors, one per task."""
        total = sum(
            torch.exp(-self.log_vars[i]) * loss + self.log_vars[i]
            for i, loss in enumerate(losses)
        )
        return total

    @torch.no_grad()
    def effective_weights(self):
        """Return exp(−log_var) as a plain numpy array for logging."""
        return torch.exp(-self.log_vars).cpu().numpy()


# ════════════════════════════════════════════════════════════════
# Decoder: DistMult and ComplEx
# ════════════════════════════════════════════════════════════════
class DistMult(nn.Module):
    def __init__(self, dim, nr, task="classification"):
        super().__init__()
        self.task = task
        self.W    = nn.Parameter(torch.Tensor(nr, dim))
        nn.init.xavier_uniform_(self.W.unsqueeze(0))
    def forward(self, h, t, r):
        s = (h * self.W[r] * t).sum(dim=1)
        # Apply sigmoid only for classification. Regression targets are on their original scale.
        if self.task == "classification":
            return torch.sigmoid(s)
        return s


class ComplEx(nn.Module):
    def __init__(self, dim, nr, task="classification"):
        super().__init__()
        assert dim % 2 == 0, "HIDDEN_DIM must be even for ComplEx"
        self.task = task
        hd = dim // 2
        self.W_re = nn.Parameter(torch.Tensor(nr, hd))
        self.W_im = nn.Parameter(torch.Tensor(nr, hd))
        nn.init.xavier_uniform_(self.W_re)
        nn.init.xavier_uniform_(self.W_im)
    def _raw_score(self, h, t, r):
        hd   = self.W_re.shape[1]
        h_re = h[:, :hd]; h_im = h[:, hd:]
        t_re = t[:, :hd]; t_im = t[:, hd:]
        w_re = self.W_re[r]; w_im = self.W_im[r]
        return ((h_re*w_re*t_re).sum(1) + (h_re*w_im*t_im).sum(1)
              + (h_im*w_re*t_im).sum(1) - (h_im*w_im*t_re).sum(1))
    
    def forward(self, h, t, r):
        s = self._raw_score(h, t, r)
        # Apply sigmoid only for classification. Regression targets are on their original scale.
        if self.task == "classification":
            return torch.sigmoid(s)
        return s


# ════════════════════════════════════════════════════════════════
# Per-residue sequence attention (visualization branch)
# ════════════════════════════════════════════════════════════════
class ProteinSeqAttn(nn.Module):
    """Lightweight per-residue cross-attention used ONLY for Fig 12 visualization.

    Drug RGCN embedding as query; integer-encoded protein sequence as keys.
    Fine-tuned post-hoc (collect_residue_attention in train.py).
    """
    def __init__(self, vocab_size=26, embed_dim=32, hidden_dim=64, drug_dim=256):
        super().__init__()
        self.emb        = nn.Embedding(vocab_size + 1, embed_dim, padding_idx=0)
        self.cnn        = nn.Sequential(
            nn.Conv1d(embed_dim, hidden_dim, kernel_size=7, padding=3), nn.ReLU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, padding=2), nn.ReLU(),
        )
        self.query_proj = nn.Linear(drug_dim,   hidden_dim, bias=False)
        self.score_proj = nn.Linear(hidden_dim, 1,          bias=False)
        self.out_proj   = nn.Linear(hidden_dim, drug_dim)

    def forward(self, prot_seq, drug_emb):
        x    = self.emb(prot_seq)
        x    = self.cnn(x.transpose(1, 2)).transpose(1, 2)
        q    = self.query_proj(drug_emb).unsqueeze(1)
        e    = self.score_proj(torch.tanh(x + q)).squeeze(-1)
        e    = e.masked_fill(prot_seq == 0, float('-inf'))
        alpha   = torch.softmax(e, dim=-1)
        context = self.out_proj((alpha.unsqueeze(-1) * x).sum(1))
        return alpha, context


# ════════════════════════════════════════════════════════════════
# Baseline: GCN + BAN attention (M1)
# ════════════════════════════════════════════════════════════════
class FCNet(nn.Module):
    def __init__(self, dims, act="ReLU", dropout=0.2):
        super().__init__()
        layers = []
        for i in range(len(dims)-2):
            if dropout > 0: layers.append(nn.Dropout(dropout))
            layers.append(weight_norm(nn.Linear(dims[i], dims[i+1]), dim=None))
            if act: layers.append(getattr(nn, act)())
        if dropout > 0: layers.append(nn.Dropout(dropout))
        layers.append(weight_norm(nn.Linear(dims[-2], dims[-1]), dim=None))
        if act: layers.append(getattr(nn, act)())
        self.main = nn.Sequential(*layers)
    def forward(self, x): return self.main(x)


class BANLayer(nn.Module):
    def __init__(self, v_dim, q_dim, h_dim, h_out, act="ReLU", dropout=0.2, k=3):
        super().__init__()
        self.c=32; self.k=k; self.h_out=h_out; self.h_dim=h_dim
        self.v_net = FCNet([v_dim, h_dim*k], act=act, dropout=dropout)
        self.q_net = FCNet([q_dim, h_dim*k], act=act, dropout=dropout)
        if k > 1: self.p_net = nn.AvgPool1d(k, stride=k)
        if h_out <= self.c:
            self.h_mat  = nn.Parameter(torch.Tensor(1,h_out,1,h_dim*k).normal_())
            self.h_bias = nn.Parameter(torch.Tensor(1,h_out,1,1).normal_())
        else:
            self.h_net = weight_norm(nn.Linear(h_dim*k, h_out), dim=None)
        self.bn = nn.BatchNorm1d(h_dim)
    def attention_pooling(self, v, q, att):
        f = torch.einsum("bvk,bvq,bqk->bk", v, att, q)
        if self.k > 1: f = self.p_net(f.unsqueeze(1)).squeeze(1)*self.k
        return f
    def forward(self, v, q, softmax=False):
        vn, qn = v.size(1), q.size(1)
        if self.h_out <= self.c:
            v_ = self.v_net(v); q_ = self.q_net(q)
            att = torch.einsum("xhyk,bvk,bqk->bhvq", self.h_mat, v_, q_) + self.h_bias
        else:
            v_ = self.v_net(v).transpose(1,2).unsqueeze(3)
            q_ = self.q_net(q).transpose(1,2).unsqueeze(2)
            att = self.h_net(torch.matmul(v_, q_).transpose(1,2).transpose(2,3))
            att = att.transpose(2,3).transpose(1,2)
        if softmax:
            p   = F.softmax(att.view(-1, self.h_out, vn*qn), 2)
            att = p.view(-1, self.h_out, vn, qn)
        logits = self.attention_pooling(v_, q_, att[:,0,:,:])
        for i in range(1, self.h_out):
            logits = logits + self.attention_pooling(v_, q_, att[:,i,:,:])
        return self.bn(logits), att


class NN_enc(nn.Module):
    def __init__(self, ni, nh, no, nl, dropout=0.3):
        super().__init__()
        self.dp  = dropout
        dims     = [ni] + (nh or []) + [no]
        self.enc = nn.ModuleList([nn.Linear(dims[l], dims[l+1]) for l in range(nl)])
        self.bns = nn.ModuleList([nn.BatchNorm1d(dims[l+1]) for l in range(nl)])
        self.lns = nn.ModuleList([nn.LayerNorm(dims[l+1]) for l in range(nl)])
    def forward(self, x):
        for lin, bn, ln in zip(self.enc, self.bns, self.lns):
            x = F.dropout(ln(bn(F.relu(lin(x)))), self.dp, self.training)
        return x


class GCN_block(nn.Module):
    def __init__(self, nf, nh, no, dp):
        super().__init__()
        self.dp  = dp
        self.gcn = GCNConv(nf, no, normalize=False, add_self_loops=False)
        self.bn  = nn.BatchNorm1d(no)
        self.ln  = nn.LayerNorm(no)
    def forward(self, x, ei, ew):
        x = F.dropout(x, self.dp, self.training)
        return self.ln(self.bn(F.elu(self.gcn(x, ei, ew))))


class BANDecoder(nn.Module):
    def __init__(self, node_feat, nhidden, nlayers, dp=0.3, task="classification"):
        super().__init__()
        self.dp   = dp
        self.task = task
        self.bcn  = weight_norm(BANLayer(256, 256, h_dim=256, h_out=2), name="h_mat", dim=None)
        self.attn = nn.Parameter(torch.ones(3,1,1)/3)
        self.dec  = nn.ModuleList([nn.Linear(node_feat if l==0 else nhidden[l-1], nhidden[l]) for l in range(nlayers)])
        self.bns  = nn.ModuleList([nn.BatchNorm1d(nhidden[l]) for l in range(nlayers)])
        self.lin  = nn.Linear(nhidden[-1], 1)
    def forward(self, H, pi, di, po, do):
        pf  = H[pi]; df = H[di]
        pf2 = self.bcn(df.unsqueeze(1), pf.unsqueeze(1))[0]
        a   = torch.softmax(self.attn, dim=0)
        pf2 = (torch.stack([pf2, po, do]) * a).sum(0)
        for lin, bn in zip(self.dec, self.bns):
            pf2 = bn(F.relu(lin(F.dropout(pf2, self.dp, self.training))))
        out = self.lin(F.dropout(pf2, self.dp, self.training))
        # For M1_Baseline, classification uses BCEWithLogitsLoss which expects raw logits.
        # For regression, it also expects raw unbounded values.
        return out


class M1_Baseline(nn.Module):
    name = "Baseline"
    def __init__(self, GAT, PNN, DNN, DECO, dp, task="classification"):
        super().__init__()
        self.task = task
        self.pnn  = NN_enc(*PNN, dp)
        self.dnn  = NN_enc(*DNN, dp)
        self.bn   = nn.BatchNorm1d(GAT[0])
        self.ln   = nn.LayerNorm(GAT[0])
        self.gcn  = GCN_block(GAT[0], GAT[1], GAT[2], dp)
        self.dec  = BANDecoder(DECO[0], DECO[1], DECO[2], dp, task)
    def encode(self, Prot, Drug, ei, ew):
        H = torch.cat([self.pnn(Prot), self.dnn(Drug)], dim=0)
        H = self.ln(self.bn(H))
        return self.gcn(H, ei, ew), H
    def forward(self, Prot, Drug, ei, pi, di, ew):
        H, Ho = self.encode(Prot, Drug, ei, ew)
        return self.dec(H, pi, di, Ho[pi], Ho[di]).view(-1)


# ════════════════════════════════════════════════════════════════
# RGCN + DistMult  (M2) — with decoder attention gate
# ════════════════════════════════════════════════════════════════
class M2_RGCN_DM(nn.Module):
    name = "RGCN-DM"
    def __init__(self, din, pin, hd, nr, nl, dp, task="classification"):
        super().__init__()
        self.task = task
        self.hd   = hd
        self.denc = FeatureEncoder(din, hd, dp)
        self.penc = FeatureEncoder(pin, hd, dp)
        self.pbn  = nn.BatchNorm1d(hd)
        self.pln  = nn.LayerNorm(hd)
        self.rgcn = RGCN(hd, hd, nr, nl, dp)
        self.attn_gate = RGCNDecoderAttention(hd)   # ← interpretability gate
        self.dec  = DistMult(hd, nr, task)
        self.seq_attn = ProteinSeqAttn(vocab_size=26, embed_dim=32,
                                       hidden_dim=64, drug_dim=hd)

    def _init_embed(self, P, D, eis, nms):
        H = torch.cat([self.penc(P), self.denc(D)], dim=0)
        return self.pln(self.pbn(H))

    def encode(self, P, D, eis, nms):
        H = self._init_embed(P, D, eis, nms)
        return self.rgcn(H, eis, nms)

    def encode_all(self, P, D, eis, nms):
        """Return (final_H, [H_l0, H_l1, …]) for layer-evolution visualisation."""
        H = self._init_embed(P, D, eis, nms)
        final_H, hiddens = self.rgcn(H, eis, nms, return_all=True)
        return final_H, hiddens

    def forward(self, P, D, eis, nms, hi, ti, r, return_attn=False):
        H = self.encode(P, D, eis, nms)
        h_emb, t_emb = H[hi], H[ti]
        h_g, t_g, attn = self.attn_gate(h_emb, t_emb)
        score = self.dec(h_g, t_g, r)
        if return_attn:
            return score, attn
        return score

    def residue_attention(self, prot_seqs_t, H, hi):
        """Per-residue attention using trained RGCN drug embedding as query."""
        alpha, _ = self.seq_attn(prot_seqs_t, H[hi])
        return alpha


# ════════════════════════════════════════════════════════════════
# RGCN + ComplEx  (M3) — with decoder attention gate
# ════════════════════════════════════════════════════════════════
class M3_RGCN_CX(nn.Module):
    name = "RGCN-CX"
    def __init__(self, din, pin, hd, nr, nl, dp, task="classification"):
        super().__init__()
        self.task = task
        self.hd   = hd
        self.denc = FeatureEncoder(din, hd, dp)
        self.penc = FeatureEncoder(pin, hd, dp)
        self.pbn  = nn.BatchNorm1d(hd)
        self.pln  = nn.LayerNorm(hd)
        self.rgcn = RGCN(hd, hd, nr, nl, dp)
        self.attn_gate = RGCNDecoderAttention(hd)   # ← interpretability gate
        self.dec  = ComplEx(hd, nr, task)
        self.seq_attn = ProteinSeqAttn(vocab_size=26, embed_dim=32,
                                       hidden_dim=64, drug_dim=hd)

    def _init_embed(self, P, D, eis, nms):
        H = torch.cat([self.penc(P), self.denc(D)], dim=0)
        return self.pln(self.pbn(H))

    def encode(self, P, D, eis, nms):
        H = self._init_embed(P, D, eis, nms)
        return self.rgcn(H, eis, nms)

    def encode_all(self, P, D, eis, nms):
        """Return (final_H, [H_l0, H_l1, …]) for layer-evolution visualisation."""
        H = self._init_embed(P, D, eis, nms)
        final_H, hiddens = self.rgcn(H, eis, nms, return_all=True)
        return final_H, hiddens

    def forward(self, P, D, eis, nms, hi, ti, r, return_attn=False):
        H = self.encode(P, D, eis, nms)
        h_emb, t_emb = H[hi], H[ti]
        h_g, t_g, attn = self.attn_gate(h_emb, t_emb)
        score = self.dec(h_g, t_g, r)
        if return_attn:
            return score, attn
        return score

    def residue_attention(self, prot_seqs_t, H, hi):
        """Per-residue attention using trained RGCN drug embedding as query."""
        alpha, _ = self.seq_attn(prot_seqs_t, H[hi])
        return alpha




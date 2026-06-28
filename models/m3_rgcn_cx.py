"""
models/m3_rgcn_cx.py
====================
Self-contained RGCN + ComplEx model (our proposed architecture, Model 3).

All internal building blocks (FeatureEncoder, RGCNLayer, RGCN,
RGCNDecoderAttention, ComplEx, UncertaintyWeighting) are defined
here — no imports from the project's models.py or other model files.

Supports both classification and regression tasks.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ════════════════════════════════════════════════════════════════
# Internal building blocks (copied from models.py — no shared ref)
# ════════════════════════════════════════════════════════════════

class _FeatureEncoder(nn.Module):
    def __init__(self, in_dim, out_dim, dropout=0.3):
        super().__init__()
        self.fc = nn.Linear(in_dim, out_dim)
        self.bn = nn.BatchNorm1d(out_dim)
        self.ln = nn.LayerNorm(out_dim)
        self.dp = dropout

    def forward(self, x):
        return F.dropout(self.ln(self.bn(F.relu(self.fc(x)))),
                         self.dp, self.training)


class _RGCNLayer(nn.Module):
    def __init__(self, in_d, out_d, nr, dp=0.3):
        super().__init__()
        self.nr = nr
        self.dp = dp
        self.W  = nn.Parameter(torch.Tensor(nr, in_d, out_d))
        self.Ws = nn.Linear(in_d, out_d, bias=True)
        self.bn = nn.BatchNorm1d(out_d)
        self.ln = nn.LayerNorm(out_d)
        nn.init.xavier_uniform_(self.W.data)

    def forward(self, h, eis, nms):
        agg = self.Ws(h)
        for r in range(self.nr):
            ei, nm = eis[r], nms[r]
            if ei.shape[1] == 0:
                continue
            msg = (h[ei[0]] @ self.W[r]) * nm.unsqueeze(1)
            agg = agg.index_add(0, ei[1], msg)
        return F.dropout(self.ln(self.bn(F.relu(agg))),
                         self.dp, self.training)


class _RGCN(nn.Module):
    def __init__(self, in_d, hd, nr, nl=2, dp=0.3):
        super().__init__()
        dims = [in_d] + [hd] * nl
        self.layers = nn.ModuleList(
            [_RGCNLayer(dims[i], dims[i + 1], nr, dp) for i in range(nl)]
        )

    def forward(self, h, eis, nms, return_all=False):
        hiddens = [h]
        for layer in self.layers:
            h = layer(h, eis, nms)
            hiddens.append(h)
        if return_all:
            return h, hiddens
        return h


class _RGCNDecoderAttention(nn.Module):
    """Per-dimension attention gate (HIN-MTDTI style)."""
    def __init__(self, dim):
        super().__init__()
        self.Wh = nn.Linear(dim, dim, bias=False)
        self.Wt = nn.Linear(dim, dim, bias=False)
        self.b  = nn.Parameter(torch.zeros(dim))

    def forward(self, h, t):
        attn = torch.sigmoid(self.Wh(h) + self.Wt(t) + self.b)
        return h * attn, t * attn, attn


class _ComplEx_MLP(nn.Module):
    def __init__(self, dim, nr, task='classification'):
        super().__init__()
        assert dim % 2 == 0, "HIDDEN_DIM must be even for ComplEx"
        self.task = task
        hd = dim // 2
        self.W_re = nn.Parameter(torch.Tensor(nr, hd))
        self.W_im = nn.Parameter(torch.Tensor(nr, hd))
        nn.init.xavier_uniform_(self.W_re)
        nn.init.xavier_uniform_(self.W_im)
        
        # 3-Layer MLP to process the ComplEx interaction vector (size hd)
        self.mlp = nn.Sequential(
            nn.Linear(hd, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 1)
        )

        # Output bias: for regression, init to the approx label mean
        init_bias = 0.5 if task == 'regression' else 0.0
        self.out_bias = nn.Parameter(torch.tensor(init_bias))

    def forward(self, h, t, r):
        hd   = self.W_re.shape[1]
        h_re = h[:, :hd]; h_im = h[:, hd:]
        t_re = t[:, :hd]; t_im = t[:, hd:]
        w_re = self.W_re[r]; w_im = self.W_im[r]
        
        # ComplEx interaction vector (element-wise, size hd)
        interact = (h_re * w_re * t_re) + (h_re * w_im * t_im) + \
                   (h_im * w_re * t_im) - (h_im * w_im * t_re)
                   
        s = self.mlp(interact).squeeze(1) + self.out_bias
        
        return torch.sigmoid(s) if self.task == 'classification' else s


# ════════════════════════════════════════════════════════════════
# Per-residue sequence attention (visualization branch)
# ════════════════════════════════════════════════════════════════
class _ProteinSeqAttn(nn.Module):
    """Lightweight per-residue cross-attention used ONLY for Fig 12 visualization.

    Drug RGCN embedding serves as the query; integer-encoded protein sequence
    characters are embedded and processed as keys/values.  Fine-tuned
    post-hoc (see collect_residue_attention in train.py) to reconstruct
    RGCN protein embeddings from drug-aware sequence attention — no change
    to the main DTI scoring path.

    Parameters
    ----------
    vocab_size : int   number of amino-acid character types (default 26)
    embed_dim  : int   character embedding dimension
    hidden_dim : int   CNN hidden channels
    drug_dim   : int   must match RGCN hidden_dim (hd)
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
        """
        prot_seq : (N, L) long   — integer-encoded protein sequence (0 = padding)
        drug_emb : (N, drug_dim) — RGCN drug node embedding (query)

        Returns
        -------
        alpha   : (N, L)        — per-residue softmax attention weights
        context : (N, drug_dim) — attention-weighted sequence context vector
        """
        x    = self.emb(prot_seq)                              # (N, L, E)
        x    = self.cnn(x.transpose(1, 2)).transpose(1, 2)    # (N, L, H)
        q    = self.query_proj(drug_emb).unsqueeze(1)          # (N, 1, H)
        e    = self.score_proj(torch.tanh(x + q)).squeeze(-1)  # (N, L)
        e    = e.masked_fill(prot_seq == 0, float('-inf'))
        alpha   = torch.softmax(e, dim=-1)                     # (N, L)
        context = self.out_proj((alpha.unsqueeze(-1) * x).sum(1))  # (N, D)
        return alpha, context


class UncertaintyWeighting(nn.Module):
    """Homoscedastic uncertainty multi-task loss weighting (Kendall et al. 2018)."""
    def __init__(self, n_tasks: int = 3):
        super().__init__()
        self.log_vars = nn.Parameter(torch.zeros(n_tasks))

    def forward(self, *losses):
        return sum(
            torch.exp(-self.log_vars[i]) * loss + self.log_vars[i]
            for i, loss in enumerate(losses)
        )

    @torch.no_grad()
    def effective_weights(self):
        return torch.exp(-self.log_vars).cpu().numpy()


# ════════════════════════════════════════════════════════════════
# M3: RGCN + ComplEx
# ════════════════════════════════════════════════════════════════

class M3_RGCN_CX(nn.Module):
    """
    RGCN + ComplEx decoder with per-dimension attention gate.

    Our proposed Model 3 (primary model) — self-contained, no shared
    components with any other model file.
    """
    name = "RGCN-CX"

    def __init__(self, din, pin, hd, nr, nl, dp, task='classification'):
        super().__init__()
        self.task = task
        self.hd   = hd
        self.denc = _FeatureEncoder(din, hd, dp)
        self.penc = _FeatureEncoder(pin, hd, dp)
        self.pbn  = nn.BatchNorm1d(hd)
        self.pln  = nn.LayerNorm(hd)
        self.rgcn = _RGCN(hd, hd, nr, nl, dp)
        self.attn_gate = _RGCNDecoderAttention(hd)
        self.dec  = _ComplEx_MLP(hd, nr, task)
        # Visualization-only branch (fine-tuned post-hoc; does not affect scoring)
        self.seq_attn = _ProteinSeqAttn(vocab_size=26, embed_dim=32,
                                        hidden_dim=64, drug_dim=hd)

    def _init_embed(self, P, D, eis, nms):
        H = torch.cat([self.penc(P), self.denc(D)], dim=0)
        return self.pln(self.pbn(H))

    def encode(self, P, D, eis, nms):
        H = self._init_embed(P, D, eis, nms)
        return self.rgcn(H, eis, nms)

    def encode_all(self, P, D, eis, nms):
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
        """Per-residue attention using trained RGCN drug embedding as query.

        Called ONLY at visualization time after seq_attn has been fine-tuned
        (see collect_residue_attention in train.py).

        Parameters
        ----------
        prot_seqs_t : (N, L) long tensor  — integer-encoded protein sequences
        H           : (K, hd) tensor       — RGCN embeddings for all K nodes
        hi          : (N,) long tensor     — drug node indices (head entities)

        Returns
        -------
        alpha : (N, L) — per-residue softmax attention weights
        """
        drug_embs = H[hi]
        alpha, _ = self.seq_attn(prot_seqs_t, drug_embs)
        return alpha

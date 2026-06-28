import os
import pickle
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

# Silence RDKit GetValence deprecation warnings before any rdkit import
try:
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
except ImportError:
    pass

from config import *


# ── K-fold CV split for regression datasets ──────────────────
def make_kfold_splits(n_samples, n_splits=5, seed=42):
    """Create n_splits fold assignments for ALL samples.

    Returns an int64 array of length n_samples where each entry
    is a fold index in [0, n_splits).  Used so that regression
    datasets (DAVIS, KIBA) can be evaluated with the same 5-fold
    cross-validation protocol as the classification datasets.
    """
    from sklearn.model_selection import KFold
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    new_folds = np.zeros(n_samples, dtype=np.int64)
    for fold_i, (_, val_idx) in enumerate(kf.split(np.arange(n_samples))):
        new_folds[val_idx] = fold_i
    return new_folds


# ── Protein / SMILES feature helpers ─────────────────────────
def seq_to_pseaac(seq, n_lags=200):
    seq  = ''.join(c for c in seq.upper() if c in HYDROPHOBICITY)
    L    = len(seq)
    feat = np.zeros(20+n_lags, dtype=np.float32)
    if L == 0: return feat
    for i,aa in enumerate(STANDARD_AA):
        feat[i] = seq.count(aa)/L
    h = np.array([HYDROPHOBICITY[c] for c in seq])
    h = (h - h.mean()) / (h.std() + 1e-9)
    for lag in range(1, min(n_lags+1, L)):
        feat[20+lag-1] = float(np.mean(h[:L-lag] * h[lag:]))
    return feat

def smiles_to_morgan(smi, n_bits=881, radius=4):
    try:
        from rdkit import Chem
        from rdkit.Chem import rdFingerprintGenerator
        mol = Chem.MolFromSmiles(smi)
        if mol is None: return np.zeros(n_bits, dtype=np.float32)
        gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
        fp = gen.GetFingerprint(mol)
        return np.array(fp, dtype=np.float32)
    except:
        return np.zeros(n_bits, dtype=np.float32)

def tanimoto_matrix(X):
    X   = X.astype(np.float32)
    dot = X @ X.T
    n   = X.sum(1, keepdims=True)
    den = n + n.T - dot
    sim = dot / np.where(den == 0, 1.0, den)
    sim[den == 0] = 0.0
    np.fill_diagonal(sim, 0.0)
    return sim.astype(np.float32)

def cosine_matrix(X):
    n   = np.linalg.norm(X, axis=1, keepdims=True)
    Xn  = X / np.where(n == 0, 1e-9, n)
    sim = (Xn @ Xn.T).astype(np.float32)
    np.fill_diagonal(sim, 0.0)
    return sim

def degree_norm(ei, n):
    dev = ei.device
    dst = ei[1]
    deg = torch.zeros(n, device=dev).scatter_add_(
        0, dst, torch.ones(dst.size(0), device=dev))
    return 1.0 / deg.clamp(min=1)[dst]

# ── Integer sequence encoders (for DeepDTA) ──────────────────
def encode_seq_integer(seq, max_len=PROT_MAX_LEN):
    """Encode a protein sequence as a fixed-length integer array."""
    arr = np.zeros(max_len, dtype=np.int64)
    for i, c in enumerate(seq.upper()[:max_len]):
        arr[i] = PROT_CHAR_VOCAB.get(c, 0)
    return arr



# ── TDC dataset loader (with raw-sequence cache) ─────────────
def load_repo_dataset(name):
    # Map dataset name to file name (ic → data_ic.npz, etc.)
    file_map = {
        "drugbank": "data_drugbank",
        "enzyme":   "data_enzyme",
        "ic":       "data_ic",
    }
    file_stem = file_map.get(name, f"data_{name}")
    path = os.path.join(BASE_PATH, "data", f"{file_stem}.npz")

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Dataset file not found: {path}\n"
            f"  For the 'ic' dataset, run:  python prepare_ic_dataset.py"
        )

    raw  = np.load(path, allow_pickle=True)
    pa   = raw["pssm_arr"].astype(np.float32)   # (P, 220)
    da   = raw["drug_arr"].astype(np.float32)   # (D, 881)
    ids  = raw["int_ids"]                        # (N, 3): [p_id, d_id, label]
    flds = raw["folds"]                          # (N,): fold assignment 0-4
    P, D = pa.shape[0], da.shape[0]; K = P+D
    n_pos = int((ids[:,2]==1).sum())
    n_neg = int((ids[:,2]==0).sum())
    print(f"  [{name}] P={P} D={D} K={K} pos={n_pos} neg={n_neg}")
    return pa, da, ids, flds, P, D, K

def build_tdc_dataset(name):
    """Build (or restore from cache) processed TDC features WITHOUT scaling.

    Also saves a companion *_seqsmi.pkl file that stores the ordered
    protein sequences and SMILES strings for use by DeepDTA / GraphDTA.
    """
    proc_cache   = os.path.join(BASE_PATH, "tdc_cache", f"{name.lower()}_processed.pkl")
    seqsmi_cache = os.path.join(BASE_PATH, "tdc_cache", f"{name.lower()}_seqsmi.pkl")

    if os.path.exists(proc_cache):
        with open(proc_cache,"rb") as f:
            result = pickle.load(f)
        # Back-fill seqsmi cache from raw if missing
        if not os.path.exists(seqsmi_cache):
            _build_seqsmi_cache(name, seqsmi_cache)
        
        # Simplified cache validation (assumes old caches have been manually deleted)
        stale = (len(result) != 9)
        if stale:
            print(f"  [{name}] Stale cache detected — deleting and rebuilding …")
            os.remove(proc_cache)
        else:
            return result

    print(f"  Building {name} features (first run, cached after) …")
    with open(os.path.join(BASE_PATH, "tdc_cache", f"{name.lower()}_raw.pkl"),"rb") as f:
        raw_split = pickle.load(f)

    frames = []
    for split_name, df in raw_split.items():
        df = df.copy(); df["split"] = split_name; frames.append(df)
    all_df = pd.concat(frames, ignore_index=True)

    unique_prots = all_df["Target_ID"].unique().tolist()
    unique_drugs = all_df["Drug_ID"].unique().tolist()
    p2i = {p:i for i,p in enumerate(unique_prots)}
    d2i = {d:i for i,d in enumerate(unique_drugs)}

    prot_seq = dict(zip(all_df["Target_ID"], all_df["Target"]))
    drug_smi = dict(zip(all_df["Drug_ID"],   all_df["Drug"]))

    print(f"  PseAAC for {len(unique_prots)} proteins …")
    pa = np.stack([seq_to_pseaac(prot_seq[p])
                   for p in unique_prots], axis=0).astype(np.float32)

    print(f"  Morgan FP for {len(unique_drugs)} drugs …")
    da = np.stack([smiles_to_morgan(drug_smi[d])
                   for d in unique_drugs], axis=0).astype(np.float32)

    fold_map = {"train":1, "valid":2, "test":0}
    ids_list = []; folds_list = []
    for _, row in all_df.iterrows():
        ids_list.append([p2i[row["Target_ID"]],
                         d2i[row["Drug_ID"]],
                         float(row["Y"])])
        folds_list.append(fold_map.get(row["split"], 0))

    ids   = np.array(ids_list,  dtype=np.float32)
    folds = np.array(folds_list, dtype=np.int64)

    y = ids[:,2]

    # ── Dataset-specific affinity transform ───────────────────────
    # Davis Kd is converted to pKd, KIBA is left as raw values.
    if name.upper() == "DAVIS":
        y = 9.0 - np.log10(y.clip(min=1e-10))
        print(f"  [{name}] Applied pKd transform; range [{y.min():.2f}, {y.max():.2f}]")
    elif name.upper() == "KIBA":
        print(f"  [{name}] Raw KIBA scores (no log); range [{y.min():.2f}, {y.max():.2f}]")

    # ── SCALING REMOVED ───────────────────────────────────────────
    # We assign y directly back to ids without min-max scaling.
    ids[:,2] = y

    # Hardcode y_min/y_max to 0 and 1. This neuters downstream code 
    # that attempts to inverse-transform by multiplying by (y_max - y_min)^2.
    y_min = 0.0
    y_max = 1.0

    P, D = len(unique_prots), len(unique_drugs); K = P+D
    print(f"  [{name}] P={P} D={D} K={K} N={len(ids)}")
    print(f"  [{name}] Affinity range: [{y.min():.4f}, {y.max():.4f}] (NO min-max scaling applied)")
    
    result = (pa, da, ids, folds, P, D, K, y_min, y_max)
    with open(proc_cache,"wb") as f: pickle.dump(result,f)

    # Save companion seqsmi cache
    seqsmi = {
        "prot_seqs":  [prot_seq[p] for p in unique_prots],
        "drug_smiles":[drug_smi[d] for d in unique_drugs],
    }
    with open(seqsmi_cache,"wb") as f: pickle.dump(seqsmi, f)
    print(f"  Saved seqsmi cache → {seqsmi_cache}")

    return result


def _build_seqsmi_cache(name, seqsmi_cache):
    """Reconstruct seqsmi cache from raw pkl (used if processed exists but seqsmi doesn't)."""
    raw_path = os.path.join(BASE_PATH, "tdc_cache", f"{name.lower()}_raw.pkl")
    if not os.path.exists(raw_path):
        return
    with open(raw_path,"rb") as f:
        raw_split = pickle.load(f)

    frames = []
    for split_name, df in raw_split.items():
        df = df.copy(); df["split"] = split_name; frames.append(df)
    all_df = pd.concat(frames, ignore_index=True)

    unique_prots = all_df["Target_ID"].unique().tolist()
    unique_drugs = all_df["Drug_ID"].unique().tolist()
    prot_seq = dict(zip(all_df["Target_ID"], all_df["Target"]))
    drug_smi = dict(zip(all_df["Drug_ID"],   all_df["Drug"]))

    seqsmi = {
        "prot_seqs":  [prot_seq[p] for p in unique_prots],
        "drug_smiles":[drug_smi[d] for d in unique_drugs],
    }
    with open(seqsmi_cache,"wb") as f: pickle.dump(seqsmi, f)
    print(f"  Back-filled seqsmi cache → {seqsmi_cache}")


def load_raw_seqs(name):
    """Return integer-encoded protein sequences.

    Returns
    -------
    prot_int  : np.ndarray  shape (P, PROT_MAX_LEN),  dtype int64
    """
    seqsmi_cache = os.path.join(BASE_PATH, "tdc_cache", f"{name.lower()}_seqsmi.pkl")
    if not os.path.exists(seqsmi_cache):
        _build_seqsmi_cache(name, seqsmi_cache)
    if not os.path.exists(seqsmi_cache):
        return None

    with open(seqsmi_cache,"rb") as f:
        seqsmi = pickle.load(f)

    prot_seqs  = seqsmi["prot_seqs"]

    int_cache  = os.path.join(BASE_PATH, "tdc_cache", f"{name.lower()}_prot_int.pkl")

    if os.path.exists(int_cache):
        with open(int_cache,"rb") as f:
            prot_int = pickle.load(f)
    else:
        print(f"  Encoding sequences for {name} …")
        prot_int = np.stack([encode_seq_integer(s) for s in prot_seqs], axis=0)
        with open(int_cache,"wb") as f: pickle.dump(prot_int, f)

    return prot_int


def load_dataset(name):
    """Load a dataset by name.

    Returns
    -------
    For repo datasets (classification):
        (pa, da, ids, folds, P, D, K), task, None, None
    For TDC datasets (regression):
        tuple, task, y_min, y_max

    Scale convention (matching DeepDTA / GraphDTA / HIN-MTDTI papers):
      DAVIS : y_min/y_max passed → MSE reported on pKd scale [5, 10.8]
              Published DeepDTA MSE ≈ 0.261
      KIBA  : y_min/y_max passed → MSE reported on original KIBA score scale [0, ~17.2]
              Published DeepDTA MSE ≈ 0.194, GraphDTA ≈ 0.139
              (Normalized [0,1] MSE × (y_max−y_min)² gives the original-scale MSE.
               Reporting on normalized scale gives ~0.002, which is misleadingly
               lower than the fully-trained published numbers.)
    """
    cfg = DATASET_CONFIGS[name]
    if cfg["source"] == "repo":
        return load_repo_dataset(name), cfg["task"], None, None
    else:
        result = build_tdc_dataset(name.upper())
        # Both DAVIS and KIBA: pass y_min/y_max so MSE/RMSE are computed on the
        # original affinity scale, matching published benchmark conventions.
        y_min, y_max = result[7], result[8]
        return result, cfg["task"], y_min, y_max


# ── Graph / adjacency builders ────────────────────────────────
def build_adjs(drug_arr, protein_arr, tr_pairs, tr_labels, P, D, K, task, sim_thresh=0.5, top_k=15):
    P, D, K = int(P), int(D), int(K)

    if task == "classification":
        pos_mask = tr_labels > 0.5
    else:
        # Use top-20% as positives — guarantees a non-empty DTI edge set
        # even when labels are skewed (e.g. Davis where median-split ≈ 0 edges).
        pos_mask = tr_labels > np.quantile(tr_labels, 0.8)

    dti_r, dti_c = [], []
    for pid, did in tr_pairs[pos_mask]:
        p_idx = int(pid)
        d_idx = int(did) + P
        if 0 <= p_idx < K and 0 <= d_idx < K:
            dti_r += [p_idx, d_idx]
            dti_c += [d_idx, p_idx]

    ei_dti = (torch.tensor([dti_r, dti_c], dtype=torch.long)
              if dti_r else torch.zeros(2, 0, dtype=torch.long))

    print(f"    Sparsifying DDI (Top-{top_k}) …", end="", flush=True)
    sim_dd = tanimoto_matrix(drug_arr)
    dd_r, dd_c, dd_w = [], [], []
    for i in range(D):
        row = sim_dd[i]
        indices = np.argsort(row)[-top_k:]
        for j in indices:
            if row[j] >= sim_thresh and i != j:
                u, v = P + int(i), P + int(j)
                if 0 <= u < K and 0 <= v < K:
                    dd_r.append(u); dd_c.append(v); dd_w.append(float(row[j]))

    ei_ddi = (torch.tensor([dd_r, dd_c], dtype=torch.long)
              if dd_r else torch.zeros(2, 0, dtype=torch.long))
    ddi_soft = torch.tensor(dd_w, dtype=torch.float)

    print(f" TTI (Top-{top_k}) …", end="", flush=True)
    sim_tt = cosine_matrix(protein_arr)
    tt_r, tt_c, tt_w = [], [], []
    for i in range(P):
        row = sim_tt[i]
        indices = np.argsort(row)[-top_k:]
        for j in indices:
            if row[j] >= sim_thresh and i != j:
                u, v = int(i), int(j)
                if 0 <= u < K and 0 <= v < K:
                    tt_r.append(u); tt_c.append(v); tt_w.append(float(row[j]))

    ei_tti = (torch.tensor([tt_r, tt_c], dtype=torch.long)
              if tt_r else torch.zeros(2, 0, dtype=torch.long))
    tti_soft = torch.tensor(tt_w, dtype=torch.float)

    n_dti = (degree_norm(ei_dti, K) if ei_dti.shape[1] > 0 else torch.zeros(0))
    n_ddi = (degree_norm(ei_ddi, K) if ei_ddi.shape[1] > 0 else torch.zeros(0))
    n_tti = (degree_norm(ei_tti, K) if ei_tti.shape[1] > 0 else torch.zeros(0))

    print(f" Done! DTI={ei_dti.shape[1]} DDI={ei_ddi.shape[1]} TTI={ei_tti.shape[1]}")
    return ([ei_dti, ei_ddi, ei_tti], [n_dti, n_ddi, n_tti], ddi_soft, tti_soft, sim_dd, sim_tt)


def build_baseline_adj(K, pos_pairs, neg_pairs, P, cn=3):
    pos_adj = torch.zeros(K, K); neg_adj = torch.zeros(K, K)
    for pid, did in pos_pairs:
        pos_adj[int(pid)][int(did)+P] = 1.0
        pos_adj[int(did)+P][int(pid)] = 1.0
    for pid, did in neg_pairs:
        neg_adj[int(pid)][int(did)+P] = -1.0
        neg_adj[int(did)+P][int(pid)] = -1.0
    cp  = pos_adj @ pos_adj.T
    cn_ = neg_adj @ neg_adj.T
    n1  = pos_adj @ (-neg_adj.T)
    mx  = n1.max().item()
    n1  = (-n1/mx) if mx > 0 else n1
    adj = F.normalize(
        F.normalize((cp>cn).float() + (cn_>cn).float() + n1, dim=1)
        + pos_adj + neg_adj, dim=1)
    nz = torch.nonzero(adj, as_tuple=False)
    return nz.T.long(), adj[nz[:,0], nz[:,1]]

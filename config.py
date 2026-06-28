import torch

# ── Ablations toggle ──────────────────────────────────────────
# Set to True  → run ablation studies
# Set to False → skip ablation studies
RUN_ABLATIONS = False

# ════════════════════════════════════════════════════════════════
# SECTION 2 – Configuration
# ════════════════════════════════════════════════════════════════
# Options: "all", "classification_only", "regression_only"


RUN_MODE = "regression_only"

if RUN_MODE == "classification_only":
    RUN_DATASETS = ["drugbank", "enzyme", "ic"]
elif RUN_MODE == "regression_only":
    RUN_DATASETS = ["davis", "kiba"]
else:
    RUN_DATASETS = ["drugbank", "enzyme", "ic", "davis", "kiba"]

DATASET_CONFIGS = {
    "drugbank": {"task":"classification","source":"repo"},
    "enzyme":   {"task":"classification","source":"repo"},
    "ic":       {"task":"classification","source":"repo"},  # IC50-based binary DTI
    "davis":    {"task":"regression",    "source":"tdc"},
    "kiba":     {"task":"regression",    "source":"tdc"},
}

EPOCHS          = 1500
PATIENCE        = 40
LR              = 0.0005
WEIGHT_DECAY    = 5e-4
DROPOUT         = 0.3
HIDDEN_DIM      = 256
RGCN_LAYERS     = 2
SEED            = 42

# ── Early stopping toggle ─────────────────────────────────────
# Set to True  → training stops after PATIENCE epochs of no improvement
# Set to False → training always runs for EPOCHS epochs (no early stop)
USE_EARLY_STOPPING = True

LAMBDA_DDI      = 0.3
LAMBDA_TTI      = 0.3
SIM_THRESHOLD   = 0.5

COMMON_NEIGHBOR = 3
GAT_HEADS       = 8
DTI_NN_HIDDEN   = [256,256,256]



# Each entry: (lam_ddi, lam_tti, use_learned_lambda)
# DTI+DDI / DTI+TTI single-aux conditions use λ=1.0 for the active channel.
# DTI+DDI+TTI is swept over three fixed λ values plus one learned-λ variant.
ABLATION_CONDITIONS = {
    "DTI-only":          (0.0, 0.0, False),
    "DTI+DDI":           (1.0, 0.0, False),
    "DTI+TTI":           (0.0, 1.0, False),
    "DDI+TTI λ=1.0":     (1.0, 1.0, False),
    "Learned-λ":         (0.3, 0.3, True),   # initial λ ignored; UW learns them
}

# The primary proposed model
MAIN_MODEL = "RGCN-CX"

# ── Model name / colour registries ───────────────────────────
# All five models; classification datasets use CLS subset,
# regression datasets use REG subset.
#
# CLS (DrugBank, Enzyme, IC):    HIN-MTDTI, RGCN-DM, RGCN-CX
# REG (DAVIS, KIBA):             HIN-MTDTI, RGCN-DM, RGCN-CX
MODEL_NAMES     = ["RGCN-DM","RGCN-CX"]
MODEL_NAMES_CLS = ["RGCN-DM","RGCN-CX"]
MODEL_NAMES_REG = ["RGCN-DM","RGCN-CX"]

# Colour per model name (used everywhere via MODEL_COLOR_MAP[name])
MODEL_COLOR_MAP = {
    "RGCN-DM":   "#E8735A",
    "RGCN-CX":   "#6DB86D",
}
# Legacy list kept for backward compat with any index-based access
MODEL_COLORS = [MODEL_COLOR_MAP[n] for n in MODEL_NAMES]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
REL_DTI, REL_DDI, REL_TTI, NUM_RELS = 0, 1, 2, 3

HYDROPHOBICITY = {
    'A':1.800,'R':-4.500,'N':-3.500,'D':-3.500,'C':2.500,
    'Q':-3.500,'E':-3.500,'G':-0.400,'H':-3.200,'I':4.500,
    'L':3.800,'K':-3.900,'M':1.900,'F':2.800,'P':-1.600,
    'S':-0.800,'T':-0.700,'W':-0.900,'Y':-1.300,'V':4.200,
}
STANDARD_AA = list(HYDROPHOBICITY.keys())

# Protein sequence character vocabulary (1-based; 0 = padding)
PROT_CHAR_VOCAB = {
    "A":1,"C":3,"B":2,"E":5,"D":4,"G":7,"F":6,"I":9,"H":8,
    "K":11,"M":13,"L":10,"O":12,"N":14,"Q":16,"P":15,"S":18,
    "R":17,"U":20,"T":19,"W":22,"V":21,"Y":24,"X":23,"Z":25,
}
PROT_VOCAB_SIZE  = 26    # 25 chars + padding idx 0
PROT_MAX_LEN     = 1000  # max protein sequence length



import os
import sys
import datetime

# ════════════════════════════════════════════════════════════════
# SECTION 3 – Logging & Save Directory
# ════════════════════════════════════════════════════════════════
# Set this to the absolute path of your project directory
# Auto-detect project root (resolves to the folder containing config.py)
BASE_PATH = "/content/DIT-FInal"

run_name = datetime.datetime.now().strftime("run_%Y-%m-%d_%H-%M")
SAVE_DIR = os.path.join(BASE_PATH, "results", run_name)
os.makedirs(os.path.join(SAVE_DIR, "figures"), exist_ok=True)
os.makedirs(os.path.join(SAVE_DIR, "models"), exist_ok=True)

class DualLogger:
    def __init__(self, filename):
        self.terminal = sys.stdout
        self.log = open(filename, "a", encoding="utf-8")
    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.flush()
    def flush(self):
        self.terminal.flush()
        self.log.flush()

sys.stdout = DualLogger(os.path.join(SAVE_DIR, "training.log"))

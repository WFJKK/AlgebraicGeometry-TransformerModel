import torch
import os

# -----------------------------
# DEVICE
# -----------------------------
if torch.backends.mps.is_available() and torch.backends.mps.is_built():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")

# -----------------------------
# DATA PATHS
# -----------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "Hyperelliptic_curve_data")
JSON_PATH = os.path.join(DATA_DIR, "Hyperelliptic_dataset.json")

# -----------------------------
# MODEL HYPERPARAMETERS
# -----------------------------
ENCODER_DIM = 128
HIDDEN_DIM = 256
MAX_GENUS = 10
NUM_HEADS = 4
NUM_LAYERS = 2

# -----------------------------
# TRAINING HYPERPARAMETERS
# -----------------------------
BATCH_SIZE = 32
NUM_EPOCHS = 1000
LEARNING_RATE = 1e-3
GENUS_WEIGHT = 1.0
PERIOD_WEIGHT = 1.0

# -----------------------------
# RANDOM SEED
# -----------------------------
SEED = 42
torch.manual_seed(SEED)

import torch
from torch.utils.data import DataLoader, random_split

import config
from datasets import AlgebraicCurveDataset, collate_variable_length
from models import AlgebraicCurveNet
from train import train_model
from evaluate import evaluate_with_properties

# -----------------------------
# DATASET
# -----------------------------
dataset = AlgebraicCurveDataset(config.JSON_PATH)
train_size = int(0.8 * len(dataset))
test_size = len(dataset) - train_size
train_dataset, test_dataset = random_split(dataset, [train_size, test_size])

train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, shuffle=True, collate_fn=collate_variable_length)
test_loader = DataLoader(test_dataset, batch_size=config.BATCH_SIZE, shuffle=False, collate_fn=collate_variable_length)

# -----------------------------
# MODEL
# -----------------------------
model = AlgebraicCurveNet(
    encoder_dim=config.ENCODER_DIM,
    hidden_dim=config.HIDDEN_DIM,
    max_genus=dataset.max_genus,
    num_heads=config.NUM_HEADS,
    num_layers=config.NUM_LAYERS
)
model.to(config.DEVICE)

# -----------------------------
# TRAIN
# -----------------------------
train_model(
    model,
    train_loader,
    val_loader=test_loader,
    num_epochs=config.NUM_EPOCHS,
    lr=config.LEARNING_RATE,
    genus_weight=config.GENUS_WEIGHT,
    period_weight=config.PERIOD_WEIGHT,
    device=config.DEVICE
)

# -----------------------------
# EVALUATE
# -----------------------------
print("\n\nEvaluating mathematical properties of predicted period matrices...")
evaluate_with_properties(model, test_loader, device=config.DEVICE)

import torch
import torch.nn as nn
import torch.optim as optim
from utils import compute_masked_period_loss

def train_model(model, train_loader, val_loader=None, num_epochs=1000, lr=1e-3,
                genus_weight=1.0, period_weight=1.0, device='cpu'):
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10)
    genus_criterion = nn.CrossEntropyLoss()

    for epoch in range(num_epochs):
        model.train()
        train_genus_loss = 0
        train_period_loss = 0
        train_genus_acc = 0

        for coeffs, genus, period_matrices in train_loader:
            coeffs, genus, period_matrices = coeffs.to(device), genus.to(device), period_matrices.to(device)
            optimizer.zero_grad()
            genus_logits, pred_period, pred_genus = model(coeffs, genus)
            loss_genus = genus_criterion(genus_logits, genus)
            loss_period = compute_masked_period_loss(pred_period, period_matrices, genus)
            loss = genus_weight * loss_genus + period_weight * loss_period
            loss.backward()
            optimizer.step()
            train_genus_loss += loss_genus.item()
            train_period_loss += loss_period.item()
            train_genus_acc += (pred_genus == genus).float().mean().item()

        train_genus_loss /= len(train_loader)
        train_period_loss /= len(train_loader)
        train_genus_acc /= len(train_loader)

        if val_loader is not None:
            model.eval()
            val_genus_loss = 0
            val_period_loss = 0
            val_genus_acc = 0
            with torch.no_grad():
                for coeffs, genus, period_matrices in val_loader:
                    coeffs, genus, period_matrices = coeffs.to(device), genus.to(device), period_matrices.to(device)
                    genus_logits, pred_period, pred_genus = model(coeffs)
                    loss_genus = genus_criterion(genus_logits, genus)
                    loss_period = compute_masked_period_loss(pred_period, period_matrices, genus)
                    val_genus_loss += loss_genus.item()
                    val_period_loss += loss_period.item()
                    val_genus_acc += (pred_genus == genus).float().mean().item()
            val_genus_loss /= len(val_loader)
            val_period_loss /= len(val_loader)
            val_genus_acc /= len(val_loader)
            scheduler.step(genus_weight * val_genus_loss + period_weight * val_period_loss)

            if epoch == 0 or (epoch + 1) % 50 == 0 or epoch == num_epochs - 1:
                print(f"Epoch {epoch+1}/{num_epochs} | "
                      f"Train Genus Loss: {train_genus_loss:.4f}, Period Loss: {train_period_loss:.6f}, Acc: {train_genus_acc:.4f} | "
                      f"Val Genus Loss: {val_genus_loss:.4f}, Period Loss: {val_period_loss:.6f}, Acc: {val_genus_acc:.4f}")
        else:
            if epoch == 0 or (epoch + 1) % 50 == 0 or epoch == num_epochs - 1:
                print(f"Epoch {epoch+1}/{num_epochs} | "
                      f"Train Genus Loss: {train_genus_loss:.4f}, Period Loss: {train_period_loss:.6f}, Acc: {train_genus_acc:.4f}")


import torch
import numpy as np

def compute_masked_period_loss(pred_period, true_period, genus):
    batch_size = pred_period.shape[0]
    max_genus = pred_period.shape[1]
    row_indices = torch.arange(max_genus, device=pred_period.device).view(1, max_genus, 1)
    col_indices = torch.arange(max_genus, device=pred_period.device).view(1, 1, max_genus)
    genus_expanded = genus.view(batch_size, 1, 1)
    mask = ((row_indices < genus_expanded) & (col_indices < genus_expanded)).float()
    mask = mask.unsqueeze(-1)
    squared_error = (pred_period - true_period) ** 2
    masked_error = squared_error * mask
    total_error = masked_error.sum()
    num_valid_entries = mask.sum()
    loss = total_error / num_valid_entries
    return loss

def check_period_matrix_properties(pred_period, genus):
    batch_size = pred_period.shape[0]
    stats = {
        'symmetric_count': 0,
        'positive_definite_imag_count': 0,
        'reasonable_magnitude_count': 0,
        'total_checked': batch_size
    }
    symmetry_errors = []

    for i in range(batch_size):
        g = genus[i].item()
        pm = pred_period[i, :g, :g, :]
        pm_complex = torch.complex(pm[:, :, 0], pm[:, :, 1])
        symmetry_error = torch.abs(pm_complex - pm_complex.T).max().item()
        symmetry_errors.append(symmetry_error)
        if symmetry_error < 0.1:
            stats['symmetric_count'] += 1

        imag_part = pm[:, :, 1].cpu().numpy()
        try:
            eigenvalues = np.linalg.eigvalsh(imag_part)
            if np.all(eigenvalues > -1e-6):
                stats['positive_definite_imag_count'] += 1
        except np.linalg.LinAlgError:
            pass

        magnitudes = torch.abs(pm_complex)
        max_mag = magnitudes.max().item()
        min_mag = magnitudes[magnitudes > 0].min().item() if torch.any(magnitudes > 0) else 0
        if max_mag < 100 and min_mag > 1e-4:
            stats['reasonable_magnitude_count'] += 1

    stats['avg_symmetry_error'] = np.mean(symmetry_errors)
    stats['max_symmetry_error'] = np.max(symmetry_errors)
    return stats

import torch
from utils import check_period_matrix_properties

def evaluate_with_properties(model, test_loader, device='cpu'):
    model.eval()
    correct_genus_samples = []

    with torch.no_grad():
        for coeffs, true_genus, true_period in test_loader:
            coeffs, true_genus, true_period = coeffs.to(device), true_genus.to(device), true_period.to(device)
            genus_logits, pred_period, pred_genus = model(coeffs)
            correct_mask = (pred_genus == true_genus)
            if correct_mask.any():
                correct_genus_samples.append({
                    'pred_period': pred_period[correct_mask],
                    'genus': pred_genus[correct_mask]
                })

    if not correct_genus_samples:
        print("\nNo samples with correct genus prediction!")
        return

    all_pred_periods = torch.cat([s['pred_period'] for s in correct_genus_samples], dim=0)
    all_genus = torch.cat([s['genus'] for s in correct_genus_samples], dim=0)

    stats = check_period_matrix_properties(all_pred_periods, all_genus)
    total = stats['total_checked']

    print("\n" + "="*60)
    print("MATHEMATICAL PROPERTY CHECK")
    print("(Only for samples with CORRECT genus prediction)")
    print("="*60)
    print(f"\nTotal samples with correct genus: {total}")
    print(f"\nSymmetry:")
    print(f"  Symmetric (error < 0.1): {stats['symmetric_count']}/{total} ({100*stats['symmetric_count']/total:.1f}%)")
    print(f"  Average symmetry error: {stats['avg_symmetry_error']:.6f}")
    print(f"  Max symmetry error: {stats['max_symmetry_error']:.6f}")
    print(f"\nPositive Definite Im(τ):")
    print(f"  Positive definite: {stats['positive_definite_imag_count']}/{total} ({100*stats['positive_definite_imag_count']/total:.1f}%)")
    print(f"\nMagnitude:")
    print(f"  Reasonable range: {stats['reasonable_magnitude_count']}/{total} ({100*stats['reasonable_magnitude_count']/total:.1f}%)")
    print("="*60)

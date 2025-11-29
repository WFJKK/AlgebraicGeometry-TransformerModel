import torch
from torch.utils.data import Dataset
import json

class AlgebraicCurveDataset(Dataset):
    """Dataset for algebraic curves with coefficients and period matrices."""

    def __init__(self, json_path: str):
        with open(json_path, 'r') as f:
            self.data = json.load(f)
        self.max_genus = max(item['genus'] for item in self.data)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        coeffs = torch.tensor(item['coefficients'], dtype=torch.float32)
        genus = item['genus']
        pm_list = item['period_matrix']
        period_matrix_g = torch.tensor(pm_list, dtype=torch.float32)
        period_matrix_padded = torch.zeros(self.max_genus, self.max_genus, 2, dtype=torch.float32)
        period_matrix_padded[:genus, :genus, :] = period_matrix_g
        return coeffs, genus, period_matrix_padded

def collate_variable_length(batch):
    coeffs_list, genus_list, period_matrices = zip(*batch)
    max_len = max(c.shape[0] for c in coeffs_list)
    batch_size = len(coeffs_list)
    padded_coeffs = torch.zeros(batch_size, max_len)
    for i, coeffs in enumerate(coeffs_list):
        padded_coeffs[i, :len(coeffs)] = coeffs
    genus = torch.tensor(genus_list, dtype=torch.long)
    period_matrices = torch.stack(period_matrices)
    return padded_coeffs, genus, period_matrices





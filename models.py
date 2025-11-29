import torch
import torch.nn as nn

class SetTransformerEncoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, num_heads: int = 4, num_layers: int = 2):
        super().__init__()
        self.input_projection = nn.Linear(1, input_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=input_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim,
            batch_first=True,
            dropout=0.1
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.query = nn.Parameter(torch.randn(1, 1, input_dim))
        self.cross_attention = nn.MultiheadAttention(embed_dim=input_dim, num_heads=num_heads, batch_first=True)

    def forward(self, x):
        batch_size = x.shape[0]
        x = x.unsqueeze(-1)
        x = self.input_projection(x)
        x = self.transformer(x)
        query = self.query.expand(batch_size, -1, -1)
        aggregated, _ = self.cross_attention(query, x, x)
        return aggregated.squeeze(1)

class GenusPredictor(nn.Module):
    def __init__(self, encoder_dim: int, hidden_dim: int, max_genus: int):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(encoder_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim // 2, max_genus + 1)
        )

    def forward(self, x):
        return self.fc(x)

class PeriodMatrixPredictor(nn.Module):
    def __init__(self, encoder_dim: int, max_genus: int, hidden_dim: int):
        super().__init__()
        self.max_genus = max_genus
        self.genus_embedding = nn.Embedding(max_genus + 1, encoder_dim // 4)
        self.fc = nn.Sequential(
            nn.Linear(encoder_dim + encoder_dim // 4, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU()
        )
        self.output_head = nn.Linear(hidden_dim // 2, max_genus * max_genus * 2)

    def forward(self, encoded_coeffs, genus):
        batch_size = encoded_coeffs.shape[0]
        genus = genus.to(encoded_coeffs.device)
        genus_emb = self.genus_embedding(genus)
        combined = torch.cat([encoded_coeffs, genus_emb], dim=1)
        features = self.fc(combined)
        output = self.output_head(features)
        period_matrix = output.view(batch_size, self.max_genus, self.max_genus, 2)
        mask = self._create_genus_mask(genus, batch_size, encoded_coeffs.device)
        period_matrix = period_matrix * mask.unsqueeze(-1)
        return period_matrix

    def _create_genus_mask(self, genus, batch_size, device):
        row_indices = torch.arange(self.max_genus, device=device).view(1, self.max_genus, 1)
        col_indices = torch.arange(self.max_genus, device=device).view(1, 1, self.max_genus)
        genus_expanded = genus.view(batch_size, 1, 1)
        mask = ((row_indices < genus_expanded) & (col_indices < genus_expanded)).float()
        return mask

class AlgebraicCurveNet(nn.Module):
    def __init__(self, encoder_dim: int = 256, hidden_dim: int = 512,
                 max_genus: int = 10, num_heads: int = 4, num_layers: int = 2):
        super().__init__()
        self.encoder = SetTransformerEncoder(encoder_dim, hidden_dim, num_heads, num_layers)
        self.genus_predictor = GenusPredictor(encoder_dim, hidden_dim, max_genus)
        self.period_predictor = PeriodMatrixPredictor(encoder_dim, max_genus, hidden_dim)
        self.max_genus = max_genus

    def forward(self, coeffs, genus=None):
        encoded = self.encoder(coeffs)
        genus_logits = self.genus_predictor(encoded)
        predicted_genus = torch.argmax(genus_logits, dim=1)
        genus_for_period = genus if genus is not None else predicted_genus
        period_matrix = self.period_predictor(encoded, genus_for_period)
        return genus_logits, period_matrix, predicted_genus


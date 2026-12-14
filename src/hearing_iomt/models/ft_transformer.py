import torch
from torch import nn


class FTTransformerBackbone(nn.Module):
    def __init__(self, num_features, *, d_model, n_heads, num_layers, dim_feedforward,
                 dropout, use_attention=True):
        super().__init__()
        if not use_attention:
            raise ValueError("FT comparator requires attention over feature tokens")
        self.d_model = d_model
        self.weight = nn.Parameter(torch.empty(num_features, d_model))
        self.bias = nn.Parameter(torch.zeros(num_features, d_model))
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.weight, std=d_model ** -0.5)
        layer = nn.TransformerEncoderLayer(
            d_model, n_heads, dim_feedforward, dropout, batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers, enable_nested_tensor=False)

    def forward(self, values, observed_mask=None):
        if observed_mask is None:
            observed_mask = torch.ones_like(values, dtype=torch.bool)
        if values.ndim != 2 or values.shape != observed_mask.shape:
            raise ValueError("Expected matching [batch, features] values and mask")
        observed_mask = observed_mask.to(device=values.device, dtype=torch.bool)
        values = values.masked_fill(~observed_mask, 0)
        tokens = values.unsqueeze(-1) * self.weight + self.bias
        tokens = torch.cat((self.cls.expand(values.shape[0], -1, -1), tokens), dim=1)
        cls_observed = torch.ones_like(observed_mask[:, :1])
        padding = ~torch.cat((cls_observed, observed_mask), dim=1)
        return self.encoder(tokens, src_key_padding_mask=padding)[:, 0]

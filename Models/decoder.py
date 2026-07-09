import torch
from torch import nn

class CrossAttentionDecoder(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, mlp_dim):
        super().__init__()
        from torch.nn import MultiheadAttention, LayerNorm, Dropout, Sequential, Linear, GELU

        self.layers = nn.ModuleList([])
        for _ in range(depth):        # conv-bn-relu (basic feature extraction)
            self.layers.append(nn.ModuleDict({
                'norm1': LayerNorm(dim),
                'cross_attn': MultiheadAttention(embed_dim=dim, num_heads=heads, batch_first=True),
                'norm2': LayerNorm(dim),
                'mlp': Sequential(
                    Linear(dim, mlp_dim),
                    GELU(),
                    Dropout(0.1),
                    Linear(mlp_dim, dim),
                    Dropout(0.1),
                )
            }))

    def forward(self, query, key_value):
        x = query
        for layer in self.layers:
            q = layer['norm1'](x)
            attn_output, _ = layer['cross_attn'](q, key_value, key_value)
            x = x + attn_output
            x2 = layer['norm2'](x)
            x = x + layer['mlp'](x2)
        return x


class CrossAttentionDecoder1(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, mlp_dim):
        super().__init__()
        from torch.nn import MultiheadAttention, LayerNorm, Dropout, Sequential, Linear, GELU

        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(nn.ModuleDict({
                'norm1': LayerNorm(dim),
                'cross_attn': MultiheadAttention(embed_dim=dim, num_heads=heads, batch_first=True),
                'norm2': LayerNorm(dim),
                'mlp': Sequential(
                    Linear(dim, mlp_dim),
                    GELU(),
                    Dropout(0.1),
                    Linear(mlp_dim, dim),
                    Dropout(0.1),
                )
            }))

    def forward(self, query, key_value, adaptive_scales=None):
        x = query
        for layer in self.layers:
            q = layer['norm1'](x)
            attn_output, attn_weights = layer['cross_attn'](q, key_value, key_value, need_weights=True)
            if adaptive_scales is not None:
                adaptive_scales_expanded = adaptive_scales.unsqueeze(1)
                print(attn_weights.shape)
                print(adaptive_scales_expanded.shape)

                attn_weights = attn_weights * adaptive_scales_expanded
                attn_weights = attn_weights / (attn_weights.sum(dim=-1, keepdim=True) + 1e-6)
                attn_output = torch.bmm(attn_weights, key_value)
            x = x + attn_output
            x2 = layer['norm2'](x)
            x = x + layer['mlp'](x2)
        return x
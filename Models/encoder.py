import torch
from torch import nn
from einops import rearrange, repeat
from einops.layers.torch import Rearrange
from Models.base_models import cnn_extractor
from Models.Transfor import Transformer

class TFR(nn.Module):
    def __init__(self, seq_len, patch_len, num_classes, dim, depth, heads, mlp_dim, channels=12,
                 dim_head=64, dropout=0., emb_dropout=0.):

        super().__init__()

        assert seq_len % patch_len == 0, \
            'The seq_len should be divisible by patch_len.'

        num_patches = seq_len // patch_len

        self.to_patch = nn.Sequential(
            Rearrange('b c (n p1) -> b n c p1', p1=patch_len),
            Rearrange('b n c p1 -> (b n) c p1')
        )
        self.pos_embedding = nn.Parameter(torch.randn(1, num_patches + 1, dim))  # +1 for cls token
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim))
        self.dropout = nn.Dropout(emb_dropout)
        self.transformer = Transformer(dim, depth, heads, dim_head, mlp_dim, dropout)

        self.cnn = cnn_extractor(dim=channels, input_plane=dim // 8)

    def forward(self, x, return_all_layers=False):
        batch, _, time_steps = x.shape

        patches = self.to_patch(x)

        patch2seq = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            Rearrange('(b n) c 1 -> b n c', b=batch)
        )
        tokens = patch2seq(self.cnn(patches))

        cls_tokens = repeat(self.cls_token, '() n d -> b n d', b=batch)
        tokens = torch.cat((cls_tokens, tokens), dim=1)

        tokens += self.pos_embedding[:, :tokens.size(1)]
        tokens = self.dropout(tokens)

        encoded = self.transformer(tokens, return_all_layers=return_all_layers)

        return encoded

def TFR_Encoder(seq_len, patch_len, dim, num_class, in_dim):
    vit = TFR(seq_len=seq_len,
              patch_len=patch_len,
              num_classes=num_class,
              dim=dim,
              depth=6,
              heads=8,
              mlp_dim=dim,
              dropout=0.2,
              emb_dropout=0.1,
              channels=in_dim)
    return vit
from torch import nn
from Models.base_models import MLP
from Models.encoder import TFR_Encoder
from Models.masked_recon import recon



class Model(nn.Module):
    def __init__(self, seq_len, patch_len, dim, num_class, in_dim):
        super(Model, self).__init__()
        self.encoder = TFR_Encoder(seq_len=seq_len, patch_len=patch_len, dim=dim, num_class=num_class, in_dim=in_dim)
        self.crt = recon(encoder=self.encoder, decoder_dim=dim, in_dim=in_dim, patch_len=patch_len)
        self.classifier = MLP(dim, dim // 2, num_class)

    def forward(self, x, x1=None, x_aug1=None, x_aug2=None, ssl=False, ratio=0.5):
        if not ssl:
            features = self.encoder(x)
            return self.classifier(features[:, 0])
        else:
            total_loss = self.crt(x, x1, x_aug1=x_aug1, x_aug2=x_aug2, mask_ratio=ratio)
            return total_loss
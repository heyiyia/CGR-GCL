import torch
from torch import nn
from einops import rearrange, repeat
import torch.nn.functional as F
from einops.layers.torch import Rearrange
from torchvision.models import mobilenet_v3_small
from Models.losses import reconstruction_loss, IDC_loss, contrastive_loss
from Models.decoder import CrossAttentionDecoder
import torch_geometric
from torch_geometric.nn import GATConv, global_mean_pool


class CrossPatchGuidedMasking(nn.Module):
    def __init__(self, prompt_dim, patch_dim, hidden_dim=128):
        super().__init__()
        self.Wl = nn.Linear(prompt_dim, hidden_dim, bias=False)
        self.W = nn.Linear(patch_dim, hidden_dim, bias=False)

    def forward(self, x_prompt_emb, patch_tokens, mask_ratio=0.75):
        b, c, d_l = x_prompt_emb.shape
        x_prompt_emb = x_prompt_emb.permute(0, 2, 1)
        _, n, d = patch_tokens.shape

        proj_prompt = self.Wl(x_prompt_emb)
        proj_patch = self.W(patch_tokens)
        attn_raw = torch.bmm(proj_prompt, proj_patch.transpose(1, 2))
        attn_map = torch.softmax(attn_raw, dim=-1)
        col_sum = attn_map.sum(dim=1)

        num_mask = min(max(int(mask_ratio * n), 0), n - 1)
        num_top = max(int(0.2 * n), 1)
        num_mid = max(int(0.3 * n), 1)

        sorted_indices = torch.argsort(col_sum, dim=1, descending=True)
        top_indices = sorted_indices[:, :num_top]
        mid_indices = sorted_indices[:, num_top:num_top + num_mid]
        rem_indices = sorted_indices[:, num_top + num_mid:]

        top_mask = torch.zeros((b, n), device=patch_tokens.device)
        top_mask.scatter_(1, top_indices, 1.0)

        mid_mask = torch.zeros((b, n), device=patch_tokens.device)
        mid_mask.scatter_(1, mid_indices, 1.0)

        rem_mask = torch.zeros((b, n), device=patch_tokens.device)
        rem_mask.scatter_(1, rem_indices, 1.0)

        top_mask_expanded = F.max_pool1d(top_mask.unsqueeze(1), kernel_size=5, stride=1, padding=2).squeeze(1)
        mid_mask_expanded = F.max_pool1d(mid_mask.unsqueeze(1), kernel_size=3, stride=1, padding=1).squeeze(1)

        combined_mask = top_mask_expanded + mid_mask_expanded + rem_mask

        rand_scores = torch.rand((b, n), device=patch_tokens.device)
        valid_positions = combined_mask > 0
        rand_scores[~valid_positions] = -1.0

        # 获取打乱后截断的索引
        shuffled_indices = torch.argsort(rand_scores, dim=1, descending=True)
        mask_indices_padded = shuffled_indices[:, :num_mask]
        unmask_indices_padded = shuffled_indices[:, num_mask:]

        return mask_indices_padded.long(), unmask_indices_padded.long()


class recon(nn.Module):
    def __init__(
            self,
            encoder,
            decoder_dim,
            decoder_depth=2,
            decoder_heads=8,
            decoder_dim_head=64,
            patch_len=20,
            in_dim=12,
            device='cuda'
    ):
        super().__init__()
        self.encoder = encoder
        num_patches, _ = encoder.pos_embedding.shape[-2:]
        self.to_patch = encoder.to_patch
        pixel_values_per_patch = in_dim * patch_len
        self.patch_dim = in_dim * patch_len
        self.device = device
        self.prompt_encoder = mobilenet_v3_small(weights=None).features

        for param in self.prompt_encoder.parameters():
            param.requires_grad = False

        self.guided_masking = CrossPatchGuidedMasking(prompt_dim=576, patch_dim=self.patch_dim)

        self.mask_token = nn.Parameter(torch.randn(1, decoder_dim))
        self.decoder = CrossAttentionDecoder(
            dim=decoder_dim,
            depth=decoder_depth,
            heads=decoder_heads,
            dim_head=decoder_dim_head,
            mlp_dim=decoder_dim
        )
        self.decoder_pos_emb = nn.Embedding(num_patches, decoder_dim)
        self.to_pixels = nn.Linear(decoder_dim, pixel_values_per_patch)
        self.projs = nn.ModuleList([nn.Linear(decoder_dim, decoder_dim) for _ in range(2)])

        self.gnn_local = GATConv(in_channels=decoder_dim, out_channels=decoder_dim, heads=2, concat=False)
        self.gnn_global = GATConv(in_channels=decoder_dim, out_channels=decoder_dim, heads=2, concat=False)

        self.nt_xent_criterion = contrastive_loss(device=device, batch_size=128, temperature=0.07,
                                                  use_cosine_similarity=True)

    def get_prompt_embedding(self, x_prompt):
        with torch.no_grad():
            feat = self.prompt_encoder(x_prompt)
            b, c, h, w = feat.shape
            feat = feat.view(b, c, h * w)
        return feat

    def build_batch_graph_features(self, x_batch, edge_k=5):
        b, n, d = x_batch.shape
        actual_k = min(edge_k, n - 1)
        if actual_k <= 0:
            return torch.empty((2, 0), dtype=torch.long, device=x_batch.device)

        dist = torch.cdist(x_batch, x_batch)
        dist.diagonal(dim1=-2, dim2=-1).fill_(float('inf'))
        _, knn_indices = torch.topk(dist, k=actual_k, largest=False)

        offsets = torch.arange(b, device=x_batch.device).view(b, 1, 1) * n
        knn_indices = knn_indices + offsets
        col = knn_indices.flatten()

        row_base = torch.arange(n, device=x_batch.device).view(1, n, 1).expand(b, n, actual_k)
        row = (row_base + offsets).flatten()

        return torch.stack([row, col], dim=0)

    def forward(self, x, x_prompt, x_aug1=None, x_aug2=None, mask_ratio=0.75):
        patches = self.to_patch[0](x)
        batch, num_patches, c, length = patches.shape

        prompt_emb = self.get_prompt_embedding(x_prompt)
        patches_flat = rearrange(patches, 'b n c l -> b n (c l)')

        mask_indices, unmask_indices = self.guided_masking(prompt_emb, patches_flat, mask_ratio)

        batch_indices = torch.arange(batch, device=x.device).unsqueeze(1)
        unmasked_patches = patches[batch_indices, unmask_indices]

        tokens = self.encoder.cnn(self.to_patch[1](unmasked_patches))

        Flat = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            Rearrange('(b n) c 1 -> b n c', b=batch)
        )
        tokens = Flat(tokens)

        cls_tokens = repeat(self.encoder.cls_token[:, 0:1, :], '() n d -> b n d', b=batch)
        tokens = torch.cat((cls_tokens, tokens), dim=1)

        cls_pos = self.encoder.pos_embedding[:, 0:1, :].expand(batch, -1, -1)
        patch_pos = self.encoder.pos_embedding[0, unmask_indices + 1, :]
        pos_embedding = torch.cat((cls_pos, patch_pos), dim=1)

        tokens = tokens + pos_embedding
        encoded_tokens = self.encoder.transformer(tokens)

        masked_num = mask_indices.shape[1]
        mask_tokens = repeat(self.mask_token[0], 'd -> b n d', b=batch, n=masked_num)

        decoder_pos_emb = self.decoder_pos_emb(mask_indices)
        mask_tokens = mask_tokens + decoder_pos_emb

        decoded_mask_tokens = self.decoder(mask_tokens, encoded_tokens)

        pred_pixel_values = self.to_pixels(torch.cat((encoded_tokens[:, 1:], decoded_mask_tokens), dim=1))

        combined_indices = torch.cat([unmask_indices, mask_indices], dim=1)
        gathered_patches = patches[batch_indices, combined_indices]
        reordered_patches = rearrange(gathered_patches, 'b n c p -> b n (c p)')

        recon_loss = reconstruction_loss(pred_pixel_values, reordered_patches)

        # =============== 纯 GPU 图构建与特征提取 ===============
        token_f1 = self.encoder(x_aug1)
        token_f2 = self.encoder(x_aug2)
        b, n, d = token_f1.shape

        # 1. 展平批次特征
        batch_x1 = token_f1.view(b * n, d)
        batch_x2 = token_f2.view(b * n, d)

        # 2. 生成 Graph Edge
        batch_edge_index1 = self.build_batch_graph_features(token_f1)
        batch_edge_index2 = self.build_batch_graph_features(token_f2)

        # 3. 生成 PyG Pooling 用的批次标志
        batch_idx = torch.arange(b, device=x.device).repeat_interleave(n)

        # 4. 图特征计算与池化
        local_f1 = self.gnn_local(batch_x1, batch_edge_index1)
        local_f2 = self.gnn_local(batch_x2, batch_edge_index2)

        global_f1 = global_mean_pool(self.gnn_global(batch_x1, batch_edge_index1), batch_idx)
        global_f2 = global_mean_pool(self.gnn_global(batch_x2, batch_edge_index2), batch_idx)

        local_f1_pool = global_mean_pool(local_f1, batch_idx)
        local_f2_pool = global_mean_pool(local_f2, batch_idx)

        local_contrastive_loss = self.nt_xent_criterion(local_f1_pool, local_f2_pool)
        global_contrastive_loss = self.nt_xent_criterion(global_f1, global_f2)

        contr_loss = local_contrastive_loss + global_contrastive_loss
        #total_loss = recon_loss + 0.9 * contr_loss
        total_loss = 0.9 * contr_loss

        return total_loss
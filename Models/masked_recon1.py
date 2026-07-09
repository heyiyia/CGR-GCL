import torch
from torch import nn
from einops import rearrange, repeat
import torch.nn.functional as F
from einops.layers.torch import Rearrange
from torch.nn.utils.rnn import pad_sequence
from torchvision.models import mobilenet_v3_small
from Models.losses import reconstruction_loss, IDC_loss, contrastive_loss
from Models.decoder import CrossAttentionDecoder
import random
import torch_geometric
from torch_geometric.nn import GATConv, global_mean_pool
from torch_geometric.data import Data, Batch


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

        num_mask = int(mask_ratio * n)
        num_mask = min(max(num_mask, 0), n - 1)

        num_top = max(int(0.2 * n), 1)
        num_mid = max(int(0.3 * n), 1)

        sorted_indices = torch.argsort(col_sum, dim=1, descending=True)

        mask_indices_list = []
        for i in range(b):
            mask_set = set()
            top_indices = sorted_indices[i, :num_top]
            for idx in top_indices:
                idx = idx.item()
                for offset in range(-2, 3):
                    neighbor = idx + offset
                    if 0 <= neighbor < n:
                        mask_set.add(neighbor)

            mid_indices = sorted_indices[i, num_top:num_top + num_mid]
            for idx in mid_indices:
                idx = idx.item()
                for offset in range(-1, 2):
                    neighbor = idx + offset
                    if 0 <= neighbor < n:
                        mask_set.add(neighbor)

            remaining = sorted_indices[i, num_top + num_mid:]
            for idx in remaining:
                idx = idx.item()
                mask_set.add(idx)
        # conv-bn-relu (basic feature extraction)
            mask_list = list(mask_set)
            random.shuffle(mask_list)
            if len(mask_list) > num_mask:
                mask_list = mask_list[:num_mask]

            mask_indices = torch.tensor(mask_list, device=patch_tokens.device)
            mask_indices_list.append(mask_indices)

        mask_bool = torch.zeros((b, n), dtype=torch.bool, device=patch_tokens.device)
        for i in range(b):
            mask_bool[i, mask_indices_list[i]] = True

        unmask_indices_list = [torch.arange(n, device=patch_tokens.device)[~mask_bool[i]] for i in range(b)]
        max_unmask_len = max([x.shape[0] for x in unmask_indices_list])
        unmask_indices_padded = torch.zeros((b, max_unmask_len), dtype=torch.long, device=patch_tokens.device)
        for i in range(b):
            l = unmask_indices_list[i].shape[0]
            unmask_indices_padded[i, :l] = unmask_indices_list[i]

        max_mask_len = max([x.shape[0] for x in mask_indices_list])
        mask_indices_padded = torch.zeros((b, max_mask_len), dtype=torch.long, device=patch_tokens.device)
        for i in range(b):
            l = mask_indices_list[i].shape[0]
            mask_indices_padded[i, :l] = mask_indices_list[i]

        return mask_indices_padded, unmask_indices_padded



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

        self.nt_xent_criterion = contrastive_loss(device=device, batch_size=128, temperature=0.07, use_cosine_similarity=True)

    def get_prompt_embedding(self, x_prompt):
        feat = self.prompt_encoder(x_prompt)
        b, c, h, w = feat.shape
        feat = feat.view(b, c, h * w)
        return feat

    # def build_graph_features(self, x, edge_k=5):
    #     from sklearn.neighbors import NearestNeighbors
    #     x_np = x.detach().cpu().numpy()
    #     knn = NearestNeighbors(n_neighbors=edge_k + 1).fit(x_np)
    #     _, indices = knn.kneighbors(x_np)
    #     edge_index = []
    #     for i, neighbors in enumerate(indices):
    #         for j in neighbors[1:]:
    #             edge_index.append([i, j])
    #     edge_index = torch.tensor(edge_index).t().contiguous().to(x.device)
    #     return edge_index

    def build_graph_features(self, x, edge_k=5):
        dist = torch.cdist(x, x)
        dist.fill_diagonal_(float('inf'))
        _, knn_indices = torch.topk(
            dist,
            k=edge_k,
            largest=False
        )
        N = x.size(0)
        row = torch.arange(N, device=x.device).repeat_interleave(edge_k)
        col = knn_indices.reshape(-1)
        edge_index = torch.stack([row, col], dim=0)
        return edge_index


    def forward(self, x, x_prompt, x_aug1=None, x_aug2=None, mask_ratio=0.75):
        patches = self.to_patch[0](x)
        batch, num_patches, c, length = patches.shape

        prompt_emb = self.get_prompt_embedding(x_prompt)
        patches_flat = rearrange(patches, 'b n c l -> b n (c l)')

        mask_indices, unmask_indices = self.guided_masking(prompt_emb, patches_flat, mask_ratio)
        unmasked_patches = []
        for i in range(batch):
            valid_len = (unmask_indices[i] != 0).sum().item() if (unmask_indices[i] != 0).any() else unmask_indices.shape[1]
            idxs = unmask_indices[i, :valid_len]
            unmasked_patches.append(patches[i, idxs])

        unmasked_patches = pad_sequence(unmasked_patches, batch_first=True)

        tokens = self.encoder.cnn(self.to_patch[1](unmasked_patches))

        Flat = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            Rearrange('(b n) c 1 -> b n c', b=batch)
        )
        tokens = Flat(tokens)

        cls_tokens = repeat(self.encoder.cls_token[:, 0:1, :], '() n d -> b n d', b=batch)
        tokens = torch.cat((cls_tokens, tokens), dim=1)

        pos_embedding = torch.cat((
            self.encoder.pos_embedding[:, 0:1, :],
            self.encoder.pos_embedding[:, unmask_indices[0] + 1, :]
        ), dim=1)

        tokens = tokens + pos_embedding
        encoded_tokens = self.encoder.transformer(tokens)

        masked_num = mask_indices.shape[1]  # (b, n_mask)
        mask_tokens = repeat(self.mask_token[0], 'd -> b n d', b=batch, n=masked_num)

        decoder_pos_emb = self.decoder_pos_emb(mask_indices)
        mask_tokens = mask_tokens + decoder_pos_emb

        decoded_mask_tokens = self.decoder(mask_tokens, encoded_tokens)

        pred_pixel_values = self.to_pixels(torch.cat((encoded_tokens[:, 1:], decoded_mask_tokens), dim=1))

        reordered_patches = rearrange(patches[:, torch.cat((unmask_indices[0], mask_indices[0]))], 'b n c p -> b n (c p)')

        recon_loss = reconstruction_loss(pred_pixel_values, reordered_patches)

        token_f1 = self.encoder(x_aug1)
        token_f2 = self.encoder(x_aug2)

        graph_list_f1, graph_list_f2 = [], []
        for i in range(token_f1.shape[0]):
            nodes1 = token_f1[i]
            nodes2 = token_f2[i]

            edge_index1 = self.build_graph_features(nodes1)
            edge_index2 = self.build_graph_features(nodes2)
            graph_list_f1.append(Data(x=nodes1, edge_index=edge_index1))
            graph_list_f2.append(Data(x=nodes2, edge_index=edge_index2))

        batch1 = Batch.from_data_list(graph_list_f1)
        batch2 = Batch.from_data_list(graph_list_f2)

        local_f1 = self.gnn_local(batch1.x, batch1.edge_index)
        local_f2 = self.gnn_local(batch2.x, batch2.edge_index)

        global_f1 = global_mean_pool(self.gnn_global(batch1.x, batch1.edge_index), batch1.batch)
        global_f2 = global_mean_pool(self.gnn_global(batch2.x, batch2.edge_index), batch2.batch)

        local_f1_pool = torch.stack([local_f1[batch1.batch == i].mean(0) for i in range(batch1.num_graphs)])
        local_f2_pool = torch.stack([local_f2[batch2.batch == i].mean(0) for i in range(batch2.num_graphs)])

        local_contrastive_loss = self.nt_xent_criterion(local_f1_pool, local_f2_pool)
        global_contrastive_loss = self.nt_xent_criterion(global_f1, global_f2)

        contr_loss = local_contrastive_loss + global_contrastive_loss

        total_loss = recon_loss + 150 * contr_loss

        return total_loss
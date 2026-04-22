import torch
import torch.nn as nn
import torch.nn.functional as F

class SimpleAdapter(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
        )

    def forward(self, x):
        return self.net(x)

class TripartiteObjectEncoderBalanced(nn.Module):
    def __init__(self, d_txt, d_img, n_place, d_model):
        super().__init__()
        self.txt_adapter = SimpleAdapter(d_txt, d_model)
        self.img_adapter = SimpleAdapter(d_img, d_model)
        self.loc_adapter = SimpleAdapter(n_place, d_model)

        # Fusion logits (softmax → modality weights)
        self.logit_txt = nn.Parameter(torch.tensor(0.0))
        self.logit_img = nn.Parameter(torch.tensor(0.0))
        self.logit_loc = nn.Parameter(torch.tensor(0.0))

        self.out_norm = nn.LayerNorm(d_model)

    def forward(self, text_emb=None, img_emb=None, place_cells=None):
        pieces = []
        logits = []

        if text_emb is not None:
            h_txt = self.txt_adapter(text_emb)
            h_txt = F.normalize(h_txt, dim=-1)
            pieces.append(h_txt)
            logits.append(self.logit_txt)

        if img_emb is not None:
            h_img = self.img_adapter(img_emb)
            h_img = F.normalize(h_img, dim=-1)
            pieces.append(h_img)
            logits.append(self.logit_img)

        if place_cells is not None:
            h_loc = self.loc_adapter(place_cells)
            h_loc = F.normalize(h_loc, dim=-1)
            pieces.append(h_loc)
            logits.append(self.logit_loc)

        if len(pieces) == 0:
            raise ValueError("At least one modality must be provided.")

        stacked = torch.stack(pieces, dim=0)      # (M, B, d_model)
        logits_tensor = torch.stack(logits)       # (M,)
        weights = F.softmax(logits_tensor, dim=0) # (M,)

        z = (weights[:, None, None] * stacked).sum(dim=0)  # (B, d_model)
        z = self.out_norm(z)
        return z

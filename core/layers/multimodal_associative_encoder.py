import torch
import torch.nn as nn
import torch.nn.functional as F


class ModalityEncoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 256, out_dim: int = 128, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.net(x)


class ModalityDecoder(nn.Module):
    def __init__(self, latent_dim: int, hidden_dim: int, output_dim: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, z):
        return self.net(z)


class MultimodalAssociativeAutoencoder(nn.Module):
    def __init__(
        self,
        img_dim: int,
        txt_dim: int,
        place_dim: int,
        modality_hidden_dim: int = 256,
        modality_out_dim: int = 128,
        fusion_hidden_dim: int = 256,
        latent_dim: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()

        # Encoders
        self.img_encoder = ModalityEncoder(img_dim, modality_hidden_dim, modality_out_dim, dropout)
        self.txt_encoder = ModalityEncoder(txt_dim, modality_hidden_dim, modality_out_dim, dropout)
        self.place_encoder = ModalityEncoder(place_dim, modality_hidden_dim, modality_out_dim, dropout)

        fused_in_dim = modality_out_dim * 3

        self.fusion_encoder = nn.Sequential(
            nn.Linear(fused_in_dim, fusion_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_hidden_dim, latent_dim),
        )

        # Decoders
        self.img_decoder = ModalityDecoder(latent_dim, fusion_hidden_dim, img_dim, dropout)
        self.txt_decoder = ModalityDecoder(latent_dim, fusion_hidden_dim, txt_dim, dropout)
        self.place_decoder = ModalityDecoder(latent_dim, fusion_hidden_dim, place_dim, dropout)

    def forward(self, img_emb, txt_emb, place_vec):
        h_img = self.img_encoder(img_emb)
        h_txt = self.txt_encoder(txt_emb)
        h_place = self.place_encoder(place_vec)

        fused = torch.cat([h_img, h_txt, h_place], dim=-1)
        z = self.fusion_encoder(fused)

        img_recon = self.img_decoder(z)
        txt_recon = self.txt_decoder(z)
        place_recon = self.place_decoder(z)

        return {
            "z": z,
            "img_recon": img_recon,
            "txt_recon": txt_recon,
            "place_recon": place_recon,
        }

    def encode(self, img_emb, txt_emb, place_vec):
        h_img = self.img_encoder(img_emb)
        h_txt = self.txt_encoder(txt_emb)
        h_place = self.place_encoder(place_vec)
        fused = torch.cat([h_img, h_txt, h_place], dim=-1)
        return self.fusion_encoder(fused)

    def reconstruct_from_partial(self, img_emb=None, txt_emb=None, place_vec=None):
        """
        Allows missing modalities by replacing them with zeros.
        """
        device = None
        batch_size = None

        if img_emb is not None:
            device = img_emb.device
            batch_size = img_emb.shape[0]
        elif txt_emb is not None:
            device = txt_emb.device
            batch_size = txt_emb.shape[0]
        elif place_vec is not None:
            device = place_vec.device
            batch_size = place_vec.shape[0]
        else:
            raise ValueError("At least one modality must be provided.")

        if img_emb is None:
            img_emb = torch.zeros(batch_size, self.img_encoder.net[0].in_features, device=device)
        if txt_emb is None:
            txt_emb = torch.zeros(batch_size, self.txt_encoder.net[0].in_features, device=device)
        if place_vec is None:
            place_vec = torch.zeros(batch_size, self.place_encoder.net[0].in_features, device=device)

        return self.forward(img_emb, txt_emb, place_vec)
    

#region Loss functions
def cosine_recon_loss(pred, target):
    pred_norm = F.normalize(pred, dim=-1)
    target_norm = F.normalize(target, dim=-1)
    return 1.0 - (pred_norm * target_norm).sum(dim=-1).mean()


def multimodal_loss(
    outputs,
    img_target,
    txt_target,
    place_target,
    lambda_img=1.0,
    lambda_txt=1.0,
    lambda_place=2.0,
):
    img_mse = F.mse_loss(outputs["img_recon"], img_target)
    txt_mse = F.mse_loss(outputs["txt_recon"], txt_target)
    place_mse = F.mse_loss(outputs["place_recon"], place_target)

    img_cos = cosine_recon_loss(outputs["img_recon"], img_target)
    txt_cos = cosine_recon_loss(outputs["txt_recon"], txt_target)

    img_loss = img_mse + img_cos
    txt_loss = txt_mse + txt_cos
    place_loss = place_mse

    total = (
        lambda_img * img_loss
        + lambda_txt * txt_loss
        + lambda_place * place_loss
    )

    return total, {
        "total": total.item(),
        "img_loss": img_loss.item(),
        "txt_loss": txt_loss.item(),
        "place_loss": place_loss.item(),
        "img_mse": img_mse.item(),
        "txt_mse": txt_mse.item(),
        "place_mse": place_mse.item(),
        "img_cos": img_cos.item(),
        "txt_cos": txt_cos.item(),
    }
#endregion

#region dropout for later
import random


def apply_modality_dropout(batch, drop_prob=0.3):
    img = batch["img_emb"].clone()
    txt = batch["txt_emb"].clone()
    place = batch["place_vec"].clone()

    if random.random() < drop_prob:
        img.zero_()

    if random.random() < drop_prob:
        txt.zero_()

    if random.random() < drop_prob:
        place.zero_()

    # avoid dropping all three
    if img.abs().sum() == 0 and txt.abs().sum() == 0 and place.abs().sum() == 0:
        choice = random.choice(["img", "txt", "place"])
        if choice == "img":
            img = batch["img_emb"].clone()
        elif choice == "txt":
            txt = batch["txt_emb"].clone()
        else:
            place = batch["place_vec"].clone()

    return img, txt, place
#endregion

#region training
from torch.utils.data import DataLoader


def train_model(
    model,
    train_dataset,
    val_dataset=None,
    epochs=50,
    batch_size=64,
    lr=1e-3,
    device="cuda" if torch.cuda.is_available() else "cpu",
    modality_dropout_prob=0.2,
):
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size) if val_dataset is not None else None

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0

        for batch in train_loader:
            img = batch["img_emb"].to(device)
            txt = batch["txt_emb"].to(device)
            place = batch["place_vec"].to(device)

            # modality dropout for associative robustness
            batch_for_dropout = {
                "img_emb": img,
                "txt_emb": txt,
                "place_vec": place,
            }
            img_in, txt_in, place_in = apply_modality_dropout(
                batch_for_dropout,
                drop_prob=modality_dropout_prob
            )

            outputs = model(img_in, txt_in, place_in)
            loss, metrics = multimodal_loss(outputs, img, txt, place)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        avg_train_loss = running_loss / len(train_loader)

        if val_loader is not None:
            model.eval()
            val_loss_total = 0.0
            with torch.no_grad():
                for batch in val_loader:
                    img = batch["img_emb"].to(device)
                    txt = batch["txt_emb"].to(device)
                    place = batch["place_vec"].to(device)

                    outputs = model(img, txt, place)
                    loss, _ = multimodal_loss(outputs, img, txt, place)
                    val_loss_total += loss.item()

            avg_val_loss = val_loss_total / len(val_loader)
            print(f"Epoch {epoch+1}/{epochs} | train_loss={avg_train_loss:.4f} | val_loss={avg_val_loss:.4f}")
        else:
            print(f"Epoch {epoch+1}/{epochs} | train_loss={avg_train_loss:.4f}")

    return model
#endregion
import argparse
from pathlib import Path

import torch

from core.data.multimodal_npz_dataset import NpzMultimodalDataset, make_train_val_split
from core.layers.multimodal_associative_encoder import MultimodalAssociativeAutoencoder, train_model


def main():
    parser = argparse.ArgumentParser(description="Train multimodal associative autoencoder from NPZ shards")
    parser.add_argument("--dataset-dir", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--latent-dim", type=int, default=64)
    parser.add_argument("--modality-hidden-dim", type=int, default=256)
    parser.add_argument("--modality-out-dim", type=int, default=128)
    parser.add_argument("--fusion-hidden-dim", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--save-path", type=str, default="checkpoints/multimodal_associative_autoencoder.pt")
    args = parser.parse_args()

    dataset = NpzMultimodalDataset(args.dataset_dir)
    train_ds, val_ds = make_train_val_split(dataset, val_ratio=args.val_ratio)

    sample = dataset[0]
    img_dim = int(sample["img_emb"].shape[-1])
    txt_dim = int(sample["txt_emb"].shape[-1])
    place_dim = int(sample["place_vec"].shape[-1])

    model = MultimodalAssociativeAutoencoder(
        img_dim=img_dim,
        txt_dim=txt_dim,
        place_dim=place_dim,
        modality_hidden_dim=args.modality_hidden_dim,
        modality_out_dim=args.modality_out_dim,
        fusion_hidden_dim=args.fusion_hidden_dim,
        latent_dim=args.latent_dim,
        dropout=args.dropout,
    )

    model = train_model(
        model=model,
        train_dataset=train_ds,
        val_dataset=val_ds if len(val_ds) > 0 else None,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
    )

    save_path = Path(args.save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), save_path)
    print(f"Saved model to {save_path}")


if __name__ == "__main__":
    main()

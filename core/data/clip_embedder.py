import numpy as np
import torch
from PIL import Image


class CLIPEmbedder:
    """Thin wrapper around OpenCLIP for image/text embedding extraction."""

    def __init__(
        self,
        model_name: str = "ViT-B-32",
        pretrained: str = "openai",
        device: str | None = None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        try:
            import open_clip
        except Exception as exc:
            raise ImportError(
                "open_clip_torch is required for CLIP embedding extraction. "
                "Install it with: pip install open_clip_torch"
            ) from exc

        model, _, preprocess = open_clip.create_model_and_transforms(
            model_name,
            pretrained=pretrained,
            device=self.device,
        )
        tokenizer = open_clip.get_tokenizer(model_name)

        self.model = model.eval()
        self.preprocess = preprocess
        self.tokenizer = tokenizer

    @torch.no_grad()
    def encode_image(self, image_rgb: np.ndarray) -> np.ndarray:
        """image_rgb: uint8 numpy array of shape [H, W, 3]."""
        if image_rgb.dtype != np.uint8:
            image_rgb = image_rgb.astype(np.uint8)
        pil_image = Image.fromarray(image_rgb)
        img_tensor = self.preprocess(pil_image).unsqueeze(0).to(self.device)
        features = self.model.encode_image(img_tensor)
        features = torch.nn.functional.normalize(features, dim=-1)
        return features.squeeze(0).detach().cpu().float().numpy()

    @torch.no_grad()
    def encode_text(self, text: str) -> np.ndarray:
        tokens = self.tokenizer([text]).to(self.device)
        features = self.model.encode_text(tokens)
        features = torch.nn.functional.normalize(features, dim=-1)
        return features.squeeze(0).detach().cpu().float().numpy()

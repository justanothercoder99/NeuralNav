import torch

from transformers import CLIPProcessor, CLIPModel

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

clip_model_name = "openai/clip-vit-base-patch32" # "clip-vit-large-patch14-336" is better but much slower
clip_model = CLIPModel.from_pretrained(clip_model_name).to(device)
clip_processor = CLIPProcessor.from_pretrained(clip_model_name)

# Freeze CLIP so we only train your encoder
for p in clip_model.parameters():
    p.requires_grad = False


from typing import List
from PIL import Image

def get_clip_embeddings(images, texts):
    """
    images: list of tensors (B, 3, 224, 224) or list of PIL Images
    texts:  list of strings, len B

    Returns:
        text_emb: (B, d_clip)
        img_emb:  (B, d_clip)
    """
    # CLIPProcessor expects PIL images or tensors; we pass tensors
    inputs = clip_processor(
        text=texts,
        images=images,
        return_tensors="pt",
        padding=True
    ).to(device)

    with torch.no_grad():
        outputs = clip_model(**inputs)
        text_emb = outputs.text_embeds      # (B, d_clip)
        img_emb  = outputs.image_embeds     # (B, d_clip)

    return text_emb, img_emb

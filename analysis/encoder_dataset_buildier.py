import torch
from torch.utils.data import Dataset, DataLoader
from torchvision.datasets import CIFAR100
import torchvision.transforms as T

class CIFAR100WithPlaceCells(Dataset):
    def __init__(self, root, train, place_bank, download=True):
        """
        place_bank: torch.Tensor of shape (N_place_patterns, n_place)
        """
        self.base = CIFAR100(
            root=root,
            train=train,
            download=download,
            transform=T.Compose([
                T.Resize((224, 224)),  # upscale for CLIP
                T.ToTensor(),
                T.Normalize(
                    mean=(0.48145466, 0.4578275, 0.40821073),  # CLIP mean
                    std=(0.26862954, 0.26130258, 0.27577711),  # CLIP std
                ),
            ])
        )
        self.place_bank = place_bank
        self.n_patterns, self.n_place = place_bank.shape

        # Pre-sample a random place-cell pattern index for each image
        N = len(self.base)
        self.place_indices = torch.randint(
            low=0,
            high=self.n_patterns,
            size=(N,)
        )

        # CIFAR100 class names (base.classes is a list of strings)
        self.class_names = self.base.classes

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        img, label = self.base[idx]  # img: tensor, label: int
        place_idx = self.place_indices[idx].item()
        place_vec = self.place_bank[place_idx]   # (n_place,)

        class_name = self.class_names[label]
        # Use a CLIP-style prompt; or just class_name if you want
        text = f"a photo of a {class_name}"

        return {
            "image": img,             # (3, 224, 224)
            "text": text,             # string
            "place_vec": place_vec,   # (n_place,)
            "label": label,           # optional
        }

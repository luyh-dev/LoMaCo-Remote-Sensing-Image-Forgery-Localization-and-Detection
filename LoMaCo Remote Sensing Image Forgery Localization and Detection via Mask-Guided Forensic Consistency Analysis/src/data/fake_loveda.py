"""Official Fake-LoveDA splits, with the project's 512-to-256 evaluation convention."""
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset


class FakeLoveDA(Dataset):
    counts = {"train": {"gt": 1724, "lama": 2564, "repaint": 2564},
              "test": {"gt": 428, "lama": 644, "repaint": 648}}

    def __init__(self, args, train=True):
        self.root = Path(args.loveda_root)
        self.split = "train" if train else "test"
        folder = self.root / self.split
        self.records = []
        self.images_lr = []
        mask_names = []
        real_mask = self.root / "gt_mask/gt_mask.png"
        with Image.open(real_mask) as im:
            if im.size != (512, 512) or im.convert("L").getextrema() != (255, 255):
                raise ValueError(f"Unexpected real-image mask: {real_mask}")
        self.real_mask = torch.ones((256, 256), dtype=torch.uint8)
        for group, count in self.counts[self.split].items():
            files = sorted((folder/group).glob("*.png"))
            if len(files) != count:
                raise ValueError(f"{folder/group}: expected {count} images, found {len(files)}")
            for path in files:
                mask = None if group == "gt" else folder/"inpainted_mask"/path.name
                if mask is not None:
                    mask_names.append(mask.name)
                self.records.append((path, mask))
                self.images_lr.append(str(path))
        if len(set(mask_names)) != len(mask_names) or set(mask_names) != {p.name for p in (folder/"inpainted_mask").glob("*.png")}:
            raise ValueError(f"Image and edit-mask filenames do not match in {folder}")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        path, mask = self.records[index]
        with Image.open(path) as im:
            if im.size != (512, 512):
                raise ValueError(f"Unexpected image shape: {path}")
            image = np.array(im.convert("RGB").resize((256, 256), Image.Resampling.BILINEAR))
        if mask is None:
            target = self.real_mask
        else:
            with Image.open(mask) as im:
                if im.size != (512, 512):
                    raise ValueError(f"Unexpected mask shape: {mask}")
                raw = np.array(im.convert("L").resize((256, 256), Image.Resampling.NEAREST))
            if not np.all((raw == 0) | (raw == 255)) or not np.any(raw == 0):
                raise ValueError(f"Expected a binary mask with edited pixels: {mask}")
            target = torch.from_numpy(raw // 255)
        return torch.from_numpy(image).permute(2, 0, 1).float().div_(255), target, int(mask is None), str(path)

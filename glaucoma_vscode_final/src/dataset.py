"""
Dataset & DataLoader untuk RIM-ONE DL
"""
import os, sys
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader, Subset, WeightedRandomSampler
from torchvision import transforms

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import CLASSES, CLASS_TO_IDX, IMG_SIZE, TTA_PHASES


def get_transforms(phase='train', size=IMG_SIZE):
    mean = [0.485, 0.456, 0.406]
    std  = [0.229, 0.224, 0.225]
    norm = [transforms.ToTensor(), transforms.Normalize(mean, std)]

    if phase == 'train':
        return transforms.Compose([
            transforms.Resize((288, 288)),
            transforms.RandomCrop(size),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(30),
            transforms.ColorJitter(0.4, 0.4, 0.2, 0.05),
            transforms.RandomApply([transforms.GaussianBlur(3)], p=0.3),
        ] + norm + [transforms.RandomErasing(p=0.3, scale=(0.02, 0.12))])

    tta_map = {
        'tta1': transforms.RandomHorizontalFlip(p=1.0),
        'tta2': transforms.RandomVerticalFlip(p=1.0),
        'tta3': transforms.RandomRotation((90, 90)),
        'tta4': transforms.RandomRotation((-90, -90)),
        'tta5': transforms.RandomRotation((180, 180)),
    }
    base = [transforms.Resize((size, size))]
    if phase in tta_map:
        return transforms.Compose(base + [tta_map[phase]] + norm)
    return transforms.Compose(base + norm)


class RIMONEDataset(Dataset):
    """
    RIM-ONE DL Dataset.

    Struktur folder:
        base_dir/
            train/Normal/*.png
            train/Glaucoma/*.png
            test/Normal/*.png
            test/Glaucoma/*.png
    """
    def __init__(self, base_dir, phase='train', transform=None, verbose=True):
        self.transform = transform
        self.samples, self.labels = [], []

        sub = os.path.join(base_dir, phase)
        for cls in CLASSES:
            d = os.path.join(sub, cls)
            if not os.path.exists(d):
                d = os.path.join(sub, cls.lower())
            if not os.path.exists(d):
                continue
            lbl = CLASS_TO_IDX[cls]
            for f in sorted(os.listdir(d)):
                if f.lower().endswith(('.png', '.jpg', '.jpeg')):
                    self.samples.append(os.path.join(d, f))
                    self.labels.append(lbl)

        self.labels = np.array(self.labels)
        if verbose:
            n = (self.labels == 0).sum()
            g = (self.labels == 1).sum()
            print(f'  [{phase}] Normal={n}, Glaucoma={g}, Total={len(self.labels)}')

    def __len__(self): return len(self.samples)

    def __getitem__(self, i):
        img = Image.open(self.samples[i]).convert('RGB')
        if self.transform: img = self.transform(img)
        return img, self.labels[i]

    def get_sample_weights(self):
        counts = np.bincount(self.labels)
        return torch.FloatTensor((1.0 / counts)[self.labels])


if __name__ == '__main__':
    from config import RANDOM_SPLIT_DIR
    ds = RIMONEDataset(RANDOM_SPLIT_DIR, 'train', get_transforms('train'))
    img, lbl = ds[0]
    print(f'Image: {img.shape}, Label: {lbl} ({CLASSES[lbl]})')
    print('Dataset OK!')

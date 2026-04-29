import os
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision.io import decode_image
import albumentations as A
from albumentations.pytorch import ToTensorV2
from .configs import *


class_rgb_df = pd.read_csv(CLASS_RGB_PATH)
class_to_rgb = class_rgb_df.set_index('name')['r g b'.split()].apply(tuple, axis=1).to_dict()  # "Void" class index is 30.

def rgb_to_mask(label):
    """Turn label tensor(3,H,W) to mask tensor(H,W)"""
    label = label.permute(1,2,0).cpu().numpy()
    h,w,_ = label.shape
    mask = np.zeros((h,w), dtype=np.int64)
    for i, cls in enumerate(class_to_rgb):
        rgb = class_to_rgb[cls]
        pos = np.all(label == rgb, axis=-1)
        mask[pos] = i
        
    return torch.from_numpy(mask)


class CamVid(Dataset):

    def __init__(self, root, train, transform=None):
        """
        root: the directory that contains train/ val/ and test/
        train (bool): True gets the training set, False gets the test set, val set not implemented
        transform (default=None)
        """
        self.images_dir = os.path.join(root, "train") if train else os.path.join(root, "test")
        self.labels_dir = os.path.join(root, "train_labels") if train else os.path.join(root, "test_labels")
        self.images_path = sorted([os.path.join(self.images_dir, f) for f in os.listdir(self.images_dir) if f.endswith(".png")])
        self.labels_path = sorted([os.path.join(self.labels_dir, f) for f in os.listdir(self.labels_dir) if f.endswith("_L.png")])
        self.transform = transform

    def __len__(self):
        return len(self.images_path)

    def __getitem__(self, idx):
        img = decode_image(self.images_path[idx])
        label = decode_image(self.labels_path[idx])
        label = rgb_to_mask(label)
        if self.transform:
            transformed = self.transform(image=img.permute(1,2,0).cpu().numpy(), mask=label.cpu().numpy())
            img = transformed["image"]
            label = transformed["mask"].long()
        return img, label


train_transform = A.Compose([
    A.Resize(height=512, width=512),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2()
])

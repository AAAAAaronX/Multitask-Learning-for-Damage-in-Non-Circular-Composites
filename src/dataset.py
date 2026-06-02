import os
import numpy as np
import pandas as pd
import cv2
import torch
from torch.utils.data import Dataset

from .config import CONFIG


class CompositeDataset(Dataset):
    def __init__(self, file_ids, root_dir, normalizer, mode='train', transform=None):
        self.file_ids = file_ids
        self.root_dir = root_dir
        self.normalizer = normalizer
        self.mode = mode
        self.transform = transform
        self.shape_to_idx = {s: i for i, s in enumerate(CONFIG['SHAPES'])}

    def __len__(self):
        return len(self.file_ids)

    def __getitem__(self, idx):
        shape, fid = self.file_ids[idx]

        rve_path = os.path.join(self.root_dir, 'O-C-out', shape, f'{shape}-O', f'{fid}.png')
        mask_path = os.path.join(self.root_dir, 'mask', shape, f'{fid}.png')
        csv_path = os.path.join(self.root_dir, 'O-C-out', shape, f'{shape}-SS', f'{fid}.csv')

        image = cv2.imread(rve_path, cv2.IMREAD_GRAYSCALE)
        image = cv2.resize(image, (CONFIG['IMG_SIZE'], CONFIG['IMG_SIZE']))
        image = image.astype(np.float32) / 255.0
        image = image[:, :, np.newaxis]

        mask_src = cv2.imread(mask_path)
        mask = np.zeros((mask_src.shape[0], mask_src.shape[1]), dtype=np.float32)
        is_crack = (mask_src[:, :, 2] > 150) & (mask_src[:, :, 0] < 100) & (mask_src[:, :, 1] < 100)
        mask[is_crack] = 1.0
        mask = cv2.resize(mask, (CONFIG['IMG_SIZE'], CONFIG['IMG_SIZE']), interpolation=cv2.INTER_NEAREST)
        mask = mask[:, :, np.newaxis]

        df = pd.read_csv(csv_path)
        strain = df.iloc[:CONFIG['NUM_POINTS'], 1].values.astype(np.float32)
        stress = df.iloc[:CONFIG['NUM_POINTS'], 2].values.astype(np.float32)

        if len(strain) < CONFIG['NUM_POINTS']:
            pad = CONFIG['NUM_POINTS'] - len(strain)
            strain = np.pad(strain, (0, pad), 'edge')
            stress = np.pad(stress, (0, pad), 'edge')

        curve_raw = np.concatenate([strain, stress])
        curve_norm = self.normalizer.normalize(curve_raw, shape)

        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented['image']
            mask = augmented['mask']
        else:
            image = torch.from_numpy(image).float()
            mask = torch.from_numpy(mask).float()

        if image.ndim == 3 and image.shape[-1] == 1:
            image = image.permute(2, 0, 1)
        if mask.ndim == 3 and mask.shape[-1] == 1:
            mask = mask.permute(2, 0, 1)

        curve_target = torch.from_numpy(curve_norm).float()
        shape_idx = self.shape_to_idx[shape]

        return image, mask, curve_target, shape_idx, curve_raw, fid

import os
import glob
import random
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import albumentations as A
from albumentations.pytorch import ToTensorV2
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from .config import CONFIG
from .dataset import CompositeDataset


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_all_file_ids():
    all_files = []
    for shape in CONFIG['SHAPES']:
        img_dir = os.path.join(CONFIG['ROOT_DIR'], 'O-C-out', shape, f'{shape}-O')
        paths = glob.glob(os.path.join(img_dir, '*.png'))
        ids = [os.path.basename(p).split('.')[0] for p in paths]
        all_files.extend([(shape, i) for i in ids])
    return all_files


def create_dataloaders(train_files, val_files, test_files, normalizer):
    train_transform = A.Compose([
        A.HorizontalFlip(p=0.5), A.VerticalFlip(p=0.5), A.RandomRotate90(p=0.5), ToTensorV2()
    ])
    val_transform = A.Compose([ToTensorV2()])

    train_ds = CompositeDataset(train_files, CONFIG['ROOT_DIR'], normalizer, transform=train_transform)
    val_ds = CompositeDataset(val_files, CONFIG['ROOT_DIR'], normalizer, transform=val_transform)
    test_ds = CompositeDataset(test_files, CONFIG['ROOT_DIR'], normalizer, transform=val_transform)

    train_loader = DataLoader(train_ds, batch_size=CONFIG['BATCH_SIZE'], shuffle=True, num_workers=4)
    val_loader = DataLoader(val_ds, batch_size=CONFIG['BATCH_SIZE'], shuffle=False, num_workers=2)
    test_loader = DataLoader(test_ds, batch_size=CONFIG['BATCH_SIZE'], shuffle=False, num_workers=2)

    return train_loader, val_loader, test_loader


def plot_history(history, save_dir):
    plt.figure(figsize=(20, 5))
    plt.subplot(1, 4, 1)
    plt.plot(history['train_loss'], label='Train Loss')
    plt.plot(history['val_loss'], label='Val Loss')
    plt.legend()
    plt.subplot(1, 4, 2)
    plt.plot(history['val_dice'], label='Dice')
    plt.legend()
    plt.subplot(1, 4, 3)
    plt.plot(history['val_iou'], label='IoU')
    plt.legend()
    plt.subplot(1, 4, 4)
    plt.plot(history['val_f1'], label='F1')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'training_history.png'))
    plt.close()


class ConstraintNormalizer:
    """Physics-based min/max normalizer for stress-strain curves per shape."""

    def __init__(self, stats=None):
        self.stats = stats if stats else {}
        self.epsilon = 1e-8

    def fit(self, root_dir, shapes):
        print("Precomputing physics bounds (Min/Max Constraint)...")
        stats = {}
        for shape in shapes:
            csv_dir = os.path.join(root_dir, 'O-C-out', shape, f'{shape}-SS')
            csv_paths = glob.glob(os.path.join(csv_dir, '*.csv'))

            strain_list = []
            stress_list = []

            for p in tqdm(csv_paths, desc=f"Scanning {shape}"):
                df = pd.read_csv(p)
                strain = df.iloc[:CONFIG['NUM_POINTS'], 1].values
                stress = df.iloc[:CONFIG['NUM_POINTS'], 2].values

                if len(strain) < CONFIG['NUM_POINTS']:
                    pad_width = CONFIG['NUM_POINTS'] - len(strain)
                    strain = np.pad(strain, (0, pad_width), 'edge')
                    stress = np.pad(stress, (0, pad_width), 'edge')

                strain_list.append(strain)
                stress_list.append(stress)

            strain_arr = np.array(strain_list)
            stress_arr = np.array(stress_list)

            stats[shape] = {
                'strain_min': np.min(strain_arr, axis=0),
                'strain_max': np.max(strain_arr, axis=0),
                'stress_min': np.min(stress_arr, axis=0),
                'stress_max': np.max(stress_arr, axis=0)
            }
        self.stats = stats
        return self.stats

    def normalize(self, curve_data, shape_type):
        strain = curve_data[:CONFIG['NUM_POINTS']]
        stress = curve_data[CONFIG['NUM_POINTS']:]

        s_min = self.stats[shape_type]['strain_min']
        s_max = self.stats[shape_type]['strain_max']
        st_min = self.stats[shape_type]['stress_min']
        st_max = self.stats[shape_type]['stress_max']

        strain_norm = (strain - s_min) / (s_max - s_min + self.epsilon)
        stress_norm = (stress - st_min) / (st_max - st_min + self.epsilon)

        return np.concatenate([strain_norm, stress_norm])

    def denormalize(self, curve_norm, shape_type):
        is_tensor = torch.is_tensor(curve_norm)
        if is_tensor:
            curve_norm = curve_norm.detach().cpu().numpy()

        strain_norm = curve_norm[..., :CONFIG['NUM_POINTS']]
        stress_norm = curve_norm[..., CONFIG['NUM_POINTS']:]

        s_min = self.stats[shape_type]['strain_min']
        s_max = self.stats[shape_type]['strain_max']
        st_min = self.stats[shape_type]['stress_min']
        st_max = self.stats[shape_type]['stress_max']

        strain_real = strain_norm * (s_max - s_min) + s_min
        stress_real = stress_norm * (st_max - st_min) + st_min

        real = np.concatenate([strain_real, stress_real], axis=-1)
        if is_tensor:
            return torch.from_numpy(real)
        return real

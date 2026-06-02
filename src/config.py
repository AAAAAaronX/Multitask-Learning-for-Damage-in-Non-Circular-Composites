import torch

CONFIG = {
    'ROOT_DIR': '/openbayes/home',
    'IMG_SIZE': 256,
    'BATCH_SIZE': 16,
    'LR': 1e-4,
    'EPOCHS': 100,
    'PATIENCE': 10,
    'NUM_POINTS': 50,
    'SHAPES': ['circle', 'ellipse', 'kidney', 'square', 'triangle'],
    'DEVICE': 'cuda' if torch.cuda.is_available() else 'cpu',
    'SEED': 42,
    'N_SPLITS': 5,
    'MODES': ['seg_only', 'reg_only', 'mtl_no_bridge', 'full']
}

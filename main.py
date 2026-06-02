import os
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import KFold, train_test_split

from src.config import CONFIG
from src.utils import set_seed, get_all_file_ids, create_dataloaders, plot_history, ConstraintNormalizer
from src.models import YNet
from src.losses import DiceLoss
from src.train import train_one_epoch, validate
from src.evaluate import visualize_and_save_all
from src.early_stopping import EarlyStopping

TIMESTAMP = time.strftime("%Y%m%d_%H%M%S")
BASE_OUTPUT_ROOT = f"./experiments/CV5_{TIMESTAMP}"


def main():
    print(f"=== Experiment Base Output Dir: {BASE_OUTPUT_ROOT} ===")
    os.makedirs(BASE_OUTPUT_ROOT, exist_ok=True)

    set_seed(CONFIG['SEED'])

    all_files = get_all_file_ids()
    print(f"Total dataset size: {len(all_files)}")

    normalizer = ConstraintNormalizer()
    if os.path.exists('bounds_stats.npy'):
        normalizer.stats = np.load('bounds_stats.npy', allow_pickle=True).item()
        print("Loaded cached physics bounds.")
    else:
        normalizer.fit(CONFIG['ROOT_DIR'], CONFIG['SHAPES'])
        np.save('bounds_stats.npy', normalizer.stats)

    kf = KFold(n_splits=CONFIG['N_SPLITS'], shuffle=True, random_state=CONFIG['SEED'])

    for mode in CONFIG['MODES']:
        print(f"\n" + "=" * 50)
        print(f"STARTING ABLATION MODE: {mode.upper()}")
        print("=" * 50)

        mode_output_dir = os.path.join(BASE_OUTPUT_ROOT, mode)
        os.makedirs(mode_output_dir, exist_ok=True)

        fold_results = []

        for fold, (train_val_idx, test_idx) in enumerate(kf.split(all_files)):
            fold_num = fold + 1
            print(f"\n--- {mode.upper()} | Fold {fold_num}/{CONFIG['N_SPLITS']} ---")

            fold_dir = os.path.join(mode_output_dir, f"fold_{fold_num}")
            checkpoints_dir = os.path.join(fold_dir, "checkpoints")
            results_dir = os.path.join(fold_dir, "results")
            os.makedirs(checkpoints_dir, exist_ok=True)
            os.makedirs(results_dir, exist_ok=True)

            ckpt_path = os.path.join(checkpoints_dir, "best_model.pth")

            train_val_files = [all_files[i] for i in train_val_idx]
            test_files = [all_files[i] for i in test_idx]
            train_files, val_files = train_test_split(
                train_val_files, test_size=0.15, random_state=CONFIG['SEED']
            )

            print(f"  Train: {len(train_files)} | Val: {len(val_files)} | Test: {len(test_files)}")

            train_loader, val_loader, test_loader = create_dataloaders(
                train_files, val_files, test_files, normalizer
            )

            model = YNet(n_shapes=len(CONFIG['SHAPES']), mode=mode).to(CONFIG['DEVICE'])
            optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG['LR'], weight_decay=1e-4)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode='min', factor=0.5, patience=5
            )

            bce_loss, dice_loss, mse_loss = nn.BCEWithLogitsLoss(), DiceLoss(), nn.MSELoss()
            early_stopping = EarlyStopping(patience=CONFIG['PATIENCE'], verbose=False, path=ckpt_path)

            history = {
                'train_loss': [], 'val_loss': [],
                'val_dice': [], 'val_iou': [], 'val_f1': []
            }

            for epoch in range(CONFIG['EPOCHS']):
                t_loss, _, _ = train_one_epoch(
                    model, train_loader, optimizer, bce_loss, dice_loss, mse_loss, CONFIG['DEVICE']
                )
                metrics = validate(model, val_loader, normalizer, CONFIG['DEVICE'])

                scheduler.step(metrics['Loss'])

                history['train_loss'].append(t_loss)
                history['val_loss'].append(metrics['Loss'])
                history['val_dice'].append(metrics['Dice'])
                history['val_iou'].append(metrics['IoU'])
                history['val_f1'].append(metrics['F1'])

                early_stopping(metrics['Loss'], model)
                if early_stopping.early_stop:
                    print(f"    -> Early stopping at epoch {epoch + 1}")
                    break

            plot_history(history, fold_dir)

            print("    -> Evaluating on Test Set...")
            model.load_state_dict(torch.load(ckpt_path))
            fold_metrics = visualize_and_save_all(
                model, test_loader, normalizer, CONFIG['DEVICE'], results_dir, mode
            )
            fold_metrics['Fold'] = fold_num
            fold_results.append(fold_metrics)

            del model, optimizer, train_loader, val_loader, test_loader
            torch.cuda.empty_cache()

        df_cv_results = pd.DataFrame(fold_results)
        df_cv_results.set_index('Fold', inplace=True)
        df_cv_results.loc['Mean'] = df_cv_results.mean()
        df_cv_results.loc['Std'] = df_cv_results.std()

        summary_csv_path = os.path.join(mode_output_dir, f"CV5_Summary_{mode}.csv")
        df_cv_results.to_csv(summary_csv_path)

        print(f"\n=== {mode.upper()} 5-Fold Cross Validation Summary ===")
        print(df_cv_results.loc[['Mean', 'Std']].to_string())


if __name__ == '__main__':
    main()

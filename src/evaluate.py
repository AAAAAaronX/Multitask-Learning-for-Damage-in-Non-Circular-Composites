import os
import numpy as np
import pandas as pd
import cv2
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm
from sklearn.metrics import r2_score, mean_absolute_error

from .config import CONFIG
from .losses import calc_instance_seg_metrics


def visualize_and_save_all(model, loader, normalizer, device, save_root, mode):
    model.eval()

    img_dir = os.path.join(save_root, "images_comparison")
    curve_dir = os.path.join(save_root, "curves_data")
    pred_mask_dir = os.path.join(save_root, "predicted_masks")

    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(curve_dir, exist_ok=True)
    os.makedirs(pred_mask_dir, exist_ok=True)
    for shape in CONFIG['SHAPES']:
        os.makedirs(os.path.join(pred_mask_dir, shape), exist_ok=True)

    summary_metrics = []
    fold_avg_metrics = {'Dice': 0, 'IoU': 0, 'R2_Stress': 0, 'MAE_Stress': 0, 'MAE_Strain': 0}
    total_samples = 0

    with torch.no_grad():
        for img, mask, _, shape_id, curve_raw_gt, fids in tqdm(loader, desc="Testing", leave=False):
            img = img.to(device)
            shape_id_dev = shape_id.to(device)

            pred_mask_logits, pred_curve_norm = model(img, shape_id_dev)

            if pred_mask_logits is not None:
                pred_mask = torch.sigmoid(pred_mask_logits)
                pred_mask_np = pred_mask.cpu().numpy()
            else:
                pred_mask_np = np.zeros((img.size(0), 1, CONFIG['IMG_SIZE'], CONFIG['IMG_SIZE']))

            if pred_curve_norm is not None:
                pred_curve_norm_np = pred_curve_norm.cpu().numpy()
            else:
                pred_curve_norm_np = None

            img_np = img.cpu().numpy()
            mask_np = mask.numpy()
            if torch.is_tensor(curve_raw_gt):
                curve_raw_gt = curve_raw_gt.numpy()

            batch_size = img.size(0)

            for i in range(batch_size):
                fid = fids[i]
                sid = shape_id[i].item()
                shape_name = CONFIG['SHAPES'][sid]

                num_pts = CONFIG['NUM_POINTS']
                gt_real = curve_raw_gt[i]
                gt_strain, gt_stress = gt_real[:num_pts], gt_real[num_pts:]

                r2_val, mae_strain, mae_stress = 0.0, 0.0, 0.0
                if pred_curve_norm_np is not None:
                    pred_real = normalizer.denormalize(pred_curve_norm_np[i], shape_name)
                    p_strain, p_stress = pred_real[:num_pts], pred_real[num_pts:]
                    r2_val = r2_score(gt_stress, p_stress)
                    mae_strain = mean_absolute_error(gt_strain, p_strain)
                    mae_stress = mean_absolute_error(gt_stress, p_stress)

                    df_curve = pd.DataFrame({
                        'Strain_GT': gt_strain, 'Stress_GT': gt_stress,
                        'Strain_Pred': p_strain, 'Stress_Pred': p_stress
                    })
                    df_curve.to_csv(os.path.join(curve_dir, f"{shape_name}_{fid}.csv"), index=False)
                else:
                    p_strain, p_stress = np.zeros(num_pts), np.zeros(num_pts)

                curr_img = img_np[i].squeeze()
                curr_gt_mask = mask_np[i].squeeze()
                inst_dice, inst_iou = 0.0, 0.0

                if pred_mask_logits is not None:
                    curr_pred_mask = pred_mask_np[i].squeeze()
                    curr_pred_mask_bin = (curr_pred_mask > 0.5).astype(np.float32)
                    inst_dice, inst_iou = calc_instance_seg_metrics(curr_pred_mask_bin, curr_gt_mask)
                    cv2.imwrite(
                        os.path.join(pred_mask_dir, shape_name, f"{fid}.png"),
                        (curr_pred_mask_bin * 255).astype(np.uint8)
                    )
                else:
                    curr_pred_mask_bin = np.zeros_like(curr_gt_mask)

                total_samples += 1
                if pred_mask_logits is not None:
                    fold_avg_metrics['Dice'] += inst_dice
                    fold_avg_metrics['IoU'] += inst_iou
                if pred_curve_norm_np is not None:
                    fold_avg_metrics['R2_Stress'] += r2_val
                    fold_avg_metrics['MAE_Stress'] += mae_stress
                    fold_avg_metrics['MAE_Strain'] += mae_strain

                summary_metrics.append({
                    'Shape': shape_name, 'ID': fid,
                    'Seg_Dice': inst_dice if pred_mask_logits is not None else None,
                    'Seg_IoU': inst_iou if pred_mask_logits is not None else None,
                    'R2_Stress': r2_val if pred_curve_norm_np is not None else None,
                    'MAE_Stress': mae_stress if pred_curve_norm_np is not None else None,
                    'MAE_Strain': mae_strain if pred_curve_norm_np is not None else None
                })

                fig, ax = plt.subplots(1, 4, figsize=(20, 5))
                ax[0].imshow(curr_img, cmap='gray')
                ax[0].set_title(f"{shape_name}/{fid} [{mode}]")
                ax[0].axis('off')
                ax[1].imshow(curr_gt_mask, cmap='gray')
                ax[1].set_title("GT Crack")
                ax[1].axis('off')

                ax[2].imshow(curr_pred_mask_bin, cmap='gray')
                if pred_mask_logits is not None:
                    ax[2].set_title(f"Pred Crack\nDice: {inst_dice:.4f} | IoU: {inst_iou:.4f}")
                else:
                    ax[2].set_title("Pred Crack (Disabled)")
                ax[2].axis('off')

                ax[3].plot(gt_strain, gt_stress, 'k-', label='GT', linewidth=2, alpha=0.7)
                if pred_curve_norm_np is not None:
                    ax[3].plot(p_strain, p_stress, 'r--', label='Pred', linewidth=2)
                    ax[3].set_title(f"R2: {r2_val:.4f} | MAE: {mae_stress:.4f}")
                else:
                    ax[3].set_title("Curve Pred (Disabled)")
                ax[3].legend()
                ax[3].grid(True, alpha=0.3)

                plt.tight_layout()
                plt.savefig(os.path.join(img_dir, f"{shape_name}_{fid}.png"), dpi=100)
                plt.close(fig)

    pd.DataFrame(summary_metrics).to_csv(os.path.join(save_root, "test_summary_metrics.csv"), index=False)

    for k in fold_avg_metrics:
        fold_avg_metrics[k] /= total_samples

    return fold_avg_metrics

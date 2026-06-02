import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm
from sklearn.metrics import r2_score, mean_absolute_error

from .config import CONFIG
from .losses import DiceLoss, calculate_segmentation_metrics


def train_one_epoch(model, loader, optimizer, bce_fn, dice_fn, mse_fn, device):
    model.train()
    total_loss, l_crack_sum, l_curve_sum = 0, 0, 0

    for img, mask, curve, shape_id, _, _ in tqdm(loader, desc="Train", leave=False):
        img, mask = img.to(device), mask.to(device)
        curve, shape_id = curve.to(device), shape_id.to(device)

        optimizer.zero_grad()
        pred_mask, pred_curve = model(img, shape_id)

        loss = 0
        loss_crack_val, loss_curve_val = 0, 0

        if pred_mask is not None:
            l_bce = bce_fn(pred_mask, mask)
            l_dice = dice_fn(pred_mask, mask)
            loss_crack = 0.5 * l_bce + 0.5 * l_dice
            loss = loss + 1.0 * loss_crack
            loss_crack_val = loss_crack.item()

        if pred_curve is not None:
            loss_curve = mse_fn(pred_curve, curve)
            loss = loss + 10.0 * loss_curve
            loss_curve_val = loss_curve.item()

        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        l_crack_sum += loss_crack_val
        l_curve_sum += loss_curve_val

    N = len(loader)
    return total_loss / N, l_crack_sum / N, l_curve_sum / N


def validate(model, loader, normalizer, device):
    model.eval()
    val_loss = 0
    metrics_sum = {'Dice': 0, 'IoU': 0, 'Recall': 0, 'F1': 0,
                   'R2_Stress': 0, 'MAE_Strain': 0, 'MAE_Stress': 0}
    count = 0
    bce_fn, dice_fn, mse_fn = nn.BCEWithLogitsLoss(), DiceLoss(), nn.MSELoss()

    with torch.no_grad():
        for img, mask, curve_norm_gt, shape_id, curve_raw_gt, _ in tqdm(loader, desc="Val", leave=False):
            img, mask = img.to(device), mask.to(device)
            shape_id, curve_norm_gt = shape_id.to(device), curve_norm_gt.to(device)

            pred_mask_logits, pred_curve_norm = model(img, shape_id)
            loss = 0

            if pred_mask_logits is not None:
                l_bce = bce_fn(pred_mask_logits, mask)
                l_dice = dice_fn(pred_mask_logits, mask)
                loss += (0.5 * l_bce + 0.5 * l_dice)

                seg_metrics = calculate_segmentation_metrics(pred_mask_logits, mask)
                for k, v in seg_metrics.items():
                    metrics_sum[k] += v

            if pred_curve_norm is not None:
                loss += 10.0 * mse_fn(pred_curve_norm, curve_norm_gt)

                pred_curve_norm_np = pred_curve_norm.cpu().numpy()
                curve_raw_gt_np = curve_raw_gt.numpy() if torch.is_tensor(curve_raw_gt) else curve_raw_gt
                batch_size = img.size(0)

                batch_r2, batch_mae_strain, batch_mae_stress = 0, 0, 0
                for i in range(batch_size):
                    shape_name = CONFIG['SHAPES'][shape_id[i].item()]
                    pred_real = normalizer.denormalize(pred_curve_norm_np[i], shape_name)
                    gt_real = curve_raw_gt_np[i]
                    p_strain, p_stress = pred_real[:50], pred_real[50:]
                    g_strain, g_stress = gt_real[:50], gt_real[50:]

                    batch_r2 += r2_score(g_stress, p_stress)
                    batch_mae_strain += mean_absolute_error(g_strain, p_strain)
                    batch_mae_stress += mean_absolute_error(g_stress, p_stress)

                metrics_sum['R2_Stress'] += batch_r2 / batch_size
                metrics_sum['MAE_Strain'] += batch_mae_strain / batch_size
                metrics_sum['MAE_Stress'] += batch_mae_stress / batch_size

            val_loss += loss.item()
            count += 1

    final_metrics = {k: v / count for k, v in metrics_sum.items()}
    final_metrics['Loss'] = val_loss / count
    return final_metrics

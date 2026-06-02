import numpy as np
import torch
import torch.nn as nn


class DiceLoss(nn.Module):
    def __init__(self, smooth=1.):
        super().__init__()
        self.smooth = smooth

    def forward(self, pred, target):
        pred = torch.sigmoid(pred)
        intersection = (pred * target).sum(dim=(2, 3))
        union = pred.sum(dim=(2, 3)) + target.sum(dim=(2, 3))
        dice = (2. * intersection + self.smooth) / (union + self.smooth)
        return 1 - dice.mean()


def calculate_segmentation_metrics(pred_logits, mask_gt, threshold=0.5):
    pred_probs = torch.sigmoid(pred_logits)
    pred_bin = (pred_probs > threshold).float()

    pred_bin = pred_bin.cpu().numpy()
    mask_gt = mask_gt.cpu().numpy()

    dice_sum, iou_sum, f1_sum, recall_sum = 0, 0, 0, 0
    batch_size = pred_bin.shape[0]
    eps = 1e-6

    for i in range(batch_size):
        p = pred_bin[i].flatten()
        t = mask_gt[i].flatten()

        intersection = np.sum(p * t)
        union = np.sum(p) + np.sum(t) - intersection

        dice = (2. * intersection + eps) / (np.sum(p) + np.sum(t) + eps)
        iou = (intersection + eps) / (union + eps)

        tp = intersection
        fp = np.sum(p) - tp
        fn = np.sum(t) - tp

        recall = (tp + eps) / (tp + fn + eps)
        precision = (tp + eps) / (tp + fp + eps)
        f1 = 2 * (precision * recall) / (precision + recall + eps)

        dice_sum += dice
        iou_sum += iou
        recall_sum += recall
        f1_sum += f1

    return {
        'Dice': dice_sum / batch_size,
        'IoU': iou_sum / batch_size,
        'Recall': recall_sum / batch_size,
        'F1': f1_sum / batch_size
    }


def calc_instance_seg_metrics(p_bin, t_bin, eps=1e-6):
    p = p_bin.flatten()
    t = t_bin.flatten()
    intersection = np.sum(p * t)
    union = np.sum(p) + np.sum(t) - intersection
    dice = (2. * intersection + eps) / (np.sum(p) + np.sum(t) + eps)
    iou = (intersection + eps) / (union + eps)
    return dice, iou

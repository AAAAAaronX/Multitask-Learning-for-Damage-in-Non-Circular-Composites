================================================================================
  YNet: Multi-Task Learning for Crack Segmentation & Stress-Strain Prediction
================================================================================

Overview
--------
This project implements a multi-task deep learning framework (YNet) that jointly
performs crack segmentation and stress-strain curve prediction from RVE
(Representative Volume Element) images of composite materials.

The model uses a ResNet-34 backbone with an attention-based U-Net decoder for
segmentation and a regression head with shape-aware embedding for curve
prediction. The framework supports ablation studies across four modes and
5-fold cross-validation.

Project Structure
-----------------
  main.py                 Entry point
  README.txt              This file
  src/
    __init__.py           Package init
    config.py             Configuration & hyperparameters
    early_stopping.py     Early stopping utility
    dataset.py            PyTorch Dataset class for RVE data loading
    models.py             YNet model architecture (attention, encoder, decoder)
    losses.py             Loss functions (Dice, BCE) and segmentation metrics
    train.py              Training and validation loops
    evaluate.py           Test-set evaluation and visualization
    utils.py              Utilities: seeding, data loading, physics normalizer, plotting

Ablation Modes
--------------
  seg_only        Segmentation only (no regression head)
  reg_only        Regression only (no decoder)
  mtl_no_bridge   Multi-task without decoder-to-regression bridge
  full            Complete YNet with both tasks and bridge connection

Requirements
------------
  Python >= 3.8
  PyTorch >= 1.12
  torchvision
  numpy, pandas
  opencv-python
  scikit-learn
  matplotlib
  albumentations
  tqdm

Usage
-----
  1. Set ROOT_DIR in src/config.py to your data directory.
     Expected data layout:
       <ROOT_DIR>/
         O-C-out/<shape>/<shape>-O/*.png       (RVE images)
         O-C-out/<shape>/<shape>-SS/*.csv      (stress-strain curves)
         mask/<shape>/*.png                    (crack masks)

  2. Run the experiment:
       python main.py

  3. Results are saved under ./experiments/CV5_<timestamp>/
     with per-mode, per-fold outputs including:
       - checkpoints/best_model.pth
       - results/images_comparison/   (visual comparisons)
       - results/curves_data/         (predicted vs. GT curves as CSV)
       - results/predicted_masks/     (binary segmentation masks)
       - test_summary_metrics.csv     (per-sample metrics)
       - CV5_Summary_<mode>.csv       (5-fold cross-validation summary)

Data Description
----------------
  Shapes: circle, ellipse, kidney, square, triangle
  Each sample contains:
    - A 256x256 grayscale RVE image
    - A crack mask (segmentation ground truth)
    - 50-point stress-strain curve (regression ground truth)

Model Architecture
------------------
  Encoder:  Modified ResNet-34 (1-channel input, grayscale)
  Decoder:  Attention U-Net with skip connections
  Regression Head: Encoder + Decoder features + Shape embedding -> MLP
  Pooling:  Spatial Attention Pooling for feature aggregation

Output Metrics
--------------
  Segmentation: Dice, IoU, Recall, F1-score
  Regression:   R^2 (Stress), MAE (Strain), MAE (Stress)

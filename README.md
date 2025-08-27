# Land Use and Land Cover Classification with Sentinel-1 Time Series and Sentinel-2 Imagery Using ViT-U-Net Dual-Branch Network

This repository contains the code for the thesis "Evaluating Vision Transformers and Feature-Level Fusion for Land Cover Classification in Amazonia". The project uses Sentinel-1 (temporal VH radar data) and Sentinel-2 (multispectral data) and MapBiomas labels for pixel-wise segmentation and model training to perform land use and land cover (LULC) classification in the Amazon Biome. 

The model architecture combines a Vision Transformer (ViT) as encoder for Sentinel-1 Time Series with a U-Net as encoder for Sentinel-2. Multiple feature-level fusion and decoder strategies are supported.

---

## Repository Overview

The repository is organized as follows:

```
landcover-amazonia-vit-unet/
├── README.md                   
├── environment.yml                         # Conda environment
├── config.yaml                             # All paths, model and training settings
├── main.py                                 # Entry point for training and evaluation
├── run_exp.py                              # Running a series of models
├── preprocessing/                          # Preprocessing steps   
│   ├── 1_Create-Sentinel-Stack.ipynb       # Creating Sentinel-1 and -2 stacks
│   ├── 2_Export-CliptoCM-Patches.ipynb     # Export stacks, clipping to cloudmasks and creating patches   
│   ├── 3_Filter-Tiles.py                   # Filter invalid patches  
│   ├── 4_Batchwise-Dataset-Prep.py         # Prepare datasets
│   ├── 5_Serialize-Datasets-Pipeline.py    # Prepare training, validation and test datasets   
│   ├── 6_Ser-Dataset-statistics.py         # Statistics for datasets 
│   └── README_preprocessing.py             # Readme for preprocessing steps   
├── data/                                   # Dataset processing
│   ├── dataset.py                          # Dataset loading
│   ├── reference_info.py                   # Specific information regarding reference labels  
│   └── normalization.py                    # Normalization logic      
├── models/                                 # ViT, U-Net, feature-level fusion and decoder modules
│   ├── vit_branch.py                       # Vision Transformer branch processing Sentinel-1 time series data
│   ├── unet_branch.py                      # U-Net branch processing Sentinel-2 data
│   ├── fusion.py                           # Feature-level fusion module alternatives
│   ├── decoder.py                          # Decoder alternatives
│   └── model_builder.py                    # Model construction from branches, fusion and decoder modules
├── training/                               # Training loop
│   └── training.py                         # Training pipeline
├── outputs/                                # Saved plots, predictions, logs
├── utils/                                  # Metrics, visualisations, logging
│   ├── system_utils.py                     # Utilities for system 
│   ├── loss.py                             # Loss logic
│   ├── visualization.py                    # Visualisations     
│   ├── logging.py                          # Logging model parameters and metrics
│   └── prediction.py                       # Predict on test dataset
├── hyperparameter-search/                  # Hyperparameter search 
│   ├── hpsearch_optuna.py                  # Hyperparamter search with Optuna search
│   └── config_hps.py                       # Specific configurations for hyperparameter search
```


---
## Data Sources

- **Sentinel-1** (SAR time series): [Copernicus DataSpace Ecosystem](https://dataspace.copernicus.eu/)
- **Sentinel-2** (MSI): [Copernicus DataSpace Ecosystem](https://dataspace.copernicus.eu/)
- **MapBiomas Reference Labels** (Collection 8): [MapBiomas Project](https://mapbiomas.org/) 
---

## Installation and Setup
1. **Hardware**  
   - NVIDIA GPU with CUDA 11.8 recommended
   - Python 3.10.17, PyTorch 2.1.2, torchvision 0.16

2. **Repository and Environment**  
   Clone the repository and create the conda environment:
  ```bash
   git clone https://github.com/cbinder-thws/landcover-amazonia-vit-unet.git  
   cd landcover-amazonia-vit-unet
   conda env create -f environment.yml
   conda activate landcover-amazonia-vit-unet
   ```

---

## Usage

1. **Data Preparation:**
  Preprocess raw Sentinel-1/2 data and stack bands as described in thesis materials section.
2. **Patch Extraction:**
  Use Jupyter Notebooks in ArcGIS Pro and execute Python scripts in folder 'preprocessing' to extract patches and prepare datasets following their numerical order.
3. **Configuration:**
  Set paths and model configurations via 'config.yaml'. 
3. **Model Training and Evaluation:**
  Run 'main.py' to start training and performance evaluation. Visualizations generation depends on enabling in config.
4. **Outputs:**
  After training outputs are generated:
   - 'outputs/experiment_log.csv' – all results and metrics
   - 'outputs/metrics_per_epochs.csv' 
   - 'outputs/input_vis.png'
   - 'outputs/dataset_dist.png'
   - 'outputs/sample_prediction.png'
   -  'loss_curve.png', 'miou_curve.png', 'outputs/confusion_matrix.png', 'outputs/class_metrics.png', 'outputs/error_map.png', 'outputs/uncertainty_map.png'

---
## Configuration

All options are set in 'config.yaml':

### **Data: Input & Output**

| Key | Type | Example | Description |
|----------------------|---------|-----------------------|--------------------------------------|
| 'image_dir' | str | 'path/to/images' | Path to input images (224x224 px tiles) |
| 'label_dir' | str | 'path/to/labels' | Path to label rasters (224x224 px tiles) |
| 'ser_data_path' | str | 'path/to/dataset_folder' | Path to serialized dataset folder comprising 'dataset_train.pt', 'dataset_val.pt' and 'dataset_test.pt' (optional) |
| 'save_path' | str | 'outputs/' | Directory for outputs, logs, checkpoints |
| 'apply_normalization'| bool | 'true' | Apply input normalization |

---

### **Dataset Split**

| Key | Type | Example | Description |
|-----------|---------|----------------|----------------------------|
| 'ratios' | list | '[0.8,0.1,0.1]'| Train/val/test split ratios |

---

### **Scheduler**

| Key | Type | Example | Description |
|-------------------|--------|-----------|------------------------------------------|
| 'type' | str | 'onecycle'| LR scheduler type |
| 'anneal_strategy' | str | 'cos' | Annealing schedule ('cos' / 'linear') |
| 'div_factor' | float | '10' | Initial LR divisor |
| 'final_div_factor'| float | '30' | Final LR divisor |
| 'max_lr' | float | '2e-5' | Maximum learning rate |
| 'pct_start' | float | '0.1' | Warm-up fraction of epochs |

---

### **Training**

| Key | Type | Example | Description |
|----------------------|---------|----------------|----------------------------------------|
| 'batch_size' | int | '32' | Samples per batch |
| 'data_augmentation' | bool | 'true' | Enable augmentation |
| 'oversample_rare' | bool | 'true' | Oversample rare classes |
| 'oversample_factors' | list | '[{threshold:0.1,factor:2}]' | Oversampling rules |
| 'epochs' | int | '200' | Training epochs |
| 'loss' | str | 'focalloss' | Loss function |
| 'num_workers' | int | '8' | DataLoader worker threads |
| 'modelname' | str | 'exp_CHO' | Experiment/model name |
| 'notes' | str | 'note' | Notes for experiment log |
| 'use_tensorboard' | bool | 'false' | Enable TensorBoard logging |

---

### **Model: Branch Setup, Fusion & Decoder**

| Key | Type | Example | Description |
|----------------------------|--------|-------------|--------------------------------------|
| 'fusion_strategy' | str | 'concat' | Fusion method (concat, gated, etc.) |
| 'decoder_type' | str | 'highres' | Decoder type |
| 'decoder_dropout' | float | '0.1' | Dropout rate in decoder |
| 'load_stored_weights' | bool | 'false' | Load pretrained weights |
| 'weight_path' | str | 'weights/best.pth' | Path to weight file |
| 'vit_freeze_before_fusion' | bool | 'false' | Freeze ViT before fusion |
| 'vit_freeze_layers' | int | '8' | Number of ViT layers to freeze |
| 'vit_use_finetuned_vitweights' | bool | 'false' | Use finetuned ViT encoder |

---

### **Evaluation & Visualization**

| Key | Type | Example | Description |
|----------------------|--------|---------|----------------------------------------|
| 'visualize_outputs' | bool | 'true' | Save training plots and visualizations  |
| 'visualize_k_samples'| int | '20' | Number of samples to visualize |
| 'save_predictions' | bool | 'false' | Save predictions (GeoTIFF) |

---
## Evaluation & Visualization

- Evaluation over train, val and test set is performed after training
- Evaluation includes: accuracy, precision/recall (mean/per-class), IoU (mean/weighted/per-class), F1 (mean/weighted/per-class), confusion matrix per split
- Visual outputs saved to 'outputs' folder:

<table>
  <tr>
    <td align="center"><b>Dataset Distribution</b><br>
      <img src="assets/dataset_dist.png" width="230px"><br>
      <sub>Class distribution over dataset</sub>
    </td>
    <td align="center"><b>Input Visualization</b><br>
      <img src="assets/input_vis.png" width="230px"><br>
      <sub>Sentinel-1 backscatter + Sentinel-2 RGB + Ground Truth</sub>
    </td>
    <td align="center"><b>Sample Prediction</b><br>
      <img src="assets/sample_prediction.png" width="230px"><br>
      <sub>Sentinel-2 RGB + Ground Truth + prediction</sub>
    </td>
  </tr>
  <tr>
    <td align="center"><b>Loss Curve</b><br>
      <img src="assets/loss_curve.png" width="230px"><br>
      <sub>Training vs. validation loss over epochs</sub>
    </td>
    <td align="center"><b>mIoU Curve</b><br>
      <img src="assets/miou_curve.png" width="230px"><br>
      <sub>Training vs. validation mIoU over epochs</sub>
    </td>
    <td align="center"><b>Metrics per Class</b><br>
      <img src="assets/class_metrics.png" width="230px"><br>
      <sub>Metrics per class</sub>
    </td>
  </tr>
  <tr>
    <td align="center"><b>Confusion Matrix</b><br>
      <img src="assets/confusion_matrix.png" width="230px"><br>
      <sub>Confusion matrices per set</sub>
    </td>
    <td align="center"><b>Error Map</b><br>
      <img src="assets/error_map.png" width="230px"><br>
      <sub>Sentinel-2 RGB + GT + error map + prediction</sub>
    </td>
    <td align="center"><b>Uncertainty Map</b><br>
      <img src="assets/uncertainty_map.png" width="230px"><br>
      <sub>Sentinel-2 RGB + GT + prediction + uncertainty map</sub>
    </td>
  </tr>
</table>

---

This project is intended for academic and research use only. 
Contact the author for permissions or inquiries.

© 2025 Carolin Binder, THWS. All rights reserved.
Contact: carolin.binder(at)study.thws.de




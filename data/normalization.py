# data/normalization.py
# Performs normalization on the dataset

from re import S
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Plot histograms for all bands in the dataset (S1 or S2).
def plot_band_histograms(
    dataset, num_channels, is_s1=True,
    normalized=False, transform=None,
    save_path=None, prefix=""
):
    loader = DataLoader(dataset, batch_size=8, shuffle=False, num_workers=0)
    all_bands = [[] for _ in range(num_channels)]
    for batch in loader:
        # batch = (s1, s2, label) or (s1, s2, label, tile_id)
        s1, s2 = batch[0], batch[1]
        
        data = s1 if is_s1 else s2
        if transform is not None:
            if callable(transform):
                data = transform(data)
                
        # Remove NaN values for histogram
        for i in range(num_channels):
            band_data = data[:, i].cpu().numpy().flatten()
            band_data = band_data[~np.isnan(band_data)]
            all_bands[i].append(band_data)

    all_bands = [np.concatenate(band) if len(band) > 0 else np.array([]) for band in all_bands]
    y_max = 0
    hist_data_per_band = []
    
    # Compute histograms for each band
    for i in range(num_channels):
        if len(all_bands[i]) > 0:
            counts, _ = np.histogram(all_bands[i], bins=128)
            hist_data_per_band.append((all_bands[i], counts))
            y_max = max(y_max, counts.max())
        else:
            hist_data_per_band.append((all_bands[i], np.array([0])))

    n_cols = 4
    n_rows = int(np.ceil(num_channels / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, n_rows * 2))
    axes = axes.flatten()
    for i in range(num_channels):
        data, _ = hist_data_per_band[i]
        if len(data) > 0:
            axes[i].hist(data, bins=128, color='tab:blue', alpha=0.7)
        axes[i].set_title(f"Band {i+1}")
        axes[i].set_ylim(0, y_max * 1.05 if y_max > 0 else 1)

    for i in range(num_channels, len(axes)):
        axes[i].axis('off')
    plt.suptitle(f"{prefix} {'Normalized' if normalized else 'Raw'} {'S1' if is_s1 else 'S2'} Band Distributions")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    
    # Save histogram if save path is provided
    if save_path is not None:
        fname = f"{prefix}{'S1' if is_s1 else 'S2'}_{'normalized' if normalized else 'raw'}_hist.png"
        plt.savefig(os.path.join(save_path, fname), dpi=200)
        print("Saved histogram:", os.path.join(save_path, fname))
    plt.close(fig)


# Compute per-channel mean and std for S1 or S2 dataset
def compute_channel_stats(dataset, num_channels, is_s1=True, batch_size=8, log_transform=False, max_samples_per_channel=100_000):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    all_samples = [[] for _ in range(num_channels)]
    total_collected = [0] * num_channels
    for batch in loader:
        s1, s2 = batch[0], batch[1]
        data = s1 if is_s1 else s2 
        if log_transform:
            data = torch.log1p(torch.nan_to_num(data, nan=np.nan))
        arr = data.cpu().numpy()
        for c in range(num_channels):
            band_vals = arr[:, c, :, :].flatten()
            band_vals = band_vals[~np.isnan(band_vals)]
            remaining = max_samples_per_channel - total_collected[c]
            if remaining <= 0:
                continue
            if len(band_vals) > remaining:
                band_vals = np.random.choice(band_vals, remaining, replace=False)
            all_samples[c].append(band_vals)
            total_collected[c] += len(band_vals)
    means, stds = [], []
    for c in range(num_channels):
        if len(all_samples[c]) == 0:
            means.append(0)
            stds.append(1e-6)
        else:
            vals = np.concatenate(all_samples[c])
            means.append(np.mean(vals))
            stds.append(np.std(vals))
    return torch.tensor(means, dtype=torch.float32), torch.tensor(stds, dtype=torch.float32)

# Normalize S1 input to [0, 1] and apply mean/std normalization (aligned with ImageNet)
class S1Normalize(nn.Module):
    def __init__(self, num_channels, sar_min=-25.0, sar_max=1.0, mean=0.485, std=0.229):
        super().__init__()
        self.sar_min = sar_min
        self.sar_max = sar_max
        self.mean = [mean] * num_channels
        self.std = [std] * num_channels

    def forward(self, x):
        if isinstance(x, np.ndarray):
            x = torch.from_numpy(x)
        x = x.float()
        
        # Scale dB to [0, 1]
        x = (x - self.sar_min) / (self.sar_max - self.sar_min)
        x = torch.clamp(x, 0.0, 1.0)
        
        # ImageNet normalization
        return transforms.Normalize(mean=self.mean, std=self.std)(x)

# Per-band min-max scaler for Sentinel-2 bands 
class S2DynamicMinMaxScaler(nn.Module):
    def __init__(self, dataset, percentile: float = 98, batch_size: int = 8, max_samples: int = 1_000_000):
        super().__init__()
        self.max_vals = self.compute_per_band_percentiles(dataset, percentile, batch_size, max_samples)

    def compute_per_band_percentiles(self, dataset, percentile: float, batch_size: int, max_samples: int):
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
        
        # Determine number of bands from a sample
        _, sample_s2 = dataset[0][0], dataset[0][1]
        num_bands = sample_s2.shape[0]
        all_samples = [[] for _ in range(num_bands)]
        total_collected = [0] * num_bands
        max_samples_per_band = int(max_samples // num_bands)
        
        for batch in loader:
            s2 = batch[1]  
            arr = s2.cpu().numpy()
            for c in range(num_bands):
                band_vals = arr[:, c, :, :].flatten()
                band_vals = band_vals[~np.isnan(band_vals)]
                
                # Subsample if needed
                remaining = max_samples_per_band - total_collected[c]
                if remaining <= 0:
                    continue
                if len(band_vals) > remaining:
                    band_vals = np.random.choice(band_vals, remaining, replace=False)
                all_samples[c].append(band_vals)
                total_collected[c] += len(band_vals)
        percentiles = []
        
        for c in range(num_bands):
            if len(all_samples[c]) == 0:
                percentiles.append(1.0)
            else:
                vals = np.concatenate(all_samples[c])
                percentiles.append(np.percentile(vals, percentile))
        return torch.tensor(percentiles, dtype=torch.float32)  # (C,)

    def forward(self, x):
        return x / self.max_vals[:, None, None]

# Create normalization transforms for S1 and S2 dataset
def create_transforms(train_dataset=None, apply_normalization=True, num_s1_channels=12):
    """
    Create normalization transforms for S1 (ImageNet-style: scale to [0,1], then mean/std) and S2 (min-max/percentile).
    """
    if not apply_normalization:
        return nn.Identity(), nn.Identity()
    
    # S1: Scale to [0,1], then ImageNet mean/std
    s1_norm = S1Normalize(num_channels=num_s1_channels, sar_min=-25.0, sar_max=1.0, mean=0.485, std=0.229)
    
    # S2: Per-band percentile normalization as before
    s2_transform = S2DynamicMinMaxScaler(train_dataset) if train_dataset is not None else nn.Identity()
    return s1_norm, s2_transform

# Save normalization parameters to CSV
def save_normalization_params(params_dict, save_path):
    rows = []
    
    if "S1" in params_dict:
        s1_mean = params_dict["S1"].get("mean", [])
        s1_std = params_dict["S1"].get("std", [])
        for i, (mean, std) in enumerate(zip(s1_mean, s1_std)):
            rows.append({"source": "S1", "band": f"Band_{i+1}", "type": "mean", "value": mean})
            rows.append({"source": "S1", "band": f"Band_{i+1}", "type": "std", "value": std})
            
    if "S2" in params_dict:
        s2_mean = params_dict["S2"].get("mean", [])
        s2_std = params_dict["S2"].get("std", [])
        s2_max = params_dict["S2"].get("max", None)
        for i, (mean, std) in enumerate(zip(s2_mean, s2_std)):
            rows.append({"source": "S2", "band": f"Band_{i+1}", "type": "mean", "value": mean})
            rows.append({"source": "S2", "band": f"Band_{i+1}", "type": "std", "value": std})
        if s2_max is not None:
            rows.append({"source": "S2", "band": "all", "type": "max", "value": s2_max})
            
    df = pd.DataFrame(rows)
    os.makedirs(save_path, exist_ok=True)
    out_csv = os.path.join(save_path, "normalization_params.csv")
    df.to_csv(out_csv, sep=";", index=False)
    print(f"Normalization parameters saved to: {out_csv}")

# data/dataset.py
# Creates dataset from image and label tiles (224x224 ppx) with LandUseDataset or from serialized datasets (.pt) with TensorTileDataset


from collections import Counter
import os
import glob
import random
import rasterio
import re
import numpy as np
from typing import Dict, List, Optional, Tuple
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from data.reference_info import code_to_index
from data.normalization import (
    compute_channel_stats, S1Normalize, S2DynamicMinMaxScaler, save_normalization_params,
    create_transforms, plot_band_histograms
)

from torch.utils.data import Dataset
import numpy as np
import torch
import os
import rasterio
import random
import torchvision.transforms as transforms
from data.reference_info import code_to_index

# Extracts tile ID from filename
def extract_tile_id(filename: str):
    import re
    match = re.search(r"Tile_(\d{6})", filename)
    return match.group(1) if match else None

# Pytorch Dataset for Sentinel-1 (12 monthly VH polarisation) + Sentinel-2 (one scene)
class LandUseDataset(Dataset):
    """
    PyTorch Dataset for Sentinel-1/2 data
    - Replaces all nodata and NaN with 0 
    - Warns if band in a tile contains only NaN or nodata
    - Optionally filters out bands with >90% NaN in a tile.
    """
    def __init__(
        self,
        image_paths,
        label_paths,
        transform_s1=None,
        transform_s2=None,
        augment: bool = False,
        class_aware_aug: bool = False,
        target_class_indices: list = [],   
        device: torch.device = torch.device("cpu"),
        nan_band_threshold: float = 0.9,    # Fraction of NaN pixels to flag a band as "invalid"
        remove_tiles_with_invalid_band: bool = False  # Remove tile if any band exceeds threshold
    ):
        self.image_paths = image_paths
        self.label_paths = label_paths
        self.transform_s1 = transform_s1
        self.transform_s2 = transform_s2
        self.augment = augment
        self.class_aware_aug = class_aware_aug
        self.target_class_indices = target_class_indices if target_class_indices is not None else []
        self.device = torch.device(device) if isinstance(device, str) else device
        self.nan_band_threshold = nan_band_threshold
        self.remove_tiles_with_invalid_band = remove_tiles_with_invalid_band

        self.label_transform = transforms.Resize(
            (224, 224), interpolation=transforms.InterpolationMode.NEAREST
        )
        max_code = max(map(int, code_to_index.keys()))
        self.lut = torch.empty(max_code + 1, dtype=torch.long)
        for raw_code, class_idx in code_to_index.items():
            self.lut[int(raw_code)] = int(class_idx)
        self.all_augmented_classes = set()

        # Optionally, filter out tiles with >90% NaN in any band (at init time)
        if self.remove_tiles_with_invalid_band:
            self._filter_tiles_with_too_many_nan()

    # Optionally filters tiles with threshold value NaN in any band
    def _filter_tiles_with_too_many_nan(self):
        valid_image_paths = []
        valid_label_paths = []
        for idx in range(len(self.image_paths)):
            with rasterio.open(self.image_paths[idx]) as img:
                s1 = img.read(indexes=list(range(1, 24, 2))).astype(np.float32)
                s2 = img.read(indexes=list(range(25, 35))).astype(np.float32)
            too_many_nan = False
            for band in range(s1.shape[0]):
                nan_fraction = np.isnan(s1[band]).sum() / s1[band].size
                if nan_fraction > self.nan_band_threshold:
                    too_many_nan = True
            for band in range(s2.shape[0]):
                nan_fraction = np.isnan(s2[band]).sum() / s2[band].size
                if nan_fraction > self.nan_band_threshold:
                    too_many_nan = True
            if not too_many_nan:
                valid_image_paths.append(self.image_paths[idx])
                valid_label_paths.append(self.label_paths[idx])
            else:
                tile_id = extract_tile_id(os.path.basename(self.image_paths[idx])) or f"idx_{idx}"
                print(f"[Tile FILTERED] Tile {tile_id} removed due to >{self.nan_band_threshold*100:.0f}% NaN in at least one band.")
        self.image_paths = valid_image_paths
        self.label_paths = valid_label_paths

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        # S1 and S2
        with rasterio.open(self.image_paths[idx]) as img:
            s1 = img.read(indexes=list(range(1, 24, 2))).astype(np.float32)  # (12, H, W)
            s2 = img.read(indexes=list(range(25, 35))).astype(np.float32)    # (10, H, W)
            s1_nodata = img.nodata
            if s1_nodata is not None and not np.isnan(s1_nodata):
                s1[s1 == s1_nodata] = np.nan
            s1[s1 < -1e5] = np.nan
            s2_nodata = img.nodata
            if s2_nodata is not None and not np.isnan(s2_nodata):
                s2[s2 == s2_nodata] = np.nan
            s2[s2 < -1e5] = np.nan

        tile_id = extract_tile_id(os.path.basename(self.image_paths[idx])) or f"idx_{idx}"
        for band in range(s1.shape[0]):
            nan_frac = np.isnan(s1[band]).sum() / s1[band].size
            if np.all(np.isnan(s1[band])):
                print(f"[NaN WARNING] Tile {tile_id} - S1 Band {band+1} contains only NaN values.")
                s1[band] = 0.0
            elif nan_frac > self.nan_band_threshold:
                print(f"[NaN WARNING] Tile {tile_id} - S1 Band {band+1} contains {nan_frac*100:.1f}% NaN values.")
        for band in range(s2.shape[0]):
            nan_frac = np.isnan(s2[band]).sum() / s2[band].size
            if np.all(np.isnan(s2[band])):
                print(f"[NaN WARNING] Tile {tile_id} - S2 Band {band+1} contains only NaN values.")
                s2[band] = 0.0
            elif nan_frac > self.nan_band_threshold:
                print(f"[NaN WARNING] Tile {tile_id} - S2 Band {band+1} contains {nan_frac*100:.1f}% NaN values.")
        s1 = np.nan_to_num(s1, nan=0.0)
        s2 = np.nan_to_num(s2, nan=0.0)
        s1 = torch.from_numpy(s1).float()
        s2 = torch.from_numpy(s2).float()
        
        # Label
        with rasterio.open(self.label_paths[idx]) as lbl:
            label = lbl.read(1)
        if label.dtype == np.uint16:
            label = label.astype(np.uint8)
        label = torch.tensor(label, dtype=torch.long)
        label = self.label_transform(label.unsqueeze(0)).squeeze(0)
        label = self.lut.to(label.device)[label]    
    
        # Data augmentation
        self.last_augmented_classes = []
        if self.augment:
            if self.class_aware_aug:
                present_classes = torch.unique(label)
                present_rare = [cls for cls in present_classes.tolist() if cls in self.target_class_indices]
                if present_rare:
                    s1, s2, label = self.random_flip_and_rotate_sample(s1, s2, label)
                    self.last_augmented_classes = present_rare
                    self.all_augmented_classes.update(present_rare)
            else:
                s1, s2, label = self.random_flip_and_rotate_sample(s1, s2, label)

        if self.transform_s1:
            s1 = self.transform_s1(s1)
        if self.transform_s2:
            s2 = self.transform_s2(s2)
        return s1, s2, label

    # Flipping and rotating for data augmentation
    def random_flip_and_rotate_sample(self, s1, s2, label):
        if random.random() > 0.5:
            s1 = torch.flip(s1, dims=[-1])
            s2 = torch.flip(s2, dims=[-1])
            label = torch.flip(label, dims=[-1])
        if random.random() > 0.5:
            s1 = torch.flip(s1, dims=[-2])
            s2 = torch.flip(s2, dims=[-2])
            label = torch.flip(label, dims=[-2])
        k = random.randint(0, 3)
        if k > 0:
            s1 = torch.rot90(s1, k, dims=[-2, -1])
            s2 = torch.rot90(s2, k, dims=[-2, -1])
            label = torch.rot90(label, k, dims=[-2, -1])
        return s1, s2, label

# Find matching image-label pairs
def match_pairs(image_dir: str, label_dir: str) -> Tuple[List[str], List[str]]:
    image_files = sorted(glob.glob(os.path.join(image_dir, "*.tif")))
    label_files = sorted(glob.glob(os.path.join(label_dir, "*.tif")))

    image_dict: Dict[str, str] = {}
    for img in image_files:
        tid = extract_tile_id(os.path.basename(img))
        if tid:
            image_dict[tid] = img

    label_dict: Dict[str, str] = {}
    for lbl in label_files:
        tid = extract_tile_id(os.path.basename(lbl))
        if tid:
            label_dict[tid] = lbl

    common_ids: List[str] = sorted(tid for tid in image_dict if tid in label_dict)
    images = [image_dict[tid] for tid in common_ids]
    labels = [label_dict[tid] for tid in common_ids]
    return images, labels

# Create dataset splits
def create_splits(
    image_paths: List[str],
    label_paths: List[str],
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]], List[Tuple[str, str]]]:
    combined = list(zip(image_paths, label_paths))
    random.seed(seed)
    random.shuffle(combined)
    total = len(combined)
    train_end = int(total * train_ratio)
    val_end = int(total * (train_ratio + val_ratio))
    return (
        combined[:train_end],
        combined[train_end:val_end],
        combined[val_end:],
    )

# Find underrepresented classes in the dataset
def find_rare_classes(dataset, threshold=0.3, ignore_index=255):
    """
    Returns a list of class indices with a pixel share < threshold.
    """
    class_counts = Counter()
    total_pixels = 0
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    for _, _, label in loader:
        label = label.squeeze().flatten()
        mask = (label != ignore_index)
        total_pixels += mask.sum().item()
        class_counts.update(label[mask].tolist())
    rare_classes = [cls for cls, count in class_counts.items() if (count / total_pixels) < threshold]
    return rare_classes

# Load dataset from Image and Label tile directories
def load_datasets(config: dict, save_path: str) -> Tuple[LandUseDataset, LandUseDataset, LandUseDataset]:
    img_dir = config["data"]["image_dir"]
    lbl_dir = config["data"]["label_dir"]
    if not os.path.isdir(img_dir):
        raise FileNotFoundError(f"Image directory not found: {img_dir}")
    if not os.path.isdir(lbl_dir):
        raise FileNotFoundError(f"Label directory not found: {lbl_dir}")
    image_paths, label_paths = match_pairs(img_dir, lbl_dir)
    train_pairs, val_pairs, test_pairs = create_splits(image_paths, label_paths)
    train_imgs, train_lbls = zip(*train_pairs) if train_pairs else ([], [])
    val_imgs, val_lbls = zip(*val_pairs) if val_pairs else ([], [])
    test_imgs, test_lbls = zip(*test_pairs) if test_pairs else ([], [])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Compute Normalization, Plot Band Distributions
    stats_set = LandUseDataset(
        list(train_imgs),
        list(train_lbls),
        transform_s1=None,
        transform_s2=None,
        augment=False,
        device=device
    )
    
    # Plot histograms before normalization
    plot_band_histograms(stats_set, num_channels=12, is_s1=True, normalized=False, save_path=save_path, prefix="raw_")
    plot_band_histograms(stats_set, num_channels=10, is_s1=False, normalized=False, save_path=save_path, prefix="raw_")
    
    # Create transforms (S1: fixed per-channel, S2: percentile-based)
    transform_s1, transform_s2 = create_transforms(
        train_dataset=stats_set, apply_normalization=True, num_s1_channels=12
    )
    # Plot histograms after normalization
    plot_band_histograms(stats_set, num_channels=12, is_s1=True, normalized=True, transform=transform_s1, save_path=save_path, prefix="norm_")
    plot_band_histograms(stats_set, num_channels=10, is_s1=False, normalized=True, transform=transform_s2, save_path=save_path, prefix="norm_")

    use_aug = bool(config.get("training", {}).get("data_augmentation", False))
    rare_classes = find_rare_classes(stats_set) if use_aug else []

    # Create training, validation and test datasets
    train_ds = LandUseDataset(
        list(train_imgs),
        list(train_lbls),
        transform_s1=transform_s1,
        transform_s2=transform_s2,
        augment=use_aug,
        class_aware_aug=True,
        target_class_indices=rare_classes,
        device=device
    )
    val_ds = LandUseDataset(
        list(val_imgs),
        list(val_lbls),
        transform_s1=transform_s1,
        transform_s2=transform_s2,
        augment=False,
        device=device
    )
    test_ds = LandUseDataset(
        list(test_imgs),
        list(test_lbls),
        transform_s1=transform_s1,
        transform_s2=transform_s2,
        augment=False,
        device=device
    )
    return train_ds, val_ds, test_ds

# Saves tile ids for each split
def save_split_ids(dataset, split_name, save_path):
    import pandas as pd
    ids, img_paths, lbl_paths = [], [], []
    for img_path, lbl_path in zip(dataset.image_paths, dataset.label_paths):
        m = re.search(r"Tile_(\d{6})", os.path.basename(img_path))
        tile_id = m.group(0) if m else os.path.splitext(os.path.basename(img_path))[0]
        ids.append(tile_id)
        img_paths.append(img_path)
        lbl_paths.append(lbl_path)
    df = pd.DataFrame({"tile_id": ids, "image_path": img_paths, "label_path": lbl_paths})
    os.makedirs(save_path, exist_ok=True)
    out_csv = os.path.join(save_path, f"{split_name}_split.csv")
    df.to_csv(out_csv, sep=";", index=False)
    print(f"Split file for {split_name} saved to: {out_csv}")

# prepares datasets and splits
def prepare_datasets_and_splits(config, save_path):
    train_set, val_set, test_set = load_datasets(config, save_path)
    save_split_ids(train_set, "train", save_path)
    save_split_ids(val_set, "val", save_path)
    save_split_ids(test_set, "test", save_path)
    return train_set, val_set, test_set

# Pytorch Dataset for tensors from serialized dataset files
class TensorTileDataset(Dataset):
    def __init__(
        self,
        s1,
        s2,
        label,
        augment: bool = False,
        oversample_rare: bool = False,
        oversample_factors: Optional[list] = None,    
        ignore_index: int = 255,
    ):
        assert s1.shape[0] == s2.shape[0] == label.shape[0], "Input tensor sizes do not match"
        self.s1 = s1
        self.s2 = s2
        self.label = label    
        self.augment = augment
        self.ignore_index = ignore_index

        # Using fraction of dataset as subset for debugging (1.0 = 100% of dataset)
        subset_fraction = 1.0
        n_samples = s1.shape[0]
        if subset_fraction < 1.0:
            subset_size = max(1, int(n_samples * subset_fraction))
            indices = sorted(random.sample(range(n_samples), subset_size))
            self.s1 = s1[indices]
            self.s2 = s2[indices]
            self.label = label[indices]
            print(f"[INFO] Using only {subset_size}/{n_samples} samples ({100*subset_fraction:.1f}%) for quick testing.")
        else:
            self.s1 = s1
            self.s2 = s2
            self.label = label

        self.last_augmented_classes = []
        self.all_augmented_classes = set()
        self.tile_ids = ["{:06d}".format(i) for i in range(len(self.label))]

        # Statistics for class distribution
        self.class_counts, self.total_pixels = self._get_class_counts_and_total()
        self.class_shares = {cls: count / self.total_pixels for cls, count in self.class_counts.items()}

        # Calculate oversampling factor for each class
        if oversample_rare and oversample_factors is not None:
            self.oversample_factor_per_class = self._assign_oversample_factors(oversample_factors)
        else:
            self.oversample_factor_per_class = {cls: 1 for cls in self.class_counts}

        # Class indices for oversampling
        self.indices = self._build_oversampled_indices() if oversample_rare else list(range(len(self.label)))
        random.shuffle(self.indices)  # shuffle to avoid packed batches of the same class
        if oversample_rare:
            print(f"[INFO] Oversampling enabled: {oversample_rare}")
            print(f"[INFO] Oversample factors per class id: {self.oversample_factor_per_class}")

    # Calculate pixels per class and in total
    def _get_class_counts_and_total(self):
        from collections import Counter
        class_counts = Counter()
        total_pixels = 0
        for i in range(len(self.label)):
            label = self.label[i].flatten()
            mask = (label != self.ignore_index)
            total_pixels += mask.sum().item()
            class_counts.update(label[mask].tolist())
        return class_counts, total_pixels

    # Assign oversampling factors based on class shares and thresholds
    def _assign_oversample_factors(self, oversample_factors):
      
        factor_dict = {}
        sorted_factors = sorted(oversample_factors, key=lambda f: -f['threshold'])
        for cls, share in self.class_shares.items():
            for entry in sorted_factors:
                if share < entry['threshold']:
                    factor_dict[cls] = entry['factor']
                    break
            else:
                factor_dict[cls] = 1  
        return factor_dict

    # Build oversampled indices
    def _build_oversampled_indices(self):
        """
        Für jede Tile wird der höchste Oversample-Faktor aller enthaltenen Klassen ermittelt.
        Die Tile wird entsprechend oft in die Indexliste eingefügt.
        """
        oversampled_indices = []
        for i in range(len(self.label)):
            label = self.label[i]
            present_classes = torch.unique(label)
            factors = [self.oversample_factor_per_class.get(int(cls), 1) for cls in present_classes.tolist()]
            factor = int(max(factors))
            oversampled_indices.extend([i] * factor)
        print(f"[INFO] Oversampled dataset length: {len(oversampled_indices)} (original: {len(self.label)})")
        return oversampled_indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        real_idx = self.indices[idx]
        s1 = self.s1[real_idx]
        s2 = self.s2[real_idx]
        label = self.label[real_idx]

        # Data augmentation for all samples if enabled
        self.last_augmented_classes = []
        if self.augment:
            s1, s2, label = self.random_flip_and_rotate_sample(s1, s2, label)
            present_classes = torch.unique(label)
            self.last_augmented_classes = [cls for cls in present_classes.tolist() if self.oversample_factor_per_class.get(cls, 1) > 1]
            self.all_augmented_classes.update(self.last_augmented_classes)

        return s1, s2, label   

    def get_last_augmented_classes(self):
        return getattr(self, 'last_augmented_classes', [])

    def get_all_augmented_classes(self):
        return sorted(list(self.all_augmented_classes))
    
    # Returns dict mapping each oversampling factor to the list of class codes that are assigned that factor
    def get_classes_by_oversample_factor(self):
        """
        Returns a dictionary mapping each oversampling factor to the list of class codes (IDs)
        that are assigned that factor.
        Example: {15: [3, 41], 7: [9, 24], 1: [4, ...]}
        """
        from collections import defaultdict
        factor_to_classes = defaultdict(list)
        for cls, factor in self.oversample_factor_per_class.items():
            factor_to_classes[factor].append(cls)
        # Sort class lists for consistent output
        return {factor: sorted(cls_list) for factor, cls_list in factor_to_classes.items()}

        # Assign random flip and rotation to samples for data augmentation
    def random_flip_and_rotate_sample(self, s1, s2, label):
        if random.random() > 0.5:
            s1 = torch.flip(s1, dims=[-1])
            s2 = torch.flip(s2, dims=[-1])
            label = torch.flip(label, dims=[-1])
        if random.random() > 0.5:
            s1 = torch.flip(s1, dims=[-2])
            s2 = torch.flip(s2, dims=[-2])
            label = torch.flip(label, dims=[-2])
        k = random.randint(0, 3)
        if k > 0:
            s1 = torch.rot90(s1, k, dims=[-2, -1])
            s2 = torch.rot90(s2, k, dims=[-2, -1])
            label = torch.rot90(label, k, dims=[-2, -1])
        return s1, s2, label
    
    # Get tile ids
    def get_tile_ids(self):
        return self.tile_ids 
    
    # Returns dict for logging
    def get_oversample_factors(self):
        return self.oversample_factor_per_class
 

# Removes samples across all three tensors containing NaN or Inf in input or label
def filter_nan_samples(s1, s2, label):
    mask = (
        ~(
            torch.isnan(s1).flatten(1).any(1) |
            torch.isinf(s1).flatten(1).any(1) |
            torch.isnan(s2).flatten(1).any(1) |
            torch.isinf(s2).flatten(1).any(1) |
            torch.isnan(label).flatten(1).any(1) |
            torch.isinf(label).flatten(1).any(1)
        )
    )
    filtered = (
        s1[mask],
        s2[mask],
        label[mask]
    )
    print(f"[INFO] Filtered out {len(s1) - mask.sum().item()} samples with NaN or Inf values.")
    return filtered


# Load serialized dataset from .pt file or a directory with batchwise .pt parts and returns TensorTileDataset
def load_serialized_dataset(
    path_or_dir,
    augment: bool = False,
    oversample_rare: bool = False,
    oversample_factors: list = None,
):
    ignore_index = 255
    if os.path.isdir(path_or_dir):
        files = sorted(f for f in os.listdir(path_or_dir) if f.endswith(".pt") and "_part" in f)
        print(f"Loading batchwise dataset from {path_or_dir} with {len(files)} parts")

        if not files:
            raise FileNotFoundError(f"No batchwise .pt files found in {path_or_dir}")
        
        s1_all, s2_all, lbl_all = [], [], []
        for f in files:
            s1, s2, lbl = torch.load(os.path.join(path_or_dir, f), map_location="cpu")
            s1_all.append(s1)
            s2_all.append(s2)
            lbl_all.append(lbl)
            
        s1 = torch.cat(s1_all, dim=0)
        s2 = torch.cat(s2_all, dim=0)
        lbl = torch.cat(lbl_all, dim=0)
        s1, s2, lbl = filter_nan_samples(s1, s2, lbl, ignore_index)  # Filters NaN samples

        return TensorTileDataset(
            s1, s2, lbl,
            augment=augment,
            oversample_rare=oversample_rare,
            oversample_factors=oversample_factors,
        )
    
    elif os.path.isfile(path_or_dir):
        s1, s2, lbl = torch.load(path_or_dir, map_location="cpu")
        s1, s2, lbl = filter_nan_samples(s1, s2, lbl) # Filters NaN samples
 
        return TensorTileDataset(
            s1, s2, lbl,
            augment=augment,
            oversample_rare=oversample_rare,
            oversample_factors=oversample_factors,
        )
    
    else:
        raise ValueError(f"Invalid path: {path_or_dir}")

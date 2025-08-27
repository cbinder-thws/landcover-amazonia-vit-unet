# this script utilizes the previous script (4_Batchwise-Dataset-Prep.py) to prepare datasets for training, validation, and testing.
# Move this script one level up in the directory structure.
# Input paths are partially set by config.yaml and under configurations.



import os
import random
import numpy as np
import rasterio
from collections import defaultdict, Counter

# Configurations
BASE_DIR = "C:/path/to/filtered_tiles_folder"   # containing subdirectories for IMG and LBL
LBL_DIR = os.path.join(BASE_DIR, "LBL")
IMG_DIR = os.path.join(BASE_DIR, "IMG")
OUT_DIR = "C:/path/to/serialized_dataset"       # outdir for the final datasets
N_TOTAL = 15_000                                # set total number of samples
SEED = 42

# Included and excluded codes (MapBiomas Class Codes)
included_codes = [3, 4, 5, 6, 9, 11, 12, 15, 20, 21, 24, 29, 33, 39, 41]  
excluded_codes = [1, 8, 10, 13, 14, 18, 19, 22, 26, 27, 31, 36, 46, 47, 48, 49, 50, 23, 35, 30, 32, 35, 40, 62]
random.seed(SEED)

os.makedirs(OUT_DIR, exist_ok=True)

tile_files = [f for f in os.listdir(LBL_DIR) if f.endswith('.tif')]
tile_to_codes = {}
tiles_per_code = defaultdict(set)

# Step 1: Scan label tiles and collect codes
print("Scanning label tiles...")
for tile_name in tile_files:
    lbl_path = os.path.join(LBL_DIR, tile_name)
    with rasterio.open(lbl_path) as src:
        labels = src.read(1)
        codes = set(np.unique(labels))
        if codes & set(excluded_codes):
            continue
        valid_codes = codes & set(included_codes)
        if valid_codes:
            tile_to_codes[tile_name] = valid_codes
            for c in valid_codes:
                tiles_per_code[c].add(tile_name)

print(f"Found valid tiles: {len(tile_to_codes)}")

# Step 2: Ensure at least one tile per included code
selected_tiles = set()
for c in included_codes:
    candidates = list(tiles_per_code[c] - selected_tiles)
    if not candidates:
        raise ValueError(f"No valid tiles found for class {c}!")
    t = random.choice(candidates)
    selected_tiles.add(t)

print(f"Tiles after adding rare classes: {len(selected_tiles)}")

# Step 3: Fill up to N_TOTAL
remaining = list(set(tile_to_codes.keys()) - selected_tiles)
random.shuffle(remaining)
n_needed = N_TOTAL - len(selected_tiles)
if n_needed > len(remaining):
    raise ValueError(f"Not enough valid tiles available({len(remaining)} left), to fill up to {N_TOTAL}.")
selected_tiles.update(remaining[:n_needed])
assert len(selected_tiles) == N_TOTAL

print(f"Final dataset size: {len(selected_tiles)} tiles")

# Step 4: Shuffle and split into train/val/test
all_tiles = list(selected_tiles)
random.shuffle(all_tiles)
n_train = int(N_TOTAL * 0.8)
n_val   = int(N_TOTAL * 0.1)
n_test  = N_TOTAL - n_train - n_val

split_tiles = {
    "train": set(all_tiles[:n_train]),
    "val":   set(all_tiles[n_train:n_train+n_val]),
    "test":  set(all_tiles[n_train+n_val:])
}

# Step 5: Ensure all included codes are in the training set
for c in included_codes:
    found = any(c in tile_to_codes[t] for t in split_tiles["train"])
    if not found:
        # Move from val/test to train
        moved = False
        for split in ["val", "test"]:
            for t in list(split_tiles[split]):
                if c in tile_to_codes[t]:
                    split_tiles[split].remove(t)
                    split_tiles["train"].add(t)
                    print(f"Move Tile {t} (Class {c}) from {split} to train.")
                    moved = True
                    break
            if moved:
                break
        if not moved:
            raise ValueError(f"No Tile with Class {c} found outside of train!")

# Step 6: Print stats (Tiles and pixels per class)
def print_stats(split_tiles, split_name):
    pixel_counts = Counter()
    class_tiles = {code: 0 for code in included_codes}
    for tile_name in split_tiles:
        lbl_path = os.path.join(LBL_DIR, tile_name)
        with rasterio.open(lbl_path) as src:
            labels = src.read(1)
            codes, counts = np.unique(labels, return_counts=True)
            for code, count in zip(codes, counts):
                if code in included_codes:
                    pixel_counts[code] += count
                    class_tiles[code] += 1
    print(f"\n[{split_name.upper()}] Tiles: {len(split_tiles)}")
    for code in included_codes:
        print(f"  Class {code}: {class_tiles[code]} Tiles, {pixel_counts[code]:,} Pixels")
    present = [c for c in included_codes if class_tiles[c] > 0]
    print("Included Classes:", present)

for split in ["train", "val", "test"]:
    print_stats(split_tiles[split], split)

# Step 7: Save lists (IMG\LBL paths)
for split in ["train", "val", "test"]:
    out_path = os.path.join(OUT_DIR, f"tiles_{split}.txt")
    with open(out_path, "w") as f:
        for tile_name in sorted(split_tiles[split]):
            img_path = os.path.join(IMG_DIR, tile_name)
            lbl_path = os.path.join(LBL_DIR, tile_name)
            f.write(f"{img_path}\t{lbl_path}\n")
    print(f"Saved: {out_path} ({len(split_tiles[split])} Tiles)")

print("All lists for the splits have been created and are ready for serialization.")

import os
import yaml
import torch
import numpy as np

from data.dataset import prepare_datasets_and_splits
from setup.prep_save_dataset_batchwise import serialize_dataset_in_batches, merge_pt_batches

def print_classes_in_pt(pt_path, split_name):
    s1, s2, lbl = torch.load(pt_path, map_location="cpu")
    classes = np.unique(lbl.cpu().numpy())
    print(f"{split_name}: {pt_path}")
    print(f"  Recommended Classes: {sorted([int(c) for c in classes])}\n")

def main():
    # 1. Adjust configuration path and output directory:
    config_path = "config.yaml"  # or absolute path
    outdir = "outputs/serialized_data"  # as in your config

    batch_size = 1024  # adjust if necessary

    print(f"Loading config: {config_path}")
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file '{config_path}' not found.")

    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    os.makedirs(outdir, exist_ok=True)

    # 2. Prepare datasets and splits
    print("Preparing datasets and splits (this may take some time)...")
    train_set, val_set, test_set = prepare_datasets_and_splits(config, outdir)
    print("Datasets prepared.")

    # 3. Serialize and merge
    for name, ds in [("train", train_set), ("val", val_set), ("test", test_set)]:
        split_dir = os.path.join(outdir, name)
        serialize_dataset_in_batches(ds, outdir, name, batch_size=batch_size)
        merged_path = os.path.join(outdir, f"dataset_{name}.pt")
        merge_pt_batches(split_dir, merged_path)

    print("\nAll splits have been serialized and merged!")
    print(f"Output directory: {os.path.abspath(outdir)}\n")
    print("You can now load the .pt files directly with torch.load(...) \n")

    # 4. Print out all included classes per split
    for split in ["train", "val", "test"]:
        pt_path = os.path.join(outdir, f"dataset_{split}.pt")
        print_classes_in_pt(pt_path, split.upper())

if __name__ == "__main__":
    main()

# utils/prediction.py
# Save predictions as GeoTIFFs with original Tile IDs and optionally softmax maps 
# NOTE: Disable ser_data_path in config to ensure loading of original image tiles
# NOTE: This script is experimental and not fully refined

import torch
import rasterio
import numpy as np
import os
import re
from tqdm import tqdm
import pandas as pd

# Extract tile ID from file path
def extract_tile_id_from_path(path):
    match = re.search(r"Tile_(\d{6})", os.path.basename(path))
    return match.group(1) if match else os.path.splitext(os.path.basename(path))[0]

# Load tile IDs
def build_tileid_to_path_mapping(tile_lbl_folder):
    """
    Accepts any filename pattern that includes 'Tile_XXXXXX'
    """
    mapping = {}
    for fname in os.listdir(tile_lbl_folder):
        match = re.search(r"Tile_(\d{6})", fname)
        if match:
            tile_id = match.group(1)
            full_path = os.path.join(tile_lbl_folder, fname)
            mapping[tile_id] = full_path
    return mapping

# Save predictions and softmax as GeoTIFFs
def save_predictions_geotiff(
    model,
    dataset,
    device,
    save_base_dir,
    split='',  # "train" or "val" or "test"
    code_to_class=None,
    index_to_code=None,
    tile_lbl_folder=None,
    softmax=False
):
    """
    Save prediction and softmax GeoTIFFs using georeferencing from label tiles. Tile IDs are read from dataset.get_tile_ids()
    Corresponding source files are looked up in tile_lbl_folder (222x224 px label tiles) using tile ID matching
    """
    assert split in ["train", "val", "test"], "split must be 'train', 'val' or 'test'"
    if tile_lbl_folder is None:
        raise ValueError("tile_lbl_folder must be provided.")
    if not hasattr(dataset, 'get_tile_ids'):
        raise AttributeError("Dataset must implement get_tile_ids() method.")

    save_dir = os.path.join(save_base_dir, f"prediction_{split}set")
    os.makedirs(save_dir, exist_ok=True)

    # Map tile IDs to their paths
    tile_ids = dataset.get_tile_ids()
    tileid_to_path = build_tileid_to_path_mapping(tile_lbl_folder)

    if len(tile_ids) != len(dataset):
        print(f"[ERROR] Mismatch: {len(tile_ids)} tile IDs vs {len(dataset)} samples.")
        return

    # Set model to evaluation mode
    model.eval()
    
    # Disable gradient calculation
    with torch.no_grad():
        # Iterate over dataset
        for idx in tqdm(range(len(dataset)), desc=f"Saving predictions for {split} set"):
            s1, s2, _ = dataset[idx]
            tile_id = tile_ids[idx]
            src_path = tileid_to_path.get(tile_id)

            if src_path is None or not os.path.exists(src_path):
                print(f"[WARNING] Missing geoinfo file for tile {tile_id}, skipping.")
                continue

            s1 = s1.unsqueeze(0).to(device)
            s2 = s2.unsqueeze(0).to(device)
            logits = model(s1, s2) 
            pred_indices = logits.argmax(dim=1).squeeze(0).cpu().numpy()
            code_map = np.vectorize(lambda x: index_to_code.get(x, 0)) # type: ignore
            pred_class_codes = code_map(pred_indices).astype(np.uint16)

            
            try:
                # Read geoinfo from source raster
                with rasterio.open(src_path) as src:
                    meta = src.meta.copy()
                    meta.update({"count": 1, "dtype": pred_class_codes.dtype, "nodata": 0})
                    out_pred = os.path.join(save_dir, f"pred_Tile_{tile_id}.tif")
                    with rasterio.open(out_pred, "w", **meta) as dst:
                        dst.write(pred_class_codes, 1)

                    # softmax map
                    if softmax:
                        softmax_map = torch.nn.functional.softmax(logits, dim=1).squeeze(0).cpu().numpy()
                        meta.update({"count": softmax_map.shape[0], "dtype": "float32", "nodata": None})
                        out_soft = os.path.join(save_dir, f"softmax_Tile_{tile_id}.tif")
                        with rasterio.open(out_soft, "w", **meta) as dst:
                            dst.write(softmax_map)

                        if index_to_code and code_to_class:
                            mapping_txt = os.path.join(save_dir, "softmax_band_mapping.txt")
                            with open(mapping_txt, "w", encoding="utf-8") as f:
                                f.write("Softmax band mapping (Band 1 = first class):\n")
                                for band_idx, class_idx in enumerate(sorted(index_to_code.keys())):
                                    code = index_to_code[class_idx]
                                    name = code_to_class.get(code, f"Class_{code}")
                                    f.write(f"Band {band_idx+1}: {code} ({name})\n")
            except Exception as e:
                print(f"[ERROR] Failed to save for tile {tile_id}: {e}")
                continue

    print(f"All predictions for {split} set saved in: {save_dir}")


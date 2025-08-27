# This script filters and copies image-label pairs from a dataset,
# ensuring that only pairs without NoData pixels are retained.

import os
import glob
import rasterio
import numpy as np
import shutil

def get_sample_id(path: str) -> str:
    """
    Extract the unique sample identifier from a filename of form:
      IMG_<rest>.tif  or  LBL_<rest>.tif
    E.g. 'IMG_ID01_Tile_000106.tif' and 'LBL_ID01_Tile_000106.tif'
    both yield sample_id 'ID01_Tile_000106'.
    """
    name = os.path.splitext(os.path.basename(path))[0]
    # Remove the IMG_ or LBL_ prefix:
    if name.startswith("IMG_"):
        return name[len("IMG_"):]
    if name.startswith("LBL_"):
        return name[len("LBL_"):]
    return name

def filter_and_copy_dataset(
    image_dir: str,
    label_dir: str,
    output_base_dir: str,
    img_nodata: float = -9999,
    lbl_nodata: int   = 65535
):
    """
    Filters out any image/label pair containing NoData pixels,
    matching by the common sample_id (after the 'IMG_'/'LBL_' prefix),
    and copies the clean pairs to output_base_dir/IMG and /LBL.
    """
    # Prepare output folders
    out_img = os.path.join(output_base_dir, "IMG")
    out_lbl = os.path.join(output_base_dir, "LBL")
    os.makedirs(out_img, exist_ok=True)
    os.makedirs(out_lbl, exist_ok=True)

    # List all files
    img_paths = glob.glob(os.path.join(image_dir, "*.tif"))
    lbl_paths = glob.glob(os.path.join(label_dir, "*.tif"))

    # Build a map from sample_id -> label path
    lbl_map = { get_sample_id(p): p for p in lbl_paths }

    kept = 0
    total = 0

    for img_path in img_paths:
        sid = get_sample_id(img_path)
        lbl_path = lbl_map.get(sid)
        if lbl_path is None:
            # no matching label file
            continue

        total += 1

        # Read image and label
        with rasterio.open(img_path) as img_ds:
            img_arr = img_ds.read().astype(np.float32)
        with rasterio.open(lbl_path) as lbl_ds:
            lbl_arr = lbl_ds.read(1)

        # Skip if any NoData pixels
        if np.any(img_arr == img_nodata) or np.any(lbl_arr == lbl_nodata):
            continue

        # Copy clean pairs
        img_fname = os.path.basename(img_path)
        lbl_fname = os.path.basename(lbl_path)
        shutil.copy(img_path, os.path.join(out_img, img_fname))
        shutil.copy(lbl_path, os.path.join(out_lbl, lbl_fname))
        kept += 1

    print(f"Filtered dataset: kept {kept}/{total} samples without NoData.")
    print(f"Cleaned images are in: {out_img}")
    print(f"Cleaned labels are in: {out_lbl}")


if __name__ == "__main__":
    image_dir       = "C:/path/to/image_tiles_folder"
    label_dir       = "C:/path/to/label_tiles_folder"
    output_base_dir = "C:/path/to/filtered_tiles_folder"

    filter_and_copy_dataset(
        image_dir=image_dir,
        label_dir=label_dir,
        output_base_dir=output_base_dir,
        img_nodata=-9999,
        lbl_nodata=65535
    )

# Statistics and Visualization of Class Distribution of serialized datasets


import os
import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import json
from collections import Counter

from data.dataset_info import included_codes, code_to_class, code_to_color, index_to_code  

PT_PATH = "C:/path/to/serialized_dataset/dataset_train.pt" # Set split path
LABEL_NODATA = 255  
OUT_FOLDER = os.path.dirname(PT_PATH)
BASENAME  = os.path.splitext(os.path.basename(PT_PATH))[0]
OUT_PIXEL_CSV   = os.path.join(OUT_FOLDER, f"{BASENAME}_class_pixel_table.csv")
OUT_PIXEL_PNG   = os.path.join(OUT_FOLDER, f"{BASENAME}_class_pixel_histogram.png")
OUT_TILE_CSV    = os.path.join(OUT_FOLDER, f"{BASENAME}_class_tile_table.csv")
OUT_TILE_PNG    = os.path.join(OUT_FOLDER, f"{BASENAME}_class_tile_histogram.png")
OUT_COOC_PNG    = os.path.join(OUT_FOLDER, f"{BASENAME}_class_overlap_heatmap.png")
OUT_TILECLASS   = os.path.join(OUT_FOLDER, f"{BASENAME}_tile_to_classes.json")
OUT_SEL_TILES   = os.path.join(OUT_FOLDER, f"{BASENAME}_selected_tiles.json")

print(f"Loading {PT_PATH} ...")
s1, s2, lbl = torch.load(PT_PATH, map_location="cpu")
if hasattr(lbl, "numpy"):
    lbl = lbl.numpy()

num_tiles = lbl.shape[0]
print(f"Dataset: {num_tiles} tiles | shape: {lbl.shape}")

class_pixel_counter = Counter()
class_tile_counter  = Counter()
tile_to_classes = {}
selected_tiles = []

for i in range(num_tiles):
    tile_label = lbl[i]
    mask = (tile_label != LABEL_NODATA)
    vals, counts = np.unique(tile_label[mask], return_counts=True)
    classes_in_tile = []
    for v, c in zip(vals, counts):
        if 0 <= v < len(index_to_code):  # v is class ID
            class_code = index_to_code[v]
            class_pixel_counter[class_code] += int(c)
            classes_in_tile.append(class_code)
    for code in set(classes_in_tile):
        class_tile_counter[code] += 1
    tile_to_classes[f"tile_{i:06d}"] = sorted(classes_in_tile)
    selected_tiles.append({"index": i})

with open(OUT_TILECLASS, "w") as f:
    json.dump(tile_to_classes, f)
with open(OUT_SEL_TILES, "w") as f:
    json.dump(selected_tiles, f)
print(f"Tile-to-classes-Map gespeichert: {OUT_TILECLASS}")
print(f"Alle Tiles als selected_tiles.json gespeichert: {OUT_SEL_TILES}")

# Prepare for reporting
present_codes = [c for c in included_codes if c in class_pixel_counter]
pixel_counts = [class_pixel_counter[c] for c in present_codes]
class_colors = [code_to_color.get(c, "#888888") for c in present_codes]

# Pixel-wise histogram
df_pixel = pd.DataFrame({
    "Class Code": present_codes,
    "Class Name": [code_to_class.get(c, f"Class {c}") for c in present_codes],
    "Pixel Count": pixel_counts
})
df_pixel.to_csv(OUT_PIXEL_CSV, index=False)

plt.figure(figsize=(16, 6))
bars = plt.bar(present_codes, pixel_counts, color=class_colors)
plt.title("Pixel Occurrence per Class (Class Code)")
plt.xlabel("Class Code")
plt.ylabel("Pixel Count")
plt.xticks(present_codes, [f"{c}\n{code_to_class.get(c, '')}" for c in present_codes], rotation=30, ha='right')
plt.grid(axis="y", linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig(OUT_PIXEL_PNG, dpi=300)
print(f"Pixel-wise table saved: {OUT_PIXEL_CSV}")
print(f"Pixel-wise histogram saved: {OUT_PIXEL_PNG}")

# Tile wise histogram
tile_counts = [class_tile_counter[c] for c in present_codes]
df_tile = pd.DataFrame({
    "Class Code": present_codes,
    "Class Name": [code_to_class.get(c, f"Class {c}") for c in present_codes],
    "Tile Occurrence": tile_counts
})
df_tile.to_csv(OUT_TILE_CSV, index=False)

plt.figure(figsize=(16, 6))
bars = plt.bar(present_codes, tile_counts, color=class_colors)
plt.title("Tile Occurrence per Class (Class Code)")
plt.xlabel("Class Code")
plt.ylabel("Number of Tiles Containing Class")
plt.xticks(present_codes, [f"{c}\n{code_to_class.get(c, '')}" for c in present_codes], rotation=30, ha='right')
plt.grid(axis="y", linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig(OUT_TILE_PNG, dpi=300)
print(f" Tile-wise table saved: {OUT_TILE_CSV}")
print(f"  Tile-wise histogram saved: {OUT_TILE_PNG}")

#  Co-occurence Heat Map
matrix = pd.DataFrame(0, index=present_codes, columns=present_codes)
for tile_classes in tile_to_classes.values():
    unique = sorted(set(tile_classes))
    for i in unique:
        for j in unique:
            matrix.loc[i, j] += 1

plt.figure(figsize=(10, 8))
sns.heatmap(matrix, cmap="YlGnBu", linewidths=0.2, square=True,
            xticklabels=[f"{c}\n{code_to_class.get(c,'')}" for c in present_codes],
            yticklabels=[f"{c}\n{code_to_class.get(c,'')}" for c in present_codes],
            cbar_kws={'label': 'Tiles with both classes'})
plt.title("Class Co-occurrence Heatmap (Class Codes)")
plt.xlabel("Class Code")
plt.ylabel("Class Code")
plt.tight_layout()
plt.savefig(OUT_COOC_PNG, dpi=300)
print(f" Class overlap heatmap saved: {OUT_COOC_PNG}")

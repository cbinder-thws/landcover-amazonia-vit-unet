# data/dataset_info.py
# Contains metadata about the reference data (MapBiomas Collection 8)

from collections import OrderedDict
import numpy as np
from matplotlib.colors import ListedColormap, BoundaryNorm

# Class codes and their corresponding names and colors
# Source: https://brasil.mapbiomas.org/wp-content/uploads/sites/4/2023/08/ATBD-Collection-8-v1.docx.pdf (page 20)
code_to_class = {
    1: "Forest", 3: "Forest Formation", 4: "Savanna Formation", 5: "Mangrove", 6: "Floodable Forest",
    9: "Forest Plantation", 10: "Non Forest Natural Formation", 11: "Wetland", 12: "Grassland Formation", 13: "Other non Forest Formations", 14: "Farming",
    15: "Pasture", 18: "Agriculture", 19: "Temporary Crop", 20: "Sugar Cane", 21: "Mosaic of Uses",
    22: "Non vegetated", 23: "Beach / Dune", 24: "Urban", 25: "Other Non-Veg", 26: "Water", 27: "Not Observed",
    29: "Rocky Outcrop", 30: "Mining", 31: "Aquaculture", 32: "Salt Flat", 33: "River/Lake/Ocean",
    35: "Palm Oil", 36: "Perennial Crop", 39: "Soybean", 40: "Rice", 41: "Other Temp. Crop",
    46: "Coffee", 47: "Citrus", 48: "Other Per. Crop", 49: "Wooded Sandbank", 50: "Herb. Sandbank Vegetation",
    62: "Cotton (beta)"
}   

# Color for each class code
# Source: https://brasil.mapbiomas.org/wp-content/uploads/sites/4/2023/08/Legenda-Colecao-8-LEGEND-CODE.pdf
code_to_color = {
    1: "#1f8d49", 3: "#1f8d49", 4: "#7dc975", 5: "#04381d", 6: "#026975", 9: "#7a5900",
    10: "#ad975a", 11: "#519799", 12: "#d6bc74", 13: "#d89f5c", 14: "#FFFFB2", 15: "#edde8e",
    18: "#E974ED", 19: "#C27BA0", 20: "#db7093", 21: "#ffefc3", 22: "#d4271e",
    23: "#ffa07a", 24: "#d4271e", 25: "#db4d4f", 26: "#0000FF", 27: "#ffffff",
    29: "#ffaa5f", 30: "#9c0027", 31: "#091077", 32: "#fc8114", 33: "#2532e4",
    35: "#9065d0", 36: "#d082de", 39: "#f5b3c8", 40: "#c71585", 41: "#f54ca9",
    46: "#d68fe2", 47: "#9932cc", 48: "#e6ccff", 49: "#02d659", 50: "#ad5100",
    62: "#ff69b4"
}  

# Lists of classes that are excluded and included in the dataset
notoccuring_classes = [1, 8, 10, 13, 14, 18, 19, 22, 25, 26, 27, 31, 36, 46, 47, 48, 49, 50]
too_small_classes = [23, 35, 30, 32, 40, 62]
excluded_codes = [1, 8, 10, 13, 14, 18, 19, 22, 26, 27, 31, 36, 46, 47, 48, 49, 50, 23, 35, 30, 32, 35, 40, 62]
included_codes = [
    3,   # Forest Formation
    4,   # Savanna Formation
    5,   # Mangrove
    6,   # Floodable Forest
    9,   # Forest Plantation
    11,  # Wetland
    12,  # Grassland Formation
    15,  # Pasture
    20,  # Sugar Cane
    21,  # Mosaic of Uses
    24,  # Urban
    29,  # Rocky Outcrop
    33,  # River/Lake/Ocean
    39,  # Soybean
    41   # Other Temp. Crops
] 

# Number of classes in the dataset after excluding not occurring and too small classes
num_classes = len(included_codes)  

# Remapping from class index to original class code
index_to_code = {idx: code for idx, code in enumerate(included_codes)}   

# hard coded index_to_code mapping for reference
# index_to_code = {
#     0: 3,   # ID 0 → Code 3  ("Forest Formation")
#     1: 4,   # ID 1 → Code 4  ("Savanna Formation")
#     2: 5,   # ID 2 → Code 5  ("Mangrove")
#     3: 6,   # ID 3 → Code 6  ("Floodable Forest")
#     4: 9,   # ID 4 → Code 9  ("Forest Plantation")
#     5: 11,  # ID 5 → Code 11 ("Wetland")
#     6: 12,  # ID 6 → Code 12 ("Grassland Formation")
#     7: 15,  # ID 7 → Code 15 ("Pasture")
#     8: 20,  # ID 8 → Code 20 ("Sugar Cane")
#     9: 21,  # ID 9 → Code 21 ("Mosaic of Uses")
#     10: 24, # ID 10 → Code 24 ("Urban")
#     11: 29, # ID 11 → Code 29 ("Rocky Outcrop")
#     12: 33, # ID 12 → Code 33 ("River/Lake/Ocean")
#     13: 39, # ID 13 → Code 39 ("Soybean")
#     14: 41  # ID 14 → Code 41 ("Other Temp. Crops")
# }  

# Remapping from original class code to index
code_to_index = {codeid: idx for idx, codeid in index_to_code.items()}   

# class code to class name for included codes
code_to_class = {codeid: code_to_class[codeid] for codeid in included_codes}   

# class code to color for included codes
code_to_color = {codeid: code_to_color[codeid] for codeid in included_codes}   

# sorted lists of used class codes and class IDs
used_class_code = sorted(code_to_class.keys())   # used_class_code  = [3, 4, 5, 6, 9, 11, 12, 15, 20, 21, 24, 29, 33, 39, 41]
used_class_ids = sorted(index_to_code.keys()) 

# code to used class names and colors
visual_class_names = [code_to_class[cid] for cid in used_class_code]  
label_colors = [code_to_color[cid] for cid in used_class_code]  

# colormap and normalization for global visualization
global_cmap_colors = [code_to_color[index_to_code[i]] for i in range(num_classes)]
global_cmap = ListedColormap(global_cmap_colors + ["#bbbbbb"])
global_norm = BoundaryNorm(range(num_classes + 2), global_cmap.N)

# Remapping for global colormap
def remap_for_global_cmap(img, ignore_index=255, num_classes=15):
    out = img.copy()
    out[out == ignore_index] = num_classes
    return out

# Get color from code ID
def get_color_from_index(index: int) -> str:
    if index == 255:  
        return "#ffffff"
    code = index_to_code.get(index)
    color_to_index = code_to_color.get(code,  "#ffffff" )
    return color_to_index    

# Get class name from code ID
def get_classname_from_index(index: int) -> str: 
    code_id = index_to_code.get(index)
    if index == 255:
        return "Ignored"        
    return code_to_class.get(code_id, f"Class {code_id}")

# Format metric per class for logging
def format_metric_per_class(
    metric_list, metric_name, index_to_code, code_to_class, excluded_codes=None
):
    """
    returns: ClassName (Class Code X, Class ID Y): metric_name = value
    """
    if excluded_codes is None:
        excluded_codes = []

    out = []
    for c, score in enumerate(metric_list):
        code = index_to_code.get(c, None)
        cls_name = code_to_class.get(code, f"Class {code}")
        if code in excluded_codes:
            value_str = f"{metric_name} = []"
        elif score is None:
            value_str = f"{metric_name} = -"
        else:
            value_str = f"{metric_name} = {score:.6f}"
        out.append(f"{cls_name} (Class Code {code}, Class ID {c}): {value_str}")
    return ", ".join(out)



# | #  | Remapped Index (idx) | Original Class Code (codeid) | Class Name          | Color   |
# | -- | -------------------- | ---------------------------- | ------------------- | ------- |
# | 0  | 0                    | 3                            | Forest Formation    | #1f8d49 |
# | 1  | 1                    | 4                            | Savanna Formation   | #7dc975 |
# | 2  | 2                    | 5                            | Mangrove            | #04381d |
# | 3  | 3                    | 6                            | Floodable Forest    | #026975 |
# | 4  | 4                    | 9                            | Forest Plantation   | #7a5900 |
# | 5  | 5                    | 11                           | Wetland             | #519799 |
# | 6  | 6                    | 12                           | Grassland Formation | #d6bc74 |
# | 7  | 7                    | 15                           | Pasture             | #edde8e |
# | 8  | 8                    | 20                           | Sugar Cane          | #db7093 |
# | 9  | 9                    | 21                           | Mosaic of Uses      | #ffefc3 |
# | 10 | 10                   | 24                           | Urban               | #d4271e |
# | 11 | 11                   | 29                           | Rocky Outcrop       | #ffaa5f |
# | 12 | 12                   | 33                           | River/Lake/Ocean    | #2532e4 |
# | 13 | 13                   | 39                           | Soybean             | #f5b3c8 |
# | 14 | 14                   | 41                           | Other Temp. Crop    | #f54ca9 |



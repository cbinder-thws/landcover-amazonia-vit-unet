# utils/visualization.py
# Visualizations for model analysis

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.lines as mlines
import seaborn as sns
import torch
import random

from data.reference_info import (
    get_color_from_index,
    get_classname_from_index,
    code_to_index,
    index_to_code,
    code_to_color,
    code_to_class,
    included_codes,
    remap_for_global_cmap,
    global_cmap,
    global_cmap_colors,
    global_norm
)


IGNORE_INDEX = 255
MASK_COLOR = "#bbbbbb" 

# Mapping Dictionaries
code_to_color[IGNORE_INDEX] = MASK_COLOR
code_to_class[IGNORE_INDEX] = "Ignored"

# Plot parameters 
rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Computer Modern', 'DejaVu Serif', 'Times New Roman'],
    'font.size': 11,
    'axes.titlesize': 12,
    'axes.labelsize': 11,
    'legend.fontsize': 5,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'figure.dpi': 500,
    'savefig.dpi': 500,
    'text.usetex': False
})


# Save confusion matrix as image and csv
def save_confusion_matrix(
    conf_matrix,
    class_names,           
    present_indices=None,   
    modelname='',
    split='',
    save_path=None,
    visualize_outputs=False,
    title="Confusion Matrix"
):

    # Filter to present classes if provided (always indices, not codes)
    if present_indices is not None:
        idx = present_indices
        cm = conf_matrix[np.ix_(idx, idx)]
        names = [class_names[i] for i in idx]
    else:
        cm = conf_matrix
        names = class_names

    if cm.size == 0 or len(names) == 0:
        print(f"Warning: Confusion matrix for split {split} is empty, skipping plot.")
        return

    # Normalize per row for plot (percentage view)
    cm_plot = cm.astype(np.float32)
    row_sums = cm_plot.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1  # avoid division by zero
    cm_plot = cm_plot / row_sums

    df_cm = pd.DataFrame(cm_plot, index=names, columns=names)
    fig = plt.figure(figsize=(10, 8), constrained_layout=True)

    mask_offdiag = np.ones(df_cm.shape, dtype=bool)
    np.fill_diagonal(mask_offdiag, False)
    mask_diag = ~mask_offdiag

    fmt = ".2f"

    ax = sns.heatmap(
        df_cm,
        mask=mask_diag,
        annot=True,
        fmt=fmt,
        cmap="YlGnBu",
        annot_kws={"size": 10},
        cbar_kws={"shrink": 0.75}
    )
    sns.heatmap(
        df_cm,
        mask=mask_offdiag,
        annot=True,
        fmt=fmt,
        cmap="YlGnBu",
        annot_kws={"size": 10, "weight": "bold"},
        cbar=False,
        ax=ax
    )

    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("True", fontsize=12)
    full_title = f"{modelname} — {title} ({split.upper()})".strip()
    ax.set_title(full_title, fontsize=14)
    plt.xticks(rotation=45, ha="right", fontsize=10)
    plt.yticks(rotation=0, fontsize=10)

    if save_path:
        os.makedirs(save_path, exist_ok=True)
        fname_img = f"{modelname}_{split}_confusion_matrix.png" if modelname else f"{split}_confusion_matrix.png"
        out_img = os.path.join(save_path, fname_img)
        fig.savefig(out_img, bbox_inches="tight", dpi=500)
        fname_img_svg = f"{modelname}_{split}_confusion_matrix.svg" if modelname else f"{split}_confusion_matrix.svg"
        out_img_svg = os.path.join(save_path, fname_img_svg)
        fig.savefig(out_img_svg, bbox_inches="tight")
        print("Confusion matrix heatmap saved to:", out_img)

        fname_csv = f"{modelname}_{split}_confusion_matrix.csv" if modelname else f"{split}_confusion_matrix.csv"
        out_csv = os.path.join(save_path, fname_csv)
        pd.DataFrame(cm, index=names, columns=names).to_csv(out_csv, sep=";")
        print("Confusion matrix values saved to:", out_csv)

    if visualize_outputs:
        plt.show()
    plt.close()

# Plot grouped bar chart for per-class metrics
def plot_per_class_metrics(
    iou_dict,
    precision_dict,
    recall_dict,
    f1_dict=None,
    code_to_class=None,    
    index_to_code=None,    
    present_indices=None, 
    modelname='',
    save_path=None,
    visualize_outputs=False
):
    """
    Plots a grouped bar chart with per-class IoU, Precision, Recall and F1-score.
    """
    import numpy as np
    import matplotlib.pyplot as plt
    import os

    def ensure_dict(d):
        if isinstance(d, dict):
            return d
        if isinstance(d, (list, np.ndarray)):
            return {i: v for i, v in enumerate(d)}
        return {}

    iou_dict = ensure_dict(iou_dict)
    precision_dict = ensure_dict(precision_dict)
    recall_dict = ensure_dict(recall_dict)
    if f1_dict is not None:
        f1_dict = ensure_dict(f1_dict)

    # Select the indices to plot (all by default)
    if present_indices is None:
        present_indices = sorted(iou_dict.keys())

    metrics = ["IoU", "Precision", "Recall"]
    if f1_dict is not None:
        metrics.append("F1")

    data = {metric: [] for metric in metrics}
    labels = []

    for idx in present_indices:
        # Axis label: use class name and code if available, otherwise just index
        if index_to_code is not None and code_to_class is not None:
            code = index_to_code[idx]
            label_str = f"{code_to_class.get(code, str(code))} ({code})"
        else:
            label_str = str(idx)
        labels.append(label_str)
        data["IoU"].append(iou_dict.get(idx, 0.0) or 0.0)
        data["Precision"].append(precision_dict.get(idx, 0.0) or 0.0)
        data["Recall"].append(recall_dict.get(idx, 0.0) or 0.0)
        if f1_dict is not None:
            data["F1"].append(f1_dict.get(idx, 0.0) or 0.0)

    if not labels:
        print("Warning: No present classes for metric plot.")
        return

    x = np.arange(len(labels))
    width = 0.2 if "F1" in metrics else 0.25

    fig, ax = plt.subplots(figsize=(max(10, len(labels) * 0.6), 5))
    offset = -width if len(metrics) == 4 else -width * 1.5


    for i, metric in enumerate(metrics):
        bars = ax.bar(x + offset + i * width, data[metric], width, label=metric)
        for bar, val in zip(bars, data[metric]):
            x_label = bar.get_x() + bar.get_width() * 0.5
            ax.text(
                x_label,
                bar.get_height() + 0.01,
                f"{val * 100:.1f}%",
                ha='center',
                va='bottom',
                fontsize=5,
                weight='normal',
                rotation=90,
                fontdict={'family': 'sans-serif', 'stretch': 'ultra-condensed', 'style': 'normal'}
            )

    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.set_title("Per-Class Metrics" + (f" — {modelname}" if modelname else ""))
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha='right')
    ax.legend()
    ax.grid(True, axis='y', linestyle='--', alpha=0.5)

    fig.tight_layout()
    if save_path:
        os.makedirs(save_path, exist_ok=True)
        fname = f"{modelname}_per_class_metrics.png" if modelname else "per_class_metrics.png"
        fig.savefig(os.path.join(save_path, fname), dpi=500, bbox_inches="tight")
        fname_svg = f"{modelname}_per_class_metrics.svg" if modelname else "per_class_metrics.svg"
        fig.savefig(os.path.join(save_path, fname_svg), bbox_inches="tight")
        print("Per-class metric chart saved to:", os.path.join(save_path, fname))
    if visualize_outputs:
        plt.show()
    plt.close()


# Plot class distribution as bar chart
def plot_class_distribution(
    label_tensor_or_array,
    code_to_class,
    code_to_color,
    index_to_code,     
    modelname='',
    save_path=None,
    visualize_outputs=False,
    present_indices=None  
):
    IGNORE_INDEX = 255

    # Convert to numpy array if needed
    labels_np = (
        label_tensor_or_array.numpy()
        if hasattr(label_tensor_or_array, "numpy")
        else np.asarray(label_tensor_or_array)
    )
    labels_flat = labels_np.flatten()

    # Only count actual indices (ignores IGNORE_INDEX)
    indices_flat = labels_flat[labels_flat != IGNORE_INDEX]

    unique, counts = np.unique(indices_flat, return_counts=True)
    count_dict = dict(zip(unique, counts))

    if present_indices is None:
        present_indices = [
            idx for idx in sorted(count_dict.keys())
            if idx != IGNORE_INDEX and idx in index_to_code
        ]

    # Build labels and colors for the x-axis
    x_labels = [
        f"{code_to_class.get(index_to_code[idx], str(index_to_code[idx]))} ({index_to_code[idx]})"
        for idx in present_indices
    ]
    y_counts = [count_dict.get(idx, 0) for idx in present_indices]
    colors = [code_to_color.get(index_to_code[idx], "#cccccc") for idx in present_indices]

    total = sum(y_counts)
    if total == 0:
        raise ValueError("No class pixels found in label_tensor_or_array.")

    width_px = max(10, 0.65 * len(x_labels))
    fig_height = max(6, 0.5 * len(x_labels))
    fig, ax = plt.subplots(figsize=(width_px, fig_height))

    bars = ax.bar(x_labels, y_counts, color=colors)

    ax.set_ylabel("Pixel Count")
    ax.set_xlabel("Classes")
    title = f"Class Distribution — {modelname}" if modelname else "Class Distribution"
    ax.set_title(title, fontsize=14, wrap=True)
    ax.set_xticks(np.arange(len(x_labels)))
    ax.set_xticklabels(x_labels, rotation=38, ha='right', fontsize=11)
    ax.grid(True, axis='y', linestyle='--', alpha=0.5)

    ylim_max = int(max(y_counts) * 1.15 + 1)
    ax.set_ylim(0, ylim_max)

    for bar, count in zip(bars, y_counts):
        percent = 100 * count / total
        ax.annotate(
            f'{count}\n({percent:.2f}%)',
            xy=(bar.get_x() + bar.get_width() / 2, count),
            xytext=(0, 4),
            textcoords="offset points",
            ha='center', va='bottom',
            fontsize=8, rotation=0,
        )

    fig.tight_layout()
    if save_path:
        os.makedirs(save_path, exist_ok=True)
        fname = f"{modelname}_class_distribution.png" if modelname else "class_distribution.png"
        fig.savefig(os.path.join(save_path, fname), dpi=500, bbox_inches="tight")
        fname_svg = f"{modelname}_class_distribution.svg" if modelname else "class_distribution.svg"
        fig.savefig(os.path.join(save_path, fname_svg), bbox_inches="tight")    
    if visualize_outputs:
        plt.show()
    plt.close()


# Normalize S2 tensor to RGB array for display
def normalize_rgb_linear(image, gamma=0.95):
    """
    Normalizes a [C,H,W] Sentinel-2 image to RGB [H,W,3] for visualization.
    Adjusts blue/red/green balance for more natural visualization.
    """
    arr = image[[2, 1, 0]].astype(np.float32)  # [R, G, B]
    arr_out = np.zeros_like(arr)
    # Linear min-max normalization per channel (RGB order: [2,1,0])
    for i in range(3):
        min_val = arr[i].min()
        max_val = arr[i].max()
        arr_out[i] = (arr[i] - min_val) / (max_val - min_val + 1e-6)
    arr_out = np.clip(arr_out, 0.0, 1.0)
    # Color balance adjustment: 
    r_gain = 0.80   # Reduce red a bit
    g_gain = 1.06   # Slightly increase green
    b_gain = 1.17   # Increase blue
    arr_out[0] *= r_gain
    arr_out[1] *= g_gain
    arr_out[2] *= b_gain
    arr_out = np.clip(arr_out, 0.0, 1.0)
    # Brightness adjustment (very slight)
    arr_out = np.power(arr_out, gamma)
    return np.transpose(arr_out, (1, 2, 0))

# Visualize single sample: S2 RGB, label, prediction
def visualize_sample(
    s1, s2, label, prediction,
    modelname='', sample_idx=None,
    visualize_outputs=False, save_path=None
):
    num_classes = len(index_to_code)
    mapped_label = remap_for_global_cmap(label.cpu().numpy(), ignore_index=IGNORE_INDEX, num_classes=num_classes)
    mapped_pred = remap_for_global_cmap(prediction.cpu().numpy(), ignore_index=IGNORE_INDEX, num_classes=num_classes)
    s2_rgb = normalize_rgb_linear(s2.cpu().numpy())

    label_present = set(np.unique(label.cpu().numpy()))
    pred_present = set(np.unique(prediction.cpu().numpy()))
    present_indices = sorted((label_present | pred_present) - {IGNORE_INDEX})

    fig = plt.figure(figsize=(12, 4))
    gs = gridspec.GridSpec(1, 4, width_ratios=[1, 1, 1, 0.25], wspace=0.05)
    imgs = [s2_rgb, mapped_label, mapped_pred]
    titles = ["Sentinel-2 RGB", "Ground Truth", "Prediction"]

    for i, (img, title) in enumerate(zip(imgs, titles)):
        ax = plt.subplot(gs[i])
        if i == 0:
            ax.imshow(img)
        else:
            ax.imshow(img, cmap=global_cmap, norm=global_norm)
        ax.axis('off')
        ax.set_title(title)

    legend_ax = plt.subplot(gs[3])
    legend_ax.axis('off')
    patches = [
        Patch(facecolor=code_to_color[index_to_code[i]],
              label=f"{code_to_class[index_to_code[i]]} ({index_to_code[i]})")
        for i in present_indices
    ]
    if np.any(label.cpu().numpy() == IGNORE_INDEX) or np.any(prediction.cpu().numpy() == IGNORE_INDEX):
        patches.append(Patch(facecolor=MASK_COLOR, label="Ignored"))
    legend_ax.legend(handles=patches, loc='center left', frameon=False, title="Classes")

    # Save and show
    if save_path:
        filename = f"{modelname}_sample_prediction.png" if modelname else "sample_prediction.png"
        full_save_path = os.path.abspath(os.path.join(save_path, filename))
        print("Saving figure to:", full_save_path)
        os.makedirs(os.path.dirname(full_save_path), exist_ok=True)
        fig.savefig(full_save_path, bbox_inches='tight', dpi=500)
        filename_svg = f"{modelname}_sample_prediction.svg" if modelname else "sample_prediction.svg"
        full_save_path_svg = os.path.abspath(os.path.join(save_path, filename_svg))
        os.makedirs(os.path.dirname(full_save_path_svg), exist_ok=True)
        fig.savefig(full_save_path_svg, bbox_inches='tight')
    if visualize_outputs:
        plt.show()
    plt.close()

# Visualize collage of k samples
def visualize_sample_collage(
    model, dataset, device,
    num_samples=5, modelname='', visualize_outputs=False, save_path=None
):
    """
    Visualizes a collage of several samples with GT and prediction
    """
    model.eval()
    num_classes = len(index_to_code)
    valid_indices = [
        i for i in range(len(dataset))
        if IGNORE_INDEX not in dataset[i][2].cpu().numpy()
    ]
    if len(valid_indices) == 0:
        print("No valid samples without ignored pixels found in dataset.")
        return
    if len(valid_indices) < num_samples:
        print(f"Warning: Only {len(valid_indices)} valid samples available (requested {num_samples}).")
    indices = random.sample(valid_indices, min(num_samples, len(valid_indices)))
    fig = plt.figure(figsize=(12, 4 * num_samples))
    if modelname:
        fig.suptitle(modelname, fontsize=13)
    gs = gridspec.GridSpec(num_samples, 4, width_ratios=[1, 1, 1, 0.25], wspace=0.05, hspace=0.1)

    global_cmap_colors = [code_to_color[index_to_code[i]] for i in range(num_classes)]
    global_cmap = ListedColormap(global_cmap_colors + [MASK_COLOR])
    global_norm = BoundaryNorm(range(num_classes + 2), global_cmap.N)

    all_present_indices = set()
    outputs_all = []
    for idx in indices:
        s1, s2, lbl = dataset[idx]
        with torch.no_grad():
            outputs = model(s1.unsqueeze(0).to(device), s2.unsqueeze(0).to(device))
            pred = outputs.argmax(dim=1).squeeze(0).cpu()
        outputs_all.append((s2, lbl, pred))
        all_present_indices.update(np.unique(lbl.cpu().numpy()))
        all_present_indices.update(np.unique(pred.numpy()))

    present_indices = sorted(i for i in all_present_indices if i != IGNORE_INDEX)

    # PLot all samples (S2 RGB, GT, Prediction)
    for row, (s2, lbl, pred) in enumerate(outputs_all):
        s2_rgb = normalize_rgb_linear(s2.cpu().numpy())
        mapped_lbl = remap_for_global_cmap(lbl.cpu().numpy(), ignore_index=IGNORE_INDEX, num_classes=num_classes)
        mapped_pred = remap_for_global_cmap(pred.numpy(), ignore_index=IGNORE_INDEX, num_classes=num_classes)
        imgs = [s2_rgb, mapped_lbl, mapped_pred]
        titles = ["Sentinel-2 RGB", "Ground Truth", "Prediction"]
        for col, (img, title) in enumerate(zip(imgs, titles)):
            ax = plt.subplot(gs[row, col])
            if col == 0:
                ax.imshow(img)
            else:
                ax.imshow(img, cmap=global_cmap, norm=global_norm)
            ax.set_title(title)
            ax.axis('off')

    # Build legend only for present classes (with global colors)
    legend_ax = plt.subplot(gs[:, 3])
    legend_ax.axis('off')
    patches = [
        Patch(facecolor=code_to_color[index_to_code[i]],
              label=f"{code_to_class[index_to_code[i]]} ({index_to_code[i]})")
        for i in present_indices
    ]

    if IGNORE_INDEX in all_present_indices:
        patches.append(Patch(facecolor=MASK_COLOR, label="Ignored"))
    legend_ax.legend(handles=patches, loc='center left', frameon=False, title="Classes")

    if save_path:
        filename = f"{modelname}_sample_collage.png" if modelname else "sample_collage.png"
        os.makedirs(save_path, exist_ok=True)
        fig.savefig(os.path.join(save_path, filename), bbox_inches='tight', dpi=500)
        filename_svg = f"{modelname}_sample_collage.svg" if modelname else "sample_collage.svg"
        fig.savefig(os.path.join(save_path, filename_svg), bbox_inches='tight')
    if visualize_outputs:
        plt.show()
    plt.close()

# Visualize k best and worst samples by IoU
def visualize_best_worst_cases(
    model, dataset, device,
    k=3, modelname='', visualize_outputs=False, save_path=None
):
    """
    Visualizes the best and worst k cases in the dataset according to mean IoU
    """
    model.eval()
    num_classes = len(index_to_code)
    valid_indices = [
        i for i in range(len(dataset))
        if IGNORE_INDEX not in dataset[i][2].cpu().numpy()
    ]
    if len(valid_indices) == 0:
        print("No valid samples without ignored pixels found in dataset.")
        return

    scores = []
    for idx in valid_indices:
        s1, s2, lbl = dataset[idx]
        with torch.no_grad():
            preds = model(s1.unsqueeze(0).to(device), s2.unsqueeze(0).to(device))
            preds = preds.argmax(dim=1).squeeze(0).cpu().numpy()
        truth = lbl.numpy()
        classes = np.unique(truth)
        ious = []
        for c in classes:
            inter = np.logical_and(preds == c, truth == c).sum()
            union = np.logical_or(preds == c, truth == c).sum()
            if union > 0:
                ious.append(inter / union)
        mean_iou = float(np.mean(ious)) if ious else 0.0
        scores.append((idx, mean_iou))

    sorted_scores = sorted(scores, key=lambda x: x[1], reverse=True)
    best = sorted_scores[:k]
    worst = sorted_scores[-k:]

    base_folder = save_path or '.'
    os.makedirs(base_folder, exist_ok=True)

    def plot_case(idx, score, label):
        s1, s2, lbl = dataset[idx]
        with torch.no_grad():
            pred = model(
                s1.unsqueeze(0).to(device),
                s2.unsqueeze(0).to(device)
            ).argmax(dim=1).squeeze(0).cpu()
        name = f"{modelname}_{label}{score:.3f}_idx{idx}" if modelname else f"{label}{score:.3f}_idx{idx}"
        visualize_sample(
            s1.cpu(), s2.cpu(), lbl, pred,
            modelname=name,
            sample_idx=idx,
            visualize_outputs=visualize_outputs,
            save_path=base_folder
        )

    for rank, (idx, score) in enumerate(best, start=1):
        plot_case(idx, score, f"best{rank}_")
    for rank, (idx, score) in enumerate(worst, start=1):
        plot_case(idx, score, f"worst{rank}_")

# Visualize good cases with diverse class counts
def visualize_good_cases_diverse_classcount(
    model, dataset, device,
    max_cases_per_n=4,    # cases per class
    min_classes=2,        
    modelname='', visualize_outputs=False, save_path=None
):

    model.eval()
    IGNORE_INDEX = 255
    num_classes = len(index_to_code)

    # Count unique classes and mIoU for each tile
    tile_infos = []  # (idx, n_classes, mean_iou, classes)
    for idx in range(len(dataset)):
        s1, s2, lbl = dataset[idx]
        gt = lbl.cpu().numpy()
        unique_classes = set(gt.flatten())
        unique_classes.discard(IGNORE_INDEX)
        n_unique = len(unique_classes)
        if n_unique < min_classes:
            continue
        with torch.no_grad():
            pred = model(
                s1.unsqueeze(0).to(device),
                s2.unsqueeze(0).to(device)
            ).argmax(dim=1).squeeze(0).cpu().numpy()
        ious = []
        for c in unique_classes:
            inter = np.logical_and(pred == c, gt == c).sum()
            union = np.logical_or(pred == c, gt == c).sum()
            if union > 0:
                ious.append(inter / union)
        mean_iou = float(np.mean(ious)) if ious else 0.0
        tile_infos.append((idx, n_unique, mean_iou, unique_classes))

    if not tile_infos:
        print(f"No tiles with at least {min_classes} classes found.")
        return
 
    present_classcounts = sorted(set([info[1] for info in tile_infos]))
    print(f"Found tiles with these class counts: {present_classcounts}")

    base_folder = save_path or '.'
    os.makedirs(base_folder, exist_ok=True)

    for n_classes in present_classcounts:
        matching_tiles = [info for info in tile_infos if info[1] == n_classes]
        if not matching_tiles:
            continue
        
        best_tiles = sorted(matching_tiles, key=lambda x: x[2], reverse=True)[:max_cases_per_n]
        for rank, (idx, _, mean_iou, classes) in enumerate(best_tiles, start=1):
            s1, s2, lbl = dataset[idx]
            with torch.no_grad():
                pred = model(
                    s1.unsqueeze(0).to(device),
                    s2.unsqueeze(0).to(device)
                ).argmax(dim=1).squeeze(0).cpu()
            name = (
                f"{modelname}_goodcase_{n_classes}cl_rank{rank}_iou{mean_iou:.3f}_idx{idx}"
                if modelname else f"goodcase_{n_classes}cl_rank{rank}_iou{mean_iou:.3f}_idx{idx}"
            )
            visualize_sample(
                s1.cpu(), s2.cpu(), lbl, pred,
                modelname=name,
                sample_idx=idx,
                visualize_outputs=visualize_outputs,
                save_path=base_folder
            )
        print(f"Visualized {len(best_tiles)} good cases with {n_classes} classes (best mean IoU).")


# Visualize S1, S2, and label for a single sample
def visualize_input_and_label(
    s1, s2, label,
    modelname='', sample_idx=None,
    visualize_outputs=False, save_path=None
):
    """
    Visualizes input Sentinel-1, Sentinel-2, and ground-truth label
    """
    num_classes = len(index_to_code)
    IGNORE_INDEX = 255
    MASK_COLOR = "#bbbbbb"

    fig = plt.figure(figsize=(12, 4))

    title_parts = []
    if modelname:
        title_parts.append(modelname)
    if sample_idx is not None:
        title_parts.append(f"Sample {sample_idx}")
    if title_parts:
        fig.suptitle(" — ".join(title_parts), fontsize=13)

    gs = gridspec.GridSpec(1, 4, width_ratios=[1, 1, 1, 0.25], wspace=0.05)

    # Sentinel-1 normalization (to [0,1])
    s1_img = s1[0].cpu().numpy() * 0.229 + 0.485
    s1_img = np.clip(s1_img, -25.0, 1.0)
    s1_img = (s1_img - (-25.0)) / (1.0 - (-25.0))

    s2_rgb = normalize_rgb_linear(s2[[2, 1, 0]].cpu().numpy())
    label_np = label.cpu().numpy()
    mapped_label = remap_for_global_cmap(label_np, ignore_index=IGNORE_INDEX, num_classes=num_classes)

    present_indices = sorted([i for i in np.unique(label_np) if i != IGNORE_INDEX])
    if len(present_indices) == 0:
        print("Warning: No present classes found in this sample.")
        return
    if len(present_indices) == 1:
        present_indices = present_indices * 2  # for legend/cmap

    # Build legend
    legend_labels = [
        f"{get_classname_from_index(idx)} ({index_to_code[idx]})"
        for idx in present_indices
    ]
    legend_colors = [
        get_color_from_index(idx)
        for idx in present_indices
    ]

    imgs = [s1_img, s2_rgb, mapped_label]
    titles = ["Sentinel-1 (Band 0)", "Sentinel-2 RGB", "Ground Truth"]

    for i, (img, title) in enumerate(zip(imgs, titles)):
        ax = plt.subplot(gs[i])
        ax.set_title(title, fontsize=11)
        if title == "Ground Truth":
            # Show label with global colormap/norm
            ax.imshow(img, cmap=global_cmap, norm=global_norm)
        elif img.ndim == 2:
            ax.imshow(img, cmap="gray")
        else:
            ax.imshow(img)
        ax.axis('off')

    # Legend 
    legend_ax = plt.subplot(gs[3])
    legend_ax.axis('off')
    from matplotlib.patches import Patch
    patches = [
        Patch(facecolor=color, label=label)
        for label, color in zip(legend_labels, legend_colors)
    ]
    if IGNORE_INDEX in np.unique(label_np):
        patches.append(Patch(facecolor=MASK_COLOR, label="Ignored"))
    legend_ax.legend(handles=patches, loc='center left', frameon=False, title="Classes")

    if save_path:
        filename = f"{modelname}_input_label_visualization.png" if modelname else "input_label_visualization.png"
        os.makedirs(save_path, exist_ok=True)
        fig.savefig(os.path.join(save_path, filename), bbox_inches='tight', dpi=500)
        filename_svg = f"{modelname}_input_label_visualization.svg" if modelname else "input_label_visualization.svg"
        fig.savefig(os.path.join(save_path, filename_svg), bbox_inches='tight')
    if visualize_outputs:
        plt.show()
    plt.close()

# Visualize uncertainty map alongside S2, label, prediction
def visualize_uncertainty_map(
    s2_tensor, label_tensor, softmax_map,
    modelname, save_path, sample_idx=0
):
    """
    Shows Sentinel-2 RGB, Ground Truth, Prediction and the uncertainty map.
    """
    IGNORE_INDEX = 255
    MASK_COLOR = "#bbbbbb"

    num_classes = len(index_to_code)
    s2_rgb = normalize_rgb_linear(s2_tensor.cpu().numpy())
    label = label_tensor.cpu().numpy()
    pred = np.argmax(softmax_map, axis=0)
    uncertainty = np.std(softmax_map, axis=0)

    mapped_label = remap_for_global_cmap(label, ignore_index=IGNORE_INDEX, num_classes=num_classes)
    mapped_pred = remap_for_global_cmap(pred, ignore_index=IGNORE_INDEX, num_classes=num_classes)

    label_present = set(np.unique(label))
    pred_present = set(np.unique(pred))
    present_indices = sorted((label_present | pred_present) - {IGNORE_INDEX})

    global_cmap = ListedColormap([code_to_color[index_to_code[i]] for i in range(num_classes)] + [MASK_COLOR])
    global_norm = BoundaryNorm(range(num_classes + 1), global_cmap.N)

    fig, axes = plt.subplots(1, 4, figsize=(16, 5))
    fig.subplots_adjust(wspace=0.1, bottom=0.18, top=0.9)

    # Sentinel-2 RGB
    axes[0].imshow(s2_rgb)
    axes[0].set_title("Sentinel-2 RGB", fontsize=11)
    axes[0].axis("off")

    # Ground Truth (with global cmap/norm)
    axes[1].imshow(mapped_label, cmap=global_cmap, norm=global_norm)
    axes[1].set_title("Ground Truth", fontsize=11)
    axes[1].axis("off")

    # Prediction (with global cmap/norm)
    axes[2].imshow(mapped_pred, cmap=global_cmap, norm=global_norm)
    axes[2].set_title("Prediction", fontsize=11)
    axes[2].axis("off")

    # Legend 
    from matplotlib.patches import Patch
    legend_patches = [
        Patch(facecolor=code_to_color[index_to_code[i]],
              label=f"{code_to_class[index_to_code[i]]} ({index_to_code[i]})")
        for i in present_indices
    ]
    if IGNORE_INDEX in np.unique(label) or IGNORE_INDEX in np.unique(pred):
        legend_patches.append(Patch(facecolor=MASK_COLOR, label="Ignored"))
    axes[2].legend(
        handles=legend_patches,
        loc='lower center',
        bbox_to_anchor=(0.5, -0.34),
        ncol=3, fontsize=7, frameon=False, title="Classes"
    )

    # Uncertainty map
    im = axes[3].imshow(uncertainty, cmap="inferno")
    axes[3].set_title("Uncertainty (Std)", fontsize=11)
    axes[3].axis("off")
    cbar = fig.colorbar(im, ax=axes[3], shrink=0.8, fraction=0.046, pad=0.04)
    cbar.set_label("Softmax Std (Uncertainty)", fontsize=10)

    fname = f"uncertainty_map_{modelname}_sample{sample_idx}.png"
    os.makedirs(save_path, exist_ok=True)
    fig.savefig(os.path.join(save_path, fname), bbox_inches="tight", dpi=500)

    fname_svg = f"uncertainty_map_{modelname}_sample{sample_idx}.svg"
    os.makedirs(save_path, exist_ok=True)
    fig.savefig(os.path.join(save_path, fname_svg), bbox_inches="tight")
    plt.close(fig)
    print(f"Uncertainty map saved to: {os.path.join(save_path, fname)}")


# Visualize error map for one sample
def visualize_error_map(
    gt, pred, s2_rgb,
    code_to_color, code_to_class, index_to_code,
    present_indices, modelname, save_path, sample_idx=0
):
    """
    Shows Sentinel-2 RGB | Ground Truth | Error Map | Prediction.
    """
    IGNORE_INDEX = 255
    MASK_COLOR = "#bbbbbb"
    num_classes = len(index_to_code)

    gt = np.asarray(gt)
    pred = np.asarray(pred)

    mapped_gt = remap_for_global_cmap(gt, ignore_index=IGNORE_INDEX, num_classes=num_classes)
    mapped_pred = remap_for_global_cmap(pred, ignore_index=IGNORE_INDEX, num_classes=num_classes)

    # Error mask
    mask = (gt == IGNORE_INDEX) | (pred == IGNORE_INDEX)
    error = (pred != gt) & ~mask
    error_map = np.zeros(gt.shape + (3,), dtype=np.uint8)
    error_map[~error & ~mask] = [180, 180, 180]  # correct
    error_map[error] = [255, 70, 70]             # error
    error_map[mask] = [187, 187, 187]            # mask

    fig, axes = plt.subplots(1, 4, figsize=(17, 6))
    fig.subplots_adjust(bottom=0.22, top=0.85)

    present_indices = [i for i in sorted(set(present_indices)) if i != IGNORE_INDEX]
    if len(present_indices) == 0:
        print("Warning: No present classes in this sample, skipping error map.")
        plt.close(fig)
        return
    if len(present_indices) == 1:
        present_indices = present_indices * 2

    # Sentinel-2 RGB
    axes[0].imshow(s2_rgb)
    axes[0].set_title("Sentinel-2 RGB", fontsize=12)
    axes[0].axis("off")

    # Ground Truth (global cmap/norm)
    axes[1].imshow(mapped_gt, cmap=global_cmap, norm=global_norm)
    axes[1].set_title("Ground Truth", fontsize=12)
    axes[1].axis("off")

    # Error map
    axes[2].imshow(error_map)
    axes[2].set_title("Error Map", fontsize=12)
    axes[2].axis("off")

    # Prediction (global cmap/norm)
    axes[3].imshow(mapped_pred, cmap=global_cmap, norm=global_norm)
    axes[3].set_title("Prediction", fontsize=12)
    axes[3].axis("off")

    fig.suptitle(f"Error Map — {modelname} Sample {sample_idx}", fontsize=14, y=0.93, wrap=True)

    # Legend for classes 
    import matplotlib.patches as mpatches
    legend_patches = [
        mpatches.Patch(
            facecolor=code_to_color[index_to_code[i]],
            label=f"{code_to_class[index_to_code[i]]} ({index_to_code[i]})"
        )
        for i in present_indices
    ]
    if IGNORE_INDEX in np.unique(gt) or IGNORE_INDEX in np.unique(pred):
        legend_patches.append(mpatches.Patch(facecolor=MASK_COLOR, label="Ignored"))

    # Error legend 
    error_patches = [
        mpatches.Patch(facecolor="#B4B4B4", label="Correct (GT=Pred)"),
        mpatches.Patch(facecolor="#FF4646", label="Error (GT≠Pred)")
    ]

    # Class legend 
    fig.subplots_adjust(right=0.82)
    class_legend_ax = fig.add_axes([0.9, 0.32, 0.06, 0.35]) # type: ignore
    class_legend_ax.axis("off")
    class_legend_ax.legend(
        handles=legend_patches, loc="center", frameon=False, fontsize=6, title="Classes"
    )
    # Error legend 
    error_legend = axes[2].legend(
        handles=error_patches, loc='upper center', bbox_to_anchor=(0.5, -0.24),
        ncol=2, fontsize=10
    )
    axes[2].add_artist(error_legend)

    if save_path:
        fname = f"error_map_{modelname}_sample{sample_idx}.png"
        os.makedirs(save_path, exist_ok=True)
        fig.savefig(os.path.join(save_path, fname), bbox_inches="tight", dpi=500)
        fname_svg = f"error_map_{modelname}_sample{sample_idx}.svg"
        os.makedirs(save_path, exist_ok=True)
        fig.savefig(os.path.join(save_path, fname_svg), bbox_inches="tight")
    plt.close(fig)

# Create all visualizations for a run 
def create_visualizations(
    model,
    train_set, val_set, test_set,
    full_train_scores, full_val_scores, full_test_scores,
    code_to_color, code_to_class, used_class_ids, visual_class_names,
    index_to_code,
    modelname, save_path, run_id,
    k=3,
    visualize_outputs=False
):
    """
    For each split (train, val, test), produces k samples each of:
    - visualize_sample (single prediction)
    - visualize_sample_collage (collage of 10 samples)
    - visualize_error_map
    - visualize_uncertainty_map
    - visualize_input_and_label
    - best/worst cases (top k and bottom k by mean IoU)
    All with global colormap and consistent legend handling.
    """
    IGNORE_INDEX = 255
    figures_dir = os.path.join(save_path, "figures")
    os.makedirs(figures_dir, exist_ok=True)

    splits = [
        ("trainset", train_set, full_train_scores),
        ("valset",   val_set,   full_val_scores),
        ("testset",  test_set,  full_test_scores)
    ]

    # Get k valid, random, non-overlapping indices 
    def get_valid_indices(dataset, k):
        valid_indices = [
            i for i in range(len(dataset))
            if IGNORE_INDEX not in dataset[i][2].cpu().numpy()
        ]
        if len(valid_indices) == 0:
            return []
        if len(valid_indices) < k:
            print(f"Warning: Only {len(valid_indices)} valid samples, less than k={k}.")
            return valid_indices
        return random.sample(valid_indices, k)
    
    def get_label_support(ds):
        return torch.cat([sample[2].flatten() for sample in ds], dim=0)
    
    for split, dataset, scores in splits:
        print(f"- Visualizing: {split} -")
        indices = get_valid_indices(dataset, k)
        if not indices:
            print(f"No valid samples for {split}. Skipping.")
            continue

        # 1. visualize_sample (single predictions)
        for idx in indices:
            s1, s2, lbl = dataset[idx]
            with torch.no_grad():
                logits = model(s1.unsqueeze(0).to(next(model.parameters()).device),
                               s2.unsqueeze(0).to(next(model.parameters()).device))
                pred = logits.argmax(dim=1).squeeze(0).cpu()
            visualize_sample(
                s1=s1.cpu(), s2=s2.cpu(), label=lbl, prediction=pred,
                modelname=f"{modelname}_{split}_sample_{idx}",
                sample_idx=idx,
                visualize_outputs=visualize_outputs,
                save_path=figures_dir
            )

        # 2a. visualize_sample_collage (collage of k tiles, same indices)
        temp_dataset = [dataset[idx] for idx in indices]
        visualize_sample_collage(
            model=model,
            dataset=temp_dataset,
            device=next(model.parameters()).device,
            num_samples=k,
            modelname=f"{modelname}_{split}_collage_{k}_samples",
            visualize_outputs=visualize_outputs,
            save_path=figures_dir
        )
        # 2b. visualize_sample_collage (collage of 10 random tiles)
        num_big_collages = 20
        samples_per_collage = 10

        # Collect all valid indices (exclude current 'indices')
        all_valid_indices = [
            i for i in range(len(dataset))
            if IGNORE_INDEX not in dataset[i][2].cpu().numpy() and i not in indices
        ]
        if len(all_valid_indices) < samples_per_collage:
            print(f"Warning: Not enough remaining samples for additional 10-sample collages in {split}.")
        else:
            used_for_big_collages = set()
            for collage_idx in range(num_big_collages):
                # Get random indices, ensure no overlap between collages if possible
                remaining = list(set(all_valid_indices) - used_for_big_collages)
                if len(remaining) < samples_per_collage:
                    # If not enough left, sample from all_valid_indices (may have overlap)
                    collage_indices = random.sample(all_valid_indices, samples_per_collage)
                else:
                    collage_indices = random.sample(remaining, samples_per_collage)
                    used_for_big_collages.update(collage_indices)
                collage_dataset = [dataset[i] for i in collage_indices]
                visualize_sample_collage(
                    model=model,
                    dataset=collage_dataset,
                    device=next(model.parameters()).device,
                    num_samples=samples_per_collage,
                    modelname=f"{modelname}_{split}_bigcollage_{collage_idx+1}_of_{num_big_collages}",
                    visualize_outputs=visualize_outputs,
                    save_path=figures_dir
                )

        # 3. visualize_error_map (one per sample)
        for idx in indices:
            s1, s2, lbl = dataset[idx]
            with torch.no_grad():
                logits = model(s1.unsqueeze(0).to(next(model.parameters()).device),
                               s2.unsqueeze(0).to(next(model.parameters()).device))
                pred = logits.argmax(dim=1).squeeze(0).cpu()
            s2_rgb = normalize_rgb_linear(s2.cpu().numpy())
            visualize_error_map(
                gt=lbl.cpu().numpy(),
                pred=pred.cpu().numpy(),
                s2_rgb=s2_rgb,
                code_to_color=code_to_color,
                code_to_class=code_to_class,
                index_to_code=index_to_code,
                present_indices=sorted(set(np.unique(lbl.cpu().numpy())) | set(np.unique(pred.cpu().numpy()))),
                modelname=f"{modelname}_{split}_error_{idx}",
                save_path=figures_dir,
                sample_idx=idx
            )

        # 4. visualize_uncertainty_map (per sample)
        for idx in indices:
            s1, s2, lbl = dataset[idx]
            with torch.no_grad():
                logits = model(s1.unsqueeze(0).to(next(model.parameters()).device),
                               s2.unsqueeze(0).to(next(model.parameters()).device))
                softmax_map = torch.nn.functional.softmax(logits, dim=1).squeeze(0).cpu().numpy()
            visualize_uncertainty_map(
                s2_tensor=s2,
                label_tensor=lbl,
                softmax_map=softmax_map,
                modelname=f"{modelname}_{split}_uncertainty_{idx}",
                save_path=figures_dir,
                sample_idx=idx
            )

        # 5. visualize_input_and_label (per sample)
        for idx in indices:
            s1, s2, lbl = dataset[idx]
            visualize_input_and_label(
                s1=s1, s2=s2, label=lbl,
                modelname=f"{modelname}_{split}_inputlabel_{idx}",
                sample_idx=idx,
                visualize_outputs=visualize_outputs,
                save_path=figures_dir
            )

        # 6a. Best/worst k cases (by mean IoU)
        visualize_best_worst_cases(
            model=model,
            dataset=dataset,
            device=next(model.parameters()).device,
            k=k,
            modelname=f"{modelname}_{split}_bestworst",
            visualize_outputs=visualize_outputs,
            save_path=figures_dir
        )
        
        # 6b. Good cases with diverse class counts
        visualize_good_cases_diverse_classcount(
            model=model,
            dataset=test_set,
            device=next(model.parameters()).device,
            max_cases_per_n=5,            
            min_classes=2,               
            modelname=f"{modelname}_{split}_diversegood",
            save_path=figures_dir
        )

        # 7. Confusion matrix, metrics, class distribution per split
        save_confusion_matrix(
            conf_matrix=scores["confusion_matrix"],
            class_names=visual_class_names,
            present_indices=scores.get("present_classes"),
            modelname=f"{modelname}",
            split=split,
            save_path=figures_dir,
            visualize_outputs=visualize_outputs
        )
        
        plot_per_class_metrics(
            iou_dict=scores.get("iou_per_class", {}),
            precision_dict=scores.get("precision_per_class", {}),
            recall_dict=scores.get("recall_per_class", {}),
            f1_dict=scores.get("f1_per_class", {}),
            code_to_class=code_to_class,
            index_to_code=index_to_code,
            present_indices=scores.get("present_classes", []),
            modelname=f"{modelname} {split.capitalize()}",
            save_path=figures_dir,
            visualize_outputs=visualize_outputs
        )

        gt_labels = get_label_support(dataset)
        plot_class_distribution(
            label_tensor_or_array=gt_labels,
            code_to_class=code_to_class,
            code_to_color=code_to_color,
            index_to_code=index_to_code,
            modelname=f"{modelname} {split.capitalize()}",
            save_path=figures_dir,
            visualize_outputs=visualize_outputs
        )

    # Plot per set and global class distribution
    all_labels = torch.cat([
        get_label_support(train_set),
        get_label_support(val_set),
        get_label_support(test_set)
    ], dim=0)

    plot_class_distribution(
        label_tensor_or_array=all_labels,
        code_to_class=code_to_class,
        code_to_color=code_to_color,
        index_to_code=index_to_code,
        modelname=f"{modelname}_FULL_DATASET",
        save_path=figures_dir,
        visualize_outputs=visualize_outputs
    )

    print(f"All visualizations saved in: {figures_dir}")

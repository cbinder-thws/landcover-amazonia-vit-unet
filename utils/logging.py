# utils/logging.py

import csv
import shutil
import os
import pandas as pd
from data.reference_info import format_metric_per_class

# Flatten config dictionaries for logging
def flatten_config(d, parent_key='', sep='.'):
    items = []
    for k in sorted(d.keys()):
        new_key = f"{parent_key}{sep}{k}" if parent_key else k
        if isinstance(d[k], dict):
            items.extend(flatten_config(d[k], new_key, sep=sep).items())
        else:
            items.append((new_key, d[k]))
    return dict(items)

# Save config.yaml for experiment reproducibility
def save_config_file(config_path, save_path):
    os.makedirs(save_path, exist_ok=True)
    shutil.copy2(config_path, os.path.join(save_path, "config.yaml"))


# Save all essential metrics for each epoch to CSV
def save_metrics_per_epoch(
    save_path,
    train_losses,
    val_losses,
    train_scores_list,
    val_scores_list,
    code_to_class,
    index_to_code,
    lr_per_epoch=None,
    loss_nan_inf_per_epoch=None,
    pred_collapse_per_epoch=None
):
    def get_metric_or_empty(scores, key):
        return scores.get(key, []) if scores is not None else []

    epochs = range(1, len(train_losses) + 1)
    records = []
    for i, (tr_loss, val_loss, tr_scores, val_scores) in enumerate(zip(train_losses, val_losses, train_scores_list, val_scores_list)):
        entry = {
            "epoch": i + 1,
            "train_loss": tr_loss,
            "val_loss": val_loss,
            "train_miou": tr_scores.get("miou", None),
            "val_miou": val_scores.get("miou", None),
            "train_f1_mean": tr_scores.get("f1_mean", None),
            "val_f1_mean": val_scores.get("f1_mean", None),
            "train_precision_mean": tr_scores.get("precision_mean", None),
            "val_precision_mean": val_scores.get("precision_mean", None),
            "train_recall_mean": tr_scores.get("recall_mean", None),
            "val_recall_mean": val_scores.get("recall_mean", None),
            
            # Per-class metrics as formatted strings
            "train_iou_per_class": format_metric_per_class(
                get_metric_or_empty(tr_scores, "iou_per_class"), "IoU", index_to_code, code_to_class
            ),
            "val_iou_per_class": format_metric_per_class(
                get_metric_or_empty(val_scores, "iou_per_class"), "IoU", index_to_code, code_to_class
            ),
            "train_precision_per_class": format_metric_per_class(
                get_metric_or_empty(tr_scores, "precision_per_class"), "Precision", index_to_code, code_to_class
            ),
            "val_precision_per_class": format_metric_per_class(
                get_metric_or_empty(val_scores, "precision_per_class"), "Precision", index_to_code, code_to_class
            ),
            "train_recall_per_class": format_metric_per_class(
                get_metric_or_empty(tr_scores, "recall_per_class"), "Recall", index_to_code, code_to_class
            ),
            "val_recall_per_class": format_metric_per_class(
                get_metric_or_empty(val_scores, "recall_per_class"), "Recall", index_to_code, code_to_class
            ),
            "train_f1_per_class": format_metric_per_class(
                get_metric_or_empty(tr_scores, "f1_per_class"), "F1", index_to_code, code_to_class
            ),
            "val_f1_per_class": format_metric_per_class(
                get_metric_or_empty(val_scores, "f1_per_class"), "F1", index_to_code, code_to_class
            ),
            "learning_rate": lr_per_epoch[i] if lr_per_epoch is not None else None,  
            "loss_nan_or_inf": loss_nan_inf_per_epoch[i] if loss_nan_inf_per_epoch is not None else None,  
            "pred_collapse": pred_collapse_per_epoch[i] if pred_collapse_per_epoch is not None else None,
        }
        
        records.append(entry)
    df = pd.DataFrame(records)
    df.to_csv(os.path.join(save_path, "metrics_per_epoch.csv"), index=False, sep=";")
    
# CSV log containing metadata and experiment results
def log_experiment(csv_path, values: dict, delimiter=","):
    file_exists = os.path.exists(csv_path)
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=values.keys(), delimiter=delimiter)
        if not file_exists:
            writer.writeheader()
        writer.writerow(values)
    print("Experiment logged to:", csv_path)
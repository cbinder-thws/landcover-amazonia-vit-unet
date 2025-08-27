# main.py
# Main entry point for the training and evaluation pipeline

import os
import yaml
from datetime import datetime
import argparse
import gc
import psutil
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision.models.vision_transformer import vit_b_16
from torch.optim.lr_scheduler import OneCycleLR, ReduceLROnPlateau
from torchmetrics.classification import (
    MulticlassJaccardIndex,  
    MulticlassPrecision,
    MulticlassRecall,
    MulticlassCohenKappa
)
import torch.backends.cudnn as cudnn

from data.reference_info import (
    num_classes,
    code_to_class,
    code_to_color,
    used_class_code,
    used_class_ids,
    visual_class_names,
    index_to_code,
    format_metric_per_class,
    included_codes
)
from data.dataset import prepare_datasets_and_splits, load_serialized_dataset
from data.normalization import save_normalization_params
from models.model_builder import (
    build_architecture_from_config,
    vit_freeze_layers,
    save_vit_encoder_weights,
    load_finetuned_vit
)
from models.vit_branch import PatchEmbedFromPretrained
from training.training import train_model, save_training_plots, eval_epoch
from utils.logging import log_experiment, flatten_config, save_config_file, save_metrics_per_epoch
from utils.loss import compute_class_weights, FocalLoss, DiceLoss, LovaszSoftmaxLoss
from utils.prediction import save_predictions_geotiff
from utils.system_utils import clear_memory, set_seed
from utils.visualization import create_visualizations


def main():
    # Argument parsing and config loading
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config.yaml")
    args = parser.parse_args()
    try:
        with open(args.config, "r") as f:
            config = yaml.safe_load(f)
    except FileNotFoundError:
        raise FileNotFoundError(f"Config file '{args.config}' not found. Please check the path.")
    except yaml.YAMLError as e:
        raise RuntimeError(f"Failed to parse YAML config '{args.config}': {e}")

    # Set random seed and clear memory
    clear_memory()
    set_seed()
    cudnn.benchmark = True

    # Extract config blocks
    data_cfg = config.get("data", {})
    train_cfg = config.get("training", {})
    mdl_cfg = config.get("model", {})
    eval_cfg =config.get("evaluation",{})
    modelname = train_cfg.get("modelname", "")
    scheduler_cfg = config.get("scheduler", {})
    epochs = train_cfg.get("epochs", 100)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")     
    base_output_dir = os.path.join(data_cfg.get("save_path", ""), "outputs")
    os.makedirs(base_output_dir, exist_ok=True)

    save_path = os.path.join(base_output_dir, f"run_{run_id}")
    os.makedirs(save_path, exist_ok=True)

    # Set DataLoader workers
    num_workers = train_cfg.get("num_workers", 8)
    print(f"Using {num_workers} DataLoader workers")

    # Dataset and DataLoader setup
    print("Loading datasets...")
    try:
        # Load serialized datasets
        ser_data_path = data_cfg.get("ser_data_path") 
        train_set = load_serialized_dataset(os.path.join(ser_data_path, "dataset_train.pt"), augment=data_cfg.get("data_augmentation"), oversample_rare=train_cfg.get("oversample_rare",True), oversample_factors=train_cfg.get("oversample_factors"),)
        val_set   = load_serialized_dataset(os.path.join(ser_data_path, "dataset_val.pt"), augment=False)
        test_set  = load_serialized_dataset(os.path.join(ser_data_path, "dataset_test.pt"), augment=False)
    except Exception as e_serialized:
        print(f"[INFO] Failed to load serialized datasets: {e_serialized}")
        print("[INFO] Falling back to standard dataset creation...")
        try:
            # Create datasets from scratch
            train_set, val_set, test_set = prepare_datasets_and_splits(config, save_path)
        except Exception as e_fallback:
            raise RuntimeError(
                f"Failed to load both serialized datasets and standard datasets.\n"
                f"Serialized error: {e_serialized}\n"
                f"Standard error: {e_fallback}"
            )

    loader_kwargs = {
        "batch_size": train_cfg.get("batch_size", 32),
        "num_workers": num_workers,
        "pin_memory": True,
    }
    if num_workers > 0:
        loader_kwargs.update({"persistent_workers": True, "prefetch_factor": 2})
        
    # Load data 
    train_loader = DataLoader(train_set, shuffle=True, **loader_kwargs)
    val_loader   = DataLoader(val_set,   shuffle=False, **loader_kwargs)
    test_loader  = DataLoader(test_set,  shuffle=False, **loader_kwargs)

    # Build model architecture and select device
    print("Building model architecture...")


    gpu_index = 1                   # GPU device: 0 or 1
    if torch.cuda.is_available():
        device = torch.device(f"cuda:{gpu_index}")
        torch.cuda.set_device(gpu_index)
    else:
        device = torch.device("cpu")
    print("Selected device:", device)


    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("CUDA available:", torch.cuda.is_available())
    print("Selected device:", device)
    if torch.cuda.is_available():
        print("Using GPU:", torch.cuda.get_device_name(torch.cuda.current_device()))
    
    try:
        vit = vit_b_16(weights="IMAGENET1K_V1")
        patch_embed = PatchEmbedFromPretrained(vit.conv_proj, in_channels=12)
        model = build_architecture_from_config(
            config, vit.encoder, patch_embed, vit.encoder.pos_embedding, vit.class_token
        )
    except Exception as e:
        raise RuntimeError(f"Model building failed: {e}")

    # Optionally load weights 
    if mdl_cfg.get("load_stored_weights", False):
        weight_path = config["model"].get("weight_path", "")
        if weight_path and os.path.exists(weight_path):
            try:
                model.load_state_dict(torch.load(weight_path, map_location=device)) # type: ignore
                print(f"Loaded weights from {weight_path}")
            except Exception as e:
                raise RuntimeError(f"Failed to load model weights from {weight_path}: {e}")
        else:
            print(f"Warning: Model weight path '{weight_path}' does not exist.")
    
    # Move model to device
    model.to(device) # type: ignore
    print("Model is on device:", next(model.parameters()).device) # type: ignore

    # Optionally load finetuned ViT weights
    if mdl_cfg.get("vit_use_finetuned_vitweights", False):
        load_finetuned_vit(model, config["model"]["weight_path"])
        
    # Optionally freeze ViT layers
    freeze_n = mdl_cfg.get("vit_freeze_layers", 0)
    if freeze_n > 0:
        vit_freeze_layers(model, freeze_n)

    # Metrics for training and validation
    train_metrics = {
        "miou":  MulticlassJaccardIndex(num_classes=num_classes, ignore_index=255).to(device),
        "prec":  MulticlassPrecision(num_classes=num_classes, average="macro", ignore_index=255).to(device),
        "rec":   MulticlassRecall(num_classes=num_classes, average="macro", ignore_index=255).to(device),
        "kappa": MulticlassCohenKappa(num_classes=num_classes, ignore_index=255).to(device),
    }
    val_metrics = {
        "miou":  MulticlassJaccardIndex(num_classes=num_classes, ignore_index=255).to(device),
        "prec":  MulticlassPrecision(num_classes=num_classes, average="macro", ignore_index=255).to(device),
        "rec":   MulticlassRecall(num_classes=num_classes, average="macro", ignore_index=255).to(device),
        "kappa": MulticlassCohenKappa(num_classes=num_classes, ignore_index=255).to(device),
    }
    
    # Compute class weights and rare classes    
    print("Setting up loss and optimizer...")
    raw_weights, present_classes, absent_classes = compute_class_weights(train_set, num_classes)
    oversampled_classcodes_factors = getattr(train_set, "get_classes_by_oversample_factor", lambda: [])()    
    print("→ Present classes in training:", [f"{c} ({code_to_class.get(index_to_code[c], '?')})" for c in sorted(present_classes)])
    print("→ Absent classes in training:", [f"{c} ({code_to_class.get(index_to_code[c], '?')})" for c in sorted(absent_classes)])
    
    class_weights = raw_weights.to(device)
    print("Class weights:", raw_weights.detach().cpu().numpy())

    # Loss function selection
    try:
        loss_type = train_cfg.get("loss", "crossentropy").lower()
        if loss_type == "crossentropy":
            loss_criterion = torch.nn.CrossEntropyLoss(weight=class_weights, ignore_index=255)
        elif loss_type == "focalloss":
            loss_criterion = FocalLoss(gamma=train_cfg.get("gamma", 2.0), alpha=class_weights, ignore_index=255)
        elif loss_type == "crossentropy+dice":
            ce = torch.nn.CrossEntropyLoss(weight=class_weights, ignore_index=255)
            dice = DiceLoss()
            loss_criterion = lambda logits, targets: ce(logits, targets) + 0.2*dice(logits, targets)
        elif loss_type == "crossentropy+lovasz":
            ignore_idx = train_cfg.get("ignore_index", None)
            if ignore_idx is not None:
                ce = torch.nn.CrossEntropyLoss(weight=class_weights, ignore_index=int(ignore_idx))
            else:
                ce = torch.nn.CrossEntropyLoss(weight=class_weights)
            lovasz = LovaszSoftmaxLoss(
                classes=train_cfg.get("lovasz_classes", "present"),
                per_image=train_cfg.get("lovasz_per_image", False),
                ignore_index=ignore_idx
            )
            scale = train_cfg.get("lovasz_scale", 0.2)
            loss_criterion = lambda logits, targets: ce(logits, targets) + scale * lovasz(logits, targets)
        else:
            raise ValueError(f"Unsupported loss type: {loss_type}")
        base_lr = float(scheduler_cfg.get("max_lr", 2e-5)) / float(scheduler_cfg.get("div_factor", 10))
        optimizer = optim.AdamW(model.parameters(), lr=base_lr, betas=(0.9, 0.999), weight_decay=0.01) 
    except Exception as e:
        raise RuntimeError(f"Loss or optimizer setup failed: {e}\nCheck your config for invalid settings.")

    # Setup learning rate scheduler
    total_steps = epochs * len(train_loader)
    scheduler = OneCycleLR(
        optimizer,
        max_lr=float(scheduler_cfg.get("max_lr", 2e-5)),
        total_steps=total_steps,
        pct_start=scheduler_cfg.get("pct_start", 0.1),
        div_factor=scheduler_cfg.get("div_factor", 10),
        final_div_factor=scheduler_cfg.get("final_div_factor", 30),
        anneal_strategy=scheduler_cfg.get("anneal_strategy", "cos"),
        )


    # Model training
    print("Starting training...")
    save_config_file(args.config, save_path)
    try:
        (model, train_losses, val_losses, train_scores_list, val_scores_list,
        training_duration, epochs_ran, best_epoch,
        lr_per_epoch, loss_nan_inf_per_epoch, pred_collapse_per_epoch) = train_model(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            criterion=loss_criterion,
            scheduler=scheduler,
            device=device,
            num_epochs=epochs,
            save_path=save_path,
            num_classes=num_classes,
            train_metrics=train_metrics,
            val_metrics=val_metrics,
            present_classes=present_classes,
            absent_classes=absent_classes
        ) 
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            raise RuntimeError("CUDA out of memory during training.")
        else:
            raise
    except Exception as e:
        raise RuntimeError(f"Unexpected error during training: {e}")

    print(f"Training completed in {training_duration/60:.2f} minutes over {epochs_ran} epochs")

    # Save model and training metrics
    save_metrics_per_epoch(
        save_path,
        train_losses, val_losses,
        train_scores_list, val_scores_list,
        code_to_class, index_to_code,
        lr_per_epoch, loss_nan_inf_per_epoch, pred_collapse_per_epoch
    )

    # Evaluate all metrics on best model for logging
    print("Evaluating all metrics on best_model...")
    model.load_state_dict(torch.load(os.path.join(save_path, "best_model.pth"), map_location=device))
    model.to(device)

    full_train_metrics = {name: metric.clone().to(device) for name, metric in train_metrics.items()}
    full_val_metrics   = {name: metric.clone().to(device) for name, metric in val_metrics.items()}
    full_test_metrics  = {name: metric.clone().to(device) for name, metric in train_metrics.items()}
    
    full_train_scores, _ = eval_epoch(model, train_loader, loss_criterion, full_train_metrics, num_classes, device, present_classes=present_classes, absent_classes=absent_classes)
    full_val_scores,   _ = eval_epoch(model, val_loader,   loss_criterion, full_val_metrics,   num_classes, device, present_classes=present_classes, absent_classes=absent_classes)
    full_test_scores,  _ = eval_epoch(model, test_loader,  loss_criterion, full_test_metrics,  num_classes, device, present_classes=present_classes, absent_classes=absent_classes)

    # Save training plots
    save_training_plots(
        save_path,
        train_losses, val_losses,
        train_scores_list, val_scores_list,
        modelname=modelname,
        visualize_outputs=eval_cfg.get("visualize_outputs", True)
    )

    # Optionally save ViT encoder weights
    if mdl_cfg.get("vit_freeze_before_fusion", False):
        save_vit_encoder_weights(model, save_path)
        
    # Create visualizations
    create_visualizations(
        model=model,
        train_set=train_set, val_set=val_set, test_set=test_set,
        full_train_scores=full_train_scores,
        full_val_scores=full_val_scores,
        full_test_scores=full_test_scores,
        code_to_color=code_to_color,
        code_to_class=code_to_class,
        used_class_ids=used_class_ids, 
        visual_class_names=visual_class_names,
        index_to_code=index_to_code,
        modelname=modelname,
        save_path=save_path,
        run_id=run_id,
        k=int(eval_cfg.get("visualize_k_samples", 10)),
        visualize_outputs=False
        )
    
    # Logging
    train_confmat = full_train_scores["confusion_matrix"]
    val_confmat   = full_val_scores["confusion_matrix"]
    test_confmat  = full_test_scores["confusion_matrix"]
    log_path = os.path.join(base_output_dir, "experiment_log.csv")
    flat_config = flatten_config(config)
    
    log_data = {
        "num_workers": num_workers,
        **flat_config,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "included_classes": included_codes,
        "training_duration_min": round(training_duration / 60, 2),
        "best_epoch": best_epoch,
        
        # Training set
        "train_loss":           full_train_scores["loss"],
        "train_accuracy":       full_train_scores.get("accuracy", None),
        "train_miou":           round(full_train_scores["miou"], 6),
        "train_iou_weighted":   round(full_train_scores.get("iou_weighted", 0), 6),
        "train_precision_mean":    round(full_train_scores.get("precision_mean", 0), 6),
        "train_precision_weighted": round(full_train_scores.get("precision_weighted", 0), 6),
        "train_recall_mean":       round(full_train_scores.get("recall_mean", 0), 6),
        "train_recall_weighted":    round(full_train_scores.get("recall_weighted", 0), 6),
        "train_f1_mean":           round(full_train_scores["f1_mean"], 6),
        "train_f1_weighted":        round(full_train_scores.get("f1_weighted", 0), 6),
        "train_kappa":              round(full_train_scores.get("kappa", 0), 6),
        "train_support_per_class": "; ".join(
            f"{code_to_class[index_to_code[c]]}: {int(train_confmat[c].sum())}" for c in range(num_classes) # type: ignore
        ),
        "train_iou_per_class": format_metric_per_class(
            full_train_scores["iou_per_class"], "IoU", index_to_code, code_to_class
        ),
        "train_precision_per_class": format_metric_per_class(
            full_train_scores.get("precision_per_class", {}), "Precision", index_to_code, code_to_class
        ),
        "train_recall_per_class": format_metric_per_class(
            full_train_scores.get("recall_per_class", {}), "Recall", index_to_code, code_to_class
        ),
        "train_f1_per_class": format_metric_per_class(
            full_train_scores["f1_per_class"], "F1", index_to_code, code_to_class
        ),
        "train_absent_classes": "\n".join(
            f"{code_to_class.get(index_to_code[c], f'Class {index_to_code[c]}')} (Class Code {index_to_code[c]}, Class ID {c});"
            for c in sorted(full_train_scores.get("absent_classes", [])) # type: ignore
        ),
        "train_present_classes": "\n".join(
            f"{code_to_class.get(index_to_code[c], f'Class {index_to_code[c]}')} (Class Code {index_to_code[c]}, Class ID {c});"
            for c in sorted(full_train_scores.get("present_classes", [])) # type: ignore
        ),
        "train_oversampled_classcodes_factors": oversampled_classcodes_factors,
        
        # Validation set
        "val_loss":             full_val_scores["loss"],
        "val_accuracy":         full_val_scores.get("accuracy", None),
        "val_miou":             round(full_val_scores["miou"], 6),
        "val_iou_weighted":     round(full_val_scores.get("iou_weighted", 0), 6),
        "val_precision_mean":      round(full_val_scores.get("precision_mean", 0), 6),
        "val_precision_weighted":   round(full_val_scores.get("precision_weighted", 0), 6),
        "val_recall_mean":         round(full_val_scores.get("recall_mean", 0), 6),
        "val_recall_weighted":      round(full_val_scores.get("recall_weighted", 0), 6),
        "val_f1_mean":             round(full_val_scores["f1_mean"], 6),
        "val_f1_weighted":          round(full_val_scores.get("f1_weighted", 0), 6),
        "val_kappa":                round(full_val_scores.get("kappa", 0), 6),
        "val_support_per_class": "; ".join(
            f"{code_to_class[index_to_code[c]]}: {int(val_confmat[c].sum())}" for c in range(num_classes) # type: ignore
        ),
        "val_iou_per_class": format_metric_per_class(
            full_val_scores["iou_per_class"], "IoU", index_to_code, code_to_class
        ),
        "val_precision_per_class": format_metric_per_class(
            full_val_scores.get("precision_per_class", {}), "Precision", index_to_code, code_to_class
        ),
        "val_recall_per_class": format_metric_per_class(
            full_val_scores.get("recall_per_class", {}), "Recall", index_to_code, code_to_class
        ),
        "val_f1_per_class": format_metric_per_class(
            full_val_scores["f1_per_class"], "F1", index_to_code, code_to_class
        ),
        "val_absent_classes": "\n".join(
            f"{code_to_class.get(index_to_code[c], f'Class {index_to_code[c]}')} (Class Code {index_to_code[c]}, Class ID {c});"
            for c in sorted(full_val_scores.get("absent_classes", [])) # type: ignore
        ),
        "val_present_classes": "\n".join(
            f"{code_to_class.get(index_to_code[c], f'Class {index_to_code[c]}')} (Class Code {index_to_code[c]}, Class ID {c});"
            for c in sorted(full_val_scores.get("present_classes", [])) # type: ignore
        ),
        
        # Test set
        "test_loss":            full_test_scores["loss"],
        "test_accuracy":        full_test_scores.get("accuracy", None),
        "test_miou":            round(full_test_scores["miou"], 6),
        "test_iou_weighted":    round(full_test_scores.get("iou_weighted", 0), 6),
        "test_precision_mean":     round(full_test_scores.get("precision_mean", 0), 6),
        "test_precision_weighted":  round(full_test_scores.get("precision_weighted", 0), 6),
        "test_recall_mean":        round(full_test_scores.get("recall_mean", 0), 6),
        "test_recall_weighted":     round(full_test_scores.get("recall_weighted", 0), 6),
        "test_f1_mean":            round(full_test_scores["f1_mean"], 6),
        "test_f1_weighted":         round(full_test_scores.get("f1_weighted", 0), 6),
        "test_kappa":               round(full_test_scores.get("kappa", 0), 6),
        "test_support_per_class": "; ".join(
            f"{code_to_class[index_to_code[c]]}: {int(test_confmat[c].sum())}" for c in range(num_classes) # type: ignore
        ),
        "test_iou_per_class": format_metric_per_class(
            full_test_scores["iou_per_class"], "IoU", index_to_code, code_to_class
        ),
        "test_precision_per_class": format_metric_per_class(
            full_test_scores.get("precision_per_class", {}), "Precision", index_to_code, code_to_class
        ),
        "test_recall_per_class": format_metric_per_class(
            full_test_scores.get("recall_per_class", {}), "Recall", index_to_code, code_to_class
        ),
        "test_f1_per_class": format_metric_per_class(
            full_test_scores["f1_per_class"], "F1", index_to_code, code_to_class
        ),
        "test_absent_classes": "\n".join(
            f"{code_to_class.get(index_to_code[c], f'Class {index_to_code[c]}')} (Class Code {index_to_code[c]}, Class ID {c});"
            for c in sorted(full_test_scores.get("absent_classes", [])) # type: ignore
        ),
        "test_present_classes": "\n".join(
            f"{code_to_class.get(index_to_code[c], f'Class {index_to_code[c]}')} (Class Code {index_to_code[c]}, Class ID {c});"
            for c in sorted(full_test_scores.get("present_classes", [])) # type: ignore
        ),
    }
    try:
        log_experiment(log_path, log_data, delimiter=";")
    except Exception as e:
        print(f"Warning: Experiment logging failed: {e}")

    # Optionally save predictions as GeoTIFF (requires "label_dir" path in config)
    if config.get("evaluation", {}).get("save_predictions", False):
        save_predictions_geotiff(
            model=model,
            dataset=test_set,
            device=device,
            save_base_dir=save_path,
            split="test",
            tile_lbl_folder=data_cfg.get("label_dir"),   
            code_to_class=code_to_class,
            index_to_code=index_to_code,
            softmax=True
        )
    clear_memory()
    gc.collect()
    torch.cuda.empty_cache()

# Main entry point for the training and evaluation pipeline
if __name__ == "__main__":
    import torch.multiprocessing as mp
    import sys
    mp.freeze_support()
    main()

# training/training.py

import time
import copy
import torch
import os
from tqdm import tqdm
import torch.nn.functional as F
import gc
from torch.optim.lr_scheduler import OneCycleLR

from torch import Tensor
import numpy as np
from matplotlib import rcParams
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

import torch.nn.utils
import warnings


# Plot parameters 
rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Computer Modern', 'DejaVu Serif', 'Times New Roman'],
    'font.size': 11,
    'axes.titlesize': 12,
    'axes.labelsize': 11,
    'legend.fontsize': 10,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'figure.dpi': 500,
    'savefig.dpi': 500,
    'text.usetex': False
})

# Metrics to retain for logging and plotting
ESSENTIAL_KEYS = [
    "loss",
    "accuracy",
    "miou",
    "f1_mean",
    "iou_per_class",
    "f1_per_class",
    "precision_mean",
    "precision_weighted",
    "recall_mean",
    "recall_weighted",
    "precision_per_class",
    "recall_per_class"
]

# Only essential metrics for output/logging
def filter_metrics(metrics_dict):
    return {k: v for k, v in metrics_dict.items() if k in ESSENTIAL_KEYS}

# Early stopping logic for model training
class EarlyStopping:
    def __init__(self, es_patience=10, min_delta=1e-4, mode="max", es_warmup=15):
        self.es_patience = es_patience
        self.min_delta = min_delta
        self.mode = mode
        self.es_warmup = es_warmup
        self.best_score = None
        self.num_bad = 0
        self.should_stop = False

    def step(self, epoch, current_score):
        if self.best_score is None:
            self.best_score = current_score
            self.num_bad = 0
            return False

        improved = False

        if self.mode == "min":
            improved = (self.best_score - current_score) > self.min_delta
        elif self.mode == "max":
            improved = (current_score - self.best_score) > self.min_delta

        if improved:
            self.best_score = current_score
            self.num_bad = 0
        else:
            self.num_bad += 1
            if epoch >= self.es_warmup and self.num_bad >= self.es_patience:
                self.should_stop = True

        return improved if epoch >= self.es_warmup else False

# Evaluation loop for one epoch
def run_eval_epoch(model, loader, criterion, metrics_dict, num_classes, device):
    """
    Evaluation loop for training, validation, or test set.
    Returns (confusion_matrix, avg_loss, all_preds, all_labels).
    """
    confmat = torch.zeros((num_classes, num_classes), dtype=torch.int64, device=device)
    total_loss = 0.0
    num_batches = 0

    all_preds, all_labels = [], []

    for m in metrics_dict.values():
        m.reset()

    model.eval()
    with torch.inference_mode():
        for s1, s2, labels in loader:
            s1 = s1.to(device, non_blocking=True)
            s2 = s2.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            outputs = model(s1, s2)            
            loss = criterion(outputs, labels)

            total_loss += loss.item()
            num_batches += 1

            preds = outputs.argmax(dim=1)
            all_preds.append(preds.cpu())
            all_labels.append(labels.cpu())
            for m in metrics_dict.values():
                m.update(preds, labels)
            IGNORE_INDEX = 255
            mask = (labels != IGNORE_INDEX)
            if mask.any():
                valid_preds = preds[mask]
                valid_labels = labels[mask]
                idx = valid_labels.view(-1) * num_classes + valid_preds.view(-1)
                batch_conf = torch.bincount(idx, minlength=num_classes ** 2).reshape(num_classes, num_classes)
                confmat += batch_conf
    
    if not isinstance(all_preds, (list, tuple)):
        all_preds = [all_preds]
    if not isinstance(all_labels, (list, tuple)):
        all_labels = [all_labels]

    if num_batches > 0:
        avg_loss = total_loss / num_batches
    else:
        avg_loss = float('nan') 

    return confmat, avg_loss, all_preds, all_labels

# Compute all classification metrics from confusion matrix and predictions
def compute_classification_metrics(confmat, metrics_dict, all_preds, all_labels, present_classes=None, absent_classes=None, augmented_rare_classes=None, loss=None, ignore_index=255):
    """
    Compute classification metrics from confusion matrix and prediction/label arrays.
    Returns a dictionary of all metrics.
    """
    def safe_cat_or_concat(lst):
        if not lst:
            return None
        if isinstance(lst[0], torch.Tensor):
            return torch.cat(lst)
        else:
            return np.concatenate(lst)
        
    # Ensure present_classes is a list of ints or empty list
    if present_classes is None:
        present_classes = []
    elif isinstance(present_classes, torch.Tensor):
        present_classes = present_classes.cpu().tolist()
    elif isinstance(present_classes, np.ndarray):
        present_classes = present_classes.tolist()

    if all_preds is None or all_labels is None: 
        metrics = {name: float('nan') for name in metrics_dict} 
        metrics["loss"] = float('nan') if loss is None else loss 
        metrics["confusion_matrix"] = confmat.cpu().numpy() 
        return metrics 

    if isinstance(all_preds, list):
        if len(all_preds) == 0:
            metrics = {name: float('nan') for name in metrics_dict}
            metrics["loss"] = float('nan') if loss is None else loss
            metrics["confusion_matrix"] = confmat.cpu().numpy()
            return metrics
        all_preds = safe_cat_or_concat(all_preds)
        
    if isinstance(all_labels, list):
        if len(all_labels) == 0:
            metrics = {name: float('nan') for name in metrics_dict}
            metrics["loss"] = float('nan') if loss is None else loss
            metrics["confusion_matrix"] = confmat.cpu().numpy()
            return metrics
        all_labels = safe_cat_or_concat(all_labels)

    if ignore_index is not None:
        valid_mask = (all_labels != ignore_index)
        if hasattr(valid_mask, "sum"):
            if valid_mask.sum() == 0:
                metrics = {name: float('nan') for name in metrics_dict}
                metrics["loss"] = float('nan') if loss is None else loss
                metrics["confusion_matrix"] = confmat.cpu().numpy()
                return metrics
        else:
            metrics = {name: float('nan') for name in metrics_dict}
            metrics["loss"] = float('nan') if loss is None else loss
            metrics["confusion_matrix"] = confmat.cpu().numpy()
            return metrics

        all_preds = all_preds[valid_mask]
        all_labels = all_labels[valid_mask]
        num_classes = confmat.size(0)
        
        if hasattr(all_labels, "numel"):
            if all_labels.numel() == 0:
                metrics = {name: float('nan') for name in metrics_dict}
                metrics["loss"] = float('nan') if loss is None else loss
                metrics["confusion_matrix"] = confmat.cpu().numpy()
                return metrics
        else:
            if len(all_labels) == 0:
                metrics = {name: float('nan') for name in metrics_dict}
                metrics["loss"] = float('nan') if loss is None else loss
                metrics["confusion_matrix"] = confmat.cpu().numpy()
                return metrics
        idx = all_labels * num_classes + all_preds
        cm = torch.bincount(idx, minlength=num_classes ** 2).reshape(num_classes, num_classes).float()
    else:
        cm = confmat.float()
        num_classes = cm.size(0)

    
    # Mean over present classes or over all if none specified    
    def mean_over_present(metric_list, present_classes):
        
        if present_classes:
            return float(np.mean([metric_list[i] for i in present_classes]))
        else:
            return float(np.mean(metric_list))

    tp = torch.diag(cm)
    fn = cm.sum(dim=1) - tp
    fp = cm.sum(dim=0) - tp
    support = cm.sum(dim=1)
    acc = (tp.sum() / cm.sum()).item() if cm.sum() > 0 else 0.0
    acc_per_class = (tp / (tp + fn + 1e-8)).cpu().tolist()
    iou_pc = (tp / (tp + fp + fn + 1e-8)).cpu().tolist()
    prec_pc = (tp / (tp + fp + 1e-8)).cpu().tolist()
    rec_pc = (tp / (tp + fn + 1e-8)).cpu().tolist()
    f1_pc = (2 * torch.tensor(prec_pc) * torch.tensor(rec_pc) / (torch.tensor(prec_pc) + torch.tensor(rec_pc) + 1e-8)).cpu().tolist()
    mean_iou = mean_over_present(iou_pc, present_classes)   
    iou_weighted = float((torch.tensor(iou_pc) * support.cpu() / support.cpu().sum()).sum()) if support.cpu().sum() > 0 else 0.0
    precision_mean = mean_over_present(prec_pc, present_classes)
    precision_weighted = float((torch.tensor(prec_pc) * support.cpu() / support.cpu().sum()).sum()) if support.cpu().sum() > 0 else 0.0
    recall_mean = mean_over_present(rec_pc, present_classes)
    recall_weighted = float((torch.tensor(rec_pc) * support.cpu() / support.cpu().sum()).sum()) if support.cpu().sum() > 0 else 0.0
    f1_mean = mean_over_present(f1_pc, present_classes)
    f1_weighted = float((torch.tensor(f1_pc) * support.cpu() / support.cpu().sum()).sum()) if support.cpu().sum() > 0 else 0.0

    metrics = {name: m.compute().item() for name, m in metrics_dict.items()}
    if loss is not None:
        metrics["loss"] = loss
    metrics["accuracy"] = acc
    metrics["miou"] = mean_iou
    metrics["iou_weighted"] = iou_weighted
    metrics["accuracy_per_class"] = acc_per_class
    metrics["iou_per_class"] = iou_pc
    metrics["precision_mean"] = precision_mean
    metrics["precision_weighted"] = precision_weighted
    metrics["recall_mean"] = recall_mean
    metrics["recall_weighted"] = recall_weighted
    metrics["f1_mean"] = f1_mean
    metrics["f1_weighted"] = f1_weighted
    metrics["f1_per_class"] = f1_pc
    metrics["precision_per_class"] = prec_pc
    metrics["recall_per_class"] = rec_pc
    metrics["present_classes"] = present_classes if present_classes is not None else []
    metrics["absent_classes"] = absent_classes if absent_classes is not None else []
    metrics["confusion_matrix"] = cm.cpu().numpy()
    return metrics


# Training loop with mixed-precision and metric logging
def train_model(
    model,
    train_loader,
    val_loader,
    optimizer,
    criterion,
    scheduler,
    device,
    num_epochs,
    save_path,
    num_classes,
    train_metrics: dict,
    val_metrics: dict,
    present_classes=None,
    absent_classes=None,
    augmented_rare_classes=None,
):

    es_warmup = 20
    es_patience = 15 
    stopper = EarlyStopping(es_patience, 1e-4, "max", es_warmup)
    best_model_wts = copy.deepcopy(model.state_dict())
    start_time = time.time()
    use_amp = False   
    aux_loss_weight = 0.2                            # Set to 0.0 if no auxiliary loss is used
    best_epoch = -1
    best_score_at_last_checkpoint = -1.0
    best_epoch_last_checkpoint = -1

    # Mixed precision training
    scaler = None
    if use_amp and device.type == "cuda":
        scaler = torch.cuda.amp.GradScaler()

    # Initialize progress bar
    total_steps = num_epochs * len(train_loader)
    progress = tqdm(total=total_steps, desc="Training Progress")

    # Initialize lists for tracking metrics
    train_losses, val_losses = [], []
    train_scores_list, val_scores_list = [], []
    lr_per_epoch = [] 
    loss_nan_inf_per_epoch = [] 
    pred_collapse_per_epoch = [] 

    # Training loop
    for epoch in range(num_epochs):
        epoch_main_losses = [] 
        epoch_aux_vit_losses = []
        epoch_aux_unet_losses = [] 

        model.train()

        running_loss = 0.0
        confmat_train = torch.zeros((num_classes, num_classes), dtype=torch.int64, device=device)
        all_preds_train, all_labels_train = [], []

        
        for m in train_metrics.values():
            m.reset()
        
        for s1, s2, labels in train_loader:
            s1 = s1.to(device, non_blocking=True)
            s2 = s2.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

        # Main Training Block
            if use_amp and device.type == "cuda":
                # Use AMP
                from torch.amp.autocast_mode import autocast
                from torch.cuda.amp.grad_scaler import GradScaler
                with torch.cuda.amp.autocast():
                    outputs = model(s1, s2, return_aux=True)
                    if isinstance(outputs, tuple):
                        main_out, aux_vit, aux_unet = outputs
                        loss_main = criterion(main_out, labels)
                        loss_aux_vit = criterion(aux_vit, labels)
                        loss_aux_unet = criterion(aux_unet, labels)
                        loss = loss_main + aux_loss_weight * (loss_aux_vit + loss_aux_unet)

                    if isinstance(outputs, tuple):
                        epoch_main_losses.append(loss_main.item())
                        epoch_aux_vit_losses.append(loss_aux_vit.item())
                        epoch_aux_unet_losses.append(loss_aux_unet.item())
                    else:
                        loss = criterion(outputs, labels)

                scaler.scale(loss).backward()

                # Gradient clipping
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                
                scaler.step(optimizer)
                scaler.update()

            # No AMP use
            else:
                outputs = model(s1, s2, return_aux=True)
                if isinstance(outputs, tuple):
                    main_out, aux_vit, aux_unet = outputs
                    loss_main = criterion(main_out, labels)
                    loss_aux_vit = criterion(aux_vit, labels)
                    loss_aux_unet = criterion(aux_unet, labels)
                    loss = loss_main + aux_loss_weight * (loss_aux_vit + loss_aux_unet)
                else:
                    loss = criterion(outputs, labels)

                loss.backward()
    
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
            
            scheduler.step()
            running_loss += loss.item()

            preds = main_out.argmax(dim=1) if isinstance(outputs, tuple) else outputs.argmax(dim=1)
            IGNORE_INDEX = 255
            mask = (labels != IGNORE_INDEX)
            
            if mask.any():
                valid_preds = preds[mask]
                valid_labels = labels[mask]
                all_preds_train.append(valid_preds.cpu())
                all_labels_train.append(valid_labels.cpu())
                for m in train_metrics.values():
                    m.update(valid_preds, valid_labels)
                idx = valid_labels.view(-1) * num_classes + valid_preds.view(-1)
                batch_conf = torch.bincount(idx, minlength=num_classes ** 2).reshape(num_classes, num_classes)
                confmat_train += batch_conf
                
            progress.update(1)
            
        avg_train_loss = running_loss / len(train_loader)
        train_losses.append(avg_train_loss)
        all_preds_train = torch.cat(all_preds_train)
        all_labels_train = torch.cat(all_labels_train)

        # Save metrics per epoch
        lr_per_epoch.append(optimizer.param_groups[0]["lr"]) 
        loss_nan_inf_per_epoch.append(  
            np.isnan(avg_train_loss) or np.isinf(avg_train_loss) 
        )
        if all_preds_train.numel() > 0:
            unique_preds = np.unique(all_preds_train.cpu().numpy())
            pred_collapse_per_epoch.append(len(unique_preds) == 1)
        else:
            pred_collapse_per_epoch.append(False)

        # Compute training scores
        train_scores = compute_classification_metrics(
            confmat_train, train_metrics, all_preds_train, all_labels_train,
            present_classes=present_classes, absent_classes=absent_classes,
            augmented_rare_classes=augmented_rare_classes, loss=avg_train_loss, ignore_index=255
        )
        train_scores_list.append(filter_metrics(train_scores))

        # Validation phase (no auxiliary loss)
        model.eval()
        confmat_val, avg_val_loss, all_preds_val, all_labels_val = run_eval_epoch(
            model, val_loader, criterion, val_metrics, num_classes, device
        )

        val_losses.append(avg_val_loss)
        val_scores = compute_classification_metrics(
            confmat_val, val_metrics, all_preds_val, all_labels_val,
            present_classes=present_classes, absent_classes=absent_classes,
            augmented_rare_classes=augmented_rare_classes, loss=avg_val_loss, ignore_index=255
        )
        val_scores_list.append(filter_metrics(val_scores))

        early_stop_score = val_scores["miou"]

        # Logging
        elapsed = time.time() - start_time
        eta = (elapsed / (epoch + 1)) * (num_epochs - epoch - 1)
        lr = optimizer.param_groups[0]["lr"]
        progress.write(
            f"Epoch {epoch+1}/{num_epochs} | "
            f"Loss Train/Val: {avg_train_loss:.4f}/{avg_val_loss:.4f} | "
            f"mIoU Train/Val: {train_scores['miou']:.4f}/{val_scores['miou']:.4f} | "
            f"LR: {lr:.1e} | ETA: {eta/60:.2f}m"
        )

        # Early stopping
        save_best = stopper.step(epoch, early_stop_score)
        if save_best:
            best_model_wts = copy.deepcopy(model.state_dict())
            best_epoch = epoch  
            progress.write(f"  → Improved (best={stopper.best_score:.4f}); weights updated.")
        else:
            progress.write(f"  → No improvement ({stopper.num_bad}/{stopper.es_patience}).")
            if stopper.should_stop:
                progress.write("  → Early stopping triggered.")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                gc.collect()
                break

    progress.close()
    
    model.load_state_dict(best_model_wts)
    total_time = time.time() - start_time

    os.makedirs(save_path, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(save_path, "best_model.pth"))
    print(f"Best model was found at epoch {best_epoch+1}. Training stopped at epoch {epoch+1}.")

    return (model, train_losses, val_losses, train_scores_list, val_scores_list, 
            total_time, epoch + 1, best_epoch + 1,  
            lr_per_epoch, loss_nan_inf_per_epoch, pred_collapse_per_epoch) 

# Evaluation for test or validation set
def eval_epoch(
    model, dataloader, criterion, metrics_dict, num_classes, device,
    present_classes=None, absent_classes=None
):
    """
    Returns: scores dict, avg_loss (float)
    """
    confmat, avg_loss, all_preds, all_labels = run_eval_epoch(
        model, dataloader, criterion, metrics_dict, num_classes, device
    )
    scores = compute_classification_metrics(
        confmat, metrics_dict, all_preds, all_labels,
        present_classes=present_classes,
        absent_classes=absent_classes,
        loss=avg_loss, 
        ignore_index=255
    )
    return scores, avg_loss

# Save training and validation loss and mIoU curves as images
def save_training_plots(save_path, train_losses, val_losses, train_scores, val_scores, modelname='', visualize_outputs=True):
    if not save_path:
        return
    try:
        os.makedirs(save_path, exist_ok=True)
        epochs = range(1, len(train_losses) + 1)

        # Loss plot
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(epochs, train_losses, label="Train Loss", marker='o')
        ax.plot(epochs, val_losses, label="Val Loss", marker='o')
        ax.set_title(f"{modelname} Loss per Epoch" if modelname else "Loss per Epoch")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.grid(True, linestyle='--', alpha=0.6)
        ax.legend()
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        fname = f"{modelname}_loss_curve.png" if modelname else "loss_curve.png"
        fig.savefig(os.path.join(save_path, fname), bbox_inches="tight")
        plt.close(fig)

        # mIoU plot
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(epochs, [s['miou'] for s in train_scores], label="Train mIoU", marker='o')
        ax.plot(epochs, [s['miou'] for s in val_scores],   label="Val mIoU",   marker='o')
        ax.set_title(f"{modelname} mIoU per Epoch" if modelname else "mIoU per Epoch")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("mIoU")
        ax.grid(True, linestyle='--', alpha=0.6)
        ax.legend()
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        fname = f"{modelname}_miou_curve.png" if modelname else "miou_curve.png"
        fig.savefig(os.path.join(save_path, fname), bbox_inches="tight")
        plt.close(fig)

        if visualize_outputs:
            plt.show()
    except Exception as e:
        print("Warning: could not save training plots:", e)

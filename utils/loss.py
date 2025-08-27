# utils/loss.py

import torch
import torch.nn as nn
import torch.nn.functional as F

from data.reference_info import code_to_class, code_to_color, used_class_ids, visual_class_names, code_to_index
    
# Build label lookup table for remapping codes to indices
def get_label_lut(num_classes):
    code_ids = [code for code, idx in sorted(code_to_index.items(), key=lambda x: x[1])]
    max_code = max(code_to_index.keys())
    lut = torch.full((max_code + 1,), -1, dtype=torch.long)
    for code_id, idx in code_to_index.items():
        lut[code_id] = idx
    return lut

# Compute class weights with median-frequency balancing
def compute_class_weights(dataset, num_classes=15, min_weight=0.5, max_weight=2.0):   
    class_counts = torch.zeros(num_classes)
    for _, _, label in dataset:
        valid_mask = (label != 255)
        valid_labels = label[valid_mask]
        if valid_labels.numel() == 0:
            continue
        flat_labels = valid_labels.long()
        class_hist = torch.bincount(flat_labels, minlength=num_classes).float()
        class_counts += class_hist

    total_pixels = class_counts.sum().item()
    if class_counts.sum() == 0:
        raise ValueError("No valid labels found in dataset!")
    present = class_counts > 0

    freqs = torch.zeros_like(class_counts)
    freqs[present] = class_counts[present] / total_pixels
    median_freq = freqs[present].median()

    weights = torch.zeros_like(class_counts, dtype=torch.float32)
    eps = 1e-8
    weights[present] = median_freq / (freqs[present] + eps)
    weights[present] = weights[present].clamp(min=min_weight, max=max_weight)
    weights[weights == 0.0] = eps

    present_ids = [i for i, p in enumerate(present) if p]
    absent_ids = [i for i, p in enumerate(present) if not p]
    return weights, present_ids, absent_ids

# Multi-class Dice loss averaged over all classes
class DiceLoss(nn.Module):
    def __init__(self, smooth: float = 1e-6, ignore_index=None):
        super().__init__()
        self.smooth = smooth
        self.ignore_index = ignore_index

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        num_classes = inputs.size(1)
        probs = F.softmax(inputs, dim=1)

        # Mask for valid pixels
        if self.ignore_index is not None:
            mask = (targets != self.ignore_index)
            if mask.sum() == 0:
                return inputs.new_tensor(0.0, requires_grad=True)
            probs = probs.permute(0, 2, 3, 1)[mask].reshape(-1, num_classes).permute(1, 0)
            targets_1d = targets[mask].view(-1)
            targets_one_hot = F.one_hot(targets_1d, num_classes=num_classes).float().transpose(0, 1)
            intersection = (probs * targets_one_hot).sum(1)
            union = (probs + targets_one_hot).sum(1)
        else:
            targets_one_hot = F.one_hot(targets, num_classes=num_classes).permute(0, 3, 1, 2).float()
            dims = (0, 2, 3)
            intersection = torch.sum(probs * targets_one_hot, dim=dims)
            union = torch.sum(probs + targets_one_hot, dim=dims)

        dice_score = (2.0 * intersection + self.smooth) / (union + self.smooth)
        present_mask = union > self.smooth
        if present_mask.any():
            return (1.0 - dice_score[present_mask]).mean()
        else:
            return (1.0 - dice_score).mean()

# Multi-class Focal loss 
class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, alpha=None, reduction='mean', ignore_index=255, eps=1e-6):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction
        self.ignore_index = ignore_index
        self.eps = eps  

    def forward(self, inputs, targets):
        B, C, H, W = inputs.shape
        inputs_flat = inputs.permute(0, 2, 3, 1).reshape(-1, C)
        targets_flat = targets.view(-1)

        if self.ignore_index is not None:
            valid = (targets_flat != self.ignore_index)
            if valid.sum() == 0:
                return inputs.new_tensor(0.0, requires_grad=True)
            inputs_flat = inputs_flat[valid]
            targets_flat = targets_flat[valid]

        # Sanity-Check
        if (targets_flat >= C).any() or (targets_flat < 0).any():
            raise ValueError(
                f"FocalLoss: targets_flat contains invalid class index. "
                f"Found min={targets_flat.min().item()}, max={targets_flat.max().item()}, num_classes={C}."
            )

        log_probs = F.log_softmax(inputs_flat, dim=1)
        probs = torch.exp(log_probs)
        targets_one_hot = F.one_hot(targets_flat, num_classes=C).float()

        pt = (probs * targets_one_hot).sum(1).clamp(min=self.eps) 
        log_pt = pt.log() 

        if self.alpha is not None:
            at = self.alpha.to(inputs.device)[targets_flat]
            loss = -at * (1 - pt) ** self.gamma * log_pt
        else:
            loss = -(1 - pt) ** self.gamma * log_pt

        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss


# Flatten [B, C, H, W] and [B, H, W] to [P, C] and [P] and remove ignored pixels
def _flatten_probs(probs, labels, ignore_index=255):
    B, C, H, W = probs.size()
    probs = probs.permute(0, 2, 3, 1).reshape(-1, C)   
    labels = labels.view(-1)                           
    if ignore_index is None:
        return probs, labels
    valid = (labels != ignore_index)
    return probs[valid], labels[valid]

# Compute gradient of Lovasz extension with respect to sorted errors
def _lovasz_grad(gt_sorted):
    gts = gt_sorted.sum().item()
    
    # intersection and union in cumulative form
    intersection = gts - gt_sorted.cumsum(0)
    union = gts + (1 - gt_sorted).cumsum(0)
    jaccard = 1. - intersection / union
    if gt_sorted.numel() > 1:
        jaccard[1:] = jaccard[1:] - jaccard[:-1]
    return jaccard

# Lovasz-Softmax for flattened predictions and labels
def lovasz_softmax_flat(probs, labels, classes='present'):
    """
    probs: [P, C] class probabilities (after softmax)
    labels: [P] ground‐truth class ids
    classes: 'all' for all classes, 'present' to average only over classes present in gt.
    """
    C = probs.size(1)
    losses = []
    
    # for each class, compute the Lovász‐hinge on the errors
    for c in range(C):
        fg = (labels == c).float()               
        if classes == 'present' and fg.sum() == 0:
            continue
        errors = (fg - probs[:, c]).abs()
        
        errors_sorted, perm = torch.sort(errors, descending=True)
        fg_sorted = fg[perm]
        grad = _lovasz_grad(fg_sorted)
        losses.append(torch.dot(errors_sorted, grad))
    if len(losses) == 0:  # no class present
        return probs.new_tensor(0.)
    return sum(losses) / len(losses)

# Wrapper for Lovasz-Softmax over batch or per-image
def lovasz_softmax(logits, labels, classes='present', per_image=False, ignore_index=None):
    """
    Applies softmax to logits, then either per‐image
    or on the whole batch.
    """
    if per_image:
        loss = []
        for logit, label in zip(logits, labels):
            prob = F.softmax(logit.unsqueeze(0), dim=1)
            lbl = label.unsqueeze(0)
            p, l = _flatten_probs(prob, lbl, ignore_index=255)
            loss.append(lovasz_softmax_flat(p, l, classes=classes))
        return sum(loss) / len(loss)
    else:
        probs = F.softmax(logits, dim=1)
        p, l = _flatten_probs(probs, labels, ignore_index=255)
        return lovasz_softmax_flat(p, l, classes=classes)

# Lovasz-Softmax loss surrogate for IoU
class LovaszSoftmaxLoss(nn.Module):
    """
    This is a surrogate for the Jaccard index (IoU). Can be used standalone
    or combined with CE.
    """
    def __init__(self, classes='present', per_image=False, ignore_index=None):
        super().__init__()
        self.classes      = classes
        self.per_image    = per_image
        self.ignore_index = ignore_index

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        inputs: [B, C, H, W] raw logits
        targets: [B, H, W] integer labels
        """
        loss = lovasz_softmax(
            logits      = inputs,
            labels      = targets,
            classes     = self.classes,
            per_image   = self.per_image,
            ignore_index= self.ignore_index
        )

        # if lovasz_softmax returned as float, wrap it as a Tensor
        if not torch.is_tensor(loss):
            loss = inputs.new_tensor(loss)

        return loss # type: ignore
# This script is used to prepare datasets in memory-safe batches and merges them after.
# Input paths are set by config.yaml
# Move this script one level up in the directory structure.

# NOTE: This script is NOT a standalone, it is designed to be run as part of the dataset preparation steps in `5_Serialize-Datasets-Pipeline.py`.


import os
import torch
import yaml
from data.dataset import prepare_datasets_and_splits

def serialize_dataset_in_batches(dataset, outdir, name, batch_size=1024):
    split_dir = os.path.join(outdir, name)
    os.makedirs(split_dir, exist_ok=True)
    total = len(dataset)
    print(f"Serializing {name} set: {total} samples in batches of {batch_size}...")
    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)
        s1_list, s2_list, lbl_list = [], [], []
        for idx in range(start, end):
            s1, s2, lbl = dataset[idx]
            s1_list.append(s1)
            s2_list.append(s2)
            lbl_list.append(lbl)
        s1 = torch.stack(s1_list)
        s2 = torch.stack(s2_list)
        lbl = torch.stack(lbl_list)
        filename = os.path.join(split_dir, f"part_{start:06d}.pt")
        torch.save((s1, s2, lbl), filename)
        print(f"  → Saved: {filename} [{s1.shape[0]} samples]")

def merge_pt_batches(input_dir, output_path):
    print(f"Merging batches in {input_dir} ...")
    files = sorted([f for f in os.listdir(input_dir) if f.endswith(".pt") and "part" in f])
    s1_all, s2_all, lbl_all = [], [], []
    for f in files:
        s1, s2, lbl = torch.load(os.path.join(input_dir, f), map_location="cpu")
        s1_all.append(s1)
        s2_all.append(s2)
        lbl_all.append(lbl)
        print(f"  Loaded: {f} with {s1.shape[0]} samples")
    s1 = torch.cat(s1_all, dim=0)
    s2 = torch.cat(s2_all, dim=0)
    lbl = torch.cat(lbl_all, dim=0)
    torch.save((s1, s2, lbl), output_path)
    print(f"  → Merged saved: {output_path} [Total: {s1.shape[0]} samples]")

def main():
    config_path = "config.yaml"
    outdir = "outputs/serialized_data"
    batch_size = 1024

    print(f"Loading config: {config_path}")
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file '{config_path}' not found.")

    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    os.makedirs(outdir, exist_ok=True)
    print(config["data"]["image_dir"])
    print("Preparing datasets and splits (this may take some time)...")
    train_set, val_set, test_set = prepare_datasets_and_splits(config, outdir)
    print("Datasets prepared.")

    for name, ds in [("train", train_set), ("val", val_set), ("test", test_set)]:
        split_dir = os.path.join(outdir, name)
        serialize_dataset_in_batches(ds, outdir, name, batch_size=batch_size)
        merged_path = os.path.join(outdir, f"dataset_{name}.pt")
        merge_pt_batches(split_dir, merged_path)

    print("\nAll datasets serialized and merged successfully!")
    print(f"Location: {os.path.abspath(outdir)}")
    print("You can now load these datasets directly using torch.load(...) or from batchwise folders.")

if __name__ == "__main__":
    main()

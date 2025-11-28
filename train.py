import logging 
import os
import sys
import shutil
import tempfile

import matplotlib.pyplot as plt
import torch
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import WeightedRandomSampler
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DataParallel, DistributedDataParallel
import torch.distributed as dist


import monai
from monai.apps import download_and_extract
from monai.config import print_config
from monai.data import DataLoader, ImageDataset, CacheDataset, PersistentDataset, Dataset
from sklearn.metrics import classification_report
from tqdm import tqdm
import re
from collections import defaultdict
from sklearn.model_selection import StratifiedShuffleSplit
from collections import Counter

import seaborn as sns
from sklearn.metrics import confusion_matrix
from monai.transforms import (
    EnsureChannelFirst,
    Compose,
    RandRotate90d,
    Resize,
    ScaleIntensity,
    RandFlipd, 
    RandAffined, 
    RandGaussianNoise,
    LoadImaged,
    ScaleIntensityd,
    EnsureChannelFirstd
)
import pynvml

import torch.distributed as dist

rank = int(os.environ.get("SLURM_PROCID", 0))         # Global rank
local_rank = int(os.environ.get("SLURM_LOCALID", 0))  # GPU index on this node
world_size = int(os.environ.get("SLURM_NTASKS", 1))   # Total number of processes

if world_size > 1:
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl", init_method=f"tcp://{os.environ['MASTER_HOST']}:29503",
                            rank=rank, world_size=world_size)

device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
pin_memory = torch.cuda.is_available()

# Dependancies
logging.basicConfig(stream=sys.stdout, level=logging.INFO)
print_config()

parent_directory = "/data/sdp/dementia_detection/final_boss/NIFTI-256_256_436"

dir_labels = ["AD", "MCI", "CN"]
label_map = {label: idx for idx, label in enumerate(dir_labels)}

# Regular expressions
label_pattern = re.compile(r'^(?:DICOM|Analyze)_([A-Z]+)_')
patient_id_pattern = re.compile(r'(\d+_S_\d+)')            

patient_images = defaultdict(list)
patient_labels = {}

for file in os.listdir(parent_directory):
    if file.endswith(".nii") or file.endswith(".nii.gz"):
        label_match = label_pattern.search(file)
        patient_match = patient_id_pattern.search(file)

        if label_match and patient_match:
            label_str = label_match.group(1)
            patient_id = patient_match.group(1)

            if label_str in label_map:
                full_path = os.path.join(parent_directory, file)
                patient_images[patient_id].append(full_path)
                patient_labels[patient_id] = label_map[label_str]

print("Patient counts by class:", Counter(patient_labels.values()))

all_patient_ids = list(patient_images.keys())
all_patient_targets = [patient_labels[pid] for pid in all_patient_ids]

# split on patients
splitter1 = StratifiedShuffleSplit(n_splits=1, test_size=0.4, random_state=42)
train_idx, temp_idx = next(splitter1.split(all_patient_ids, all_patient_targets))
train_ids = [all_patient_ids[i] for i in train_idx]
temp_ids = [all_patient_ids[i] for i in temp_idx]
temp_targets = [patient_labels[pid] for pid in temp_ids]

splitter2 = StratifiedShuffleSplit(n_splits=1, test_size=0.5, random_state=42)
val_idx, test_idx = next(splitter2.split(temp_ids, temp_targets))
val_ids = [temp_ids[i] for i in val_idx]
test_ids = [temp_ids[i] for i in test_idx]

# Expand to image-level paths and labels
def collect_paths_and_labels(patient_ids):
    paths = []
    labels = []
    for pid in patient_ids:
        paths.extend(patient_images[pid])
        labels.extend([patient_labels[pid]] * len(patient_images[pid]))
    return paths, labels

train_paths, train_labels = collect_paths_and_labels(train_ids)
valid_paths, valid_labels = collect_paths_and_labels(val_ids)
test_paths, test_labels   = collect_paths_and_labels(test_ids)

train_data = [{"img": img, "label": label} for img, label in zip(train_paths, train_labels)]
val_data   = [{"img": img, "label": label} for img, label in zip(valid_paths, valid_labels)]


import math
import torch
from torch.utils.data import Sampler
import numpy as np

class DistributedWeightedSampler(Sampler):

    def __init__(self, weights, num_samples, num_replicas=None, rank=None, replacement=True, shuffle=True):
        if num_replicas is None:
            num_replicas = dist.get_world_size()
        if rank is None:
            rank = dist.get_rank()

        self.weights = torch.as_tensor(weights, dtype=torch.double)
        self.num_samples = num_samples
        self.replacement = replacement
        self.num_replicas = num_replicas
        self.rank = rank
        self.shuffle = shuffle

        self.num_samples_per_replica = int(math.ceil(self.num_samples / self.num_replicas))

        self.total_size = self.num_samples_per_replica * self.num_replicas

    def __iter__(self):
        # Generate indices with weighted sampling
        indices = torch.multinomial(
            self.weights,
            self.total_size,
            self.replacement,
        ).tolist()

        # Subsample
        offset = self.num_samples_per_replica * self.rank
        indices = indices[offset:offset + self.num_samples_per_replica]

        assert len(indices) == self.num_samples_per_replica

        return iter(indices)

    def __len__(self):
        return self.num_samples_per_replica



cache_dir = "/data/sdp/dementia_detection/kade_cache"
batch_size = 14

# Data loading
#train_ds = CacheDataset(
#    data=train_data,
#    transform=train_transforms,
#)

#val_ds = CacheDataset(
#    data=val_data,
#    transform=val_transforms,
#)

train_transforms = Compose([
    LoadImaged(keys=["img"]),
    EnsureChannelFirstd(keys=["img"]),
    ScaleIntensityd(keys=["img"]),
    RandFlipd(keys=["img"], prob=0.5, spatial_axis=0),
    RandRotate90d(keys=["img"], prob=0.5, max_k=3),
])

val_transforms = Compose([
    LoadImaged(keys=["img"]),
    EnsureChannelFirstd(keys=["img"]),
    ScaleIntensityd(keys=["img"]),
])

train_ds = PersistentDataset(
    data=train_data,
    transform=train_transforms,
    cache_dir=cache_dir,
)

val_ds = PersistentDataset(
    data=val_data,
    transform=val_transforms,
   cache_dir=cache_dir,
)

# Compute oversampling weights
train_sample_counts = np.bincount(train_labels)
max_count = max(train_sample_counts)
num_classes = len(np.unique(train_labels))
train_weights = [max_count / train_sample_counts[label] for label in train_labels]

if world_size > 1:
    # Use custom sampler for distributed training
    train_sampler = DistributedWeightedSampler(
        weights=train_weights,
        num_samples=int(max_count * num_classes),
        replacement=True,
    )
    val_sampler = DistributedSampler(val_ds, shuffle=False)
else:
    # Use regular sampler for single GPU
    train_sampler = WeightedRandomSampler(
        weights=train_weights,
        num_samples=int(max_count * num_classes),
        replacement=True
    )
    val_sampler = None  # No need for sampler if single process


train_loader = DataLoader(train_ds, sampler=train_sampler, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=pin_memory)
val_loader = DataLoader(val_ds, sampler=val_sampler, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=pin_memory)

# Model
model = monai.networks.nets.DenseNet201(spatial_dims=3, in_channels=1, out_channels=3).to(device)

if world_size > 1:
    model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local_rank])

# Balance class weights
class_weights = compute_class_weight('balanced', classes=np.unique(train_labels), y=train_labels)
class_weights_tensor = torch.tensor(class_weights, dtype=torch.float).to(device)

loss_function = torch.nn.CrossEntropyLoss(weight=class_weights_tensor)

optimizer = torch.optim.Adam(model.parameters(), 5e-5)

# Training

#def cache_dataset(dataset, name=""):
#    print(f"Caching {name} dataset...")
#    for i in tqdm(range(len(dataset)), desc=f"Caching {name}"):
#        try:
#            _ = dataset[i]
#        except Exception as e:
#            print(f"Error caching index {i} in {name} dataset: {e}")
#    print(f"Finished caching {name} dataset.")

# Use num_workers=0 for the DataLoaders at this point
#if rank == 0:
#    cache_dataset(train_ds, name="train")
#    cache_dataset(val_ds, name="val")
#dist.barrier()

val_interval = 2
best_metric = -1
best_metric_epoch = -1
epoch_loss_values = []
metric_values = []
writer = SummaryWriter()
max_epochs = 100

for epoch in range(max_epochs):
    if hasattr(train_sampler, "set_epoch"):
        train_sampler.set_epoch(epoch)
        
    if rank == 0:
        print("-" * 10)
        print(f"Epoch {epoch + 1}/{max_epochs}")
        
    model.train()
    epoch_loss = 0
    step = 0

    with tqdm(train_loader, total=len(train_loader), desc=f"Training Epoch {epoch+1}", disable=(rank != 0)) as pbar:
        for batch_data in pbar:
            step += 1
            inputs, labels = batch_data["img"].to(device), batch_data["label"].to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = loss_function(outputs, labels)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            
            if rank == 0:
                writer.add_scalar("train_loss", loss.item(), len(train_loader) * epoch + step)
                pbar.set_postfix({"loss": loss.item()})

    # Average epoch loss across all GPUs
    epoch_loss_tensor = torch.tensor(epoch_loss, device=device)
    dist.all_reduce(epoch_loss_tensor, op=dist.ReduceOp.SUM)
    epoch_loss_avg = epoch_loss_tensor.item() / world_size / step
    epoch_loss_values.append(epoch_loss_avg)

    if rank == 0:
        print(f"Epoch {epoch + 1} average loss: {epoch_loss_avg:.4f}")

    # Run validation
    if (epoch + 1) % val_interval == 0:
        model.eval()

        all_val_preds = []
        all_val_labels = []
        for val_data in val_loader:
            val_images, val_labels = val_data["img"].to(device), val_data["label"].to(device)
            with torch.no_grad():
                val_outputs = model(val_images)
                preds = val_outputs.argmax(dim=1)
                all_val_preds.extend(preds.cpu().numpy())
                all_val_labels.extend(val_labels.cpu().numpy())

        # Gather validation outputs across GPUs
        all_val_preds_tensor = torch.tensor(all_val_preds, dtype=torch.int32, device=device)
        all_val_labels_tensor = torch.tensor(all_val_labels, dtype=torch.int32, device=device)

        gathered_preds = [torch.zeros_like(all_val_preds_tensor) for _ in range(world_size)]
        gathered_labels = [torch.zeros_like(all_val_labels_tensor) for _ in range(world_size)]

        dist.all_gather(gathered_preds, all_val_preds_tensor)
        dist.all_gather(gathered_labels, all_val_labels_tensor)

        if rank == 0:
            gathered_preds = torch.cat(gathered_preds).cpu().numpy()
            gathered_labels = torch.cat(gathered_labels).cpu().numpy()

            metric = f1_score(gathered_labels, gathered_preds, average="macro")
            metric_values.append(metric)

            if metric > best_metric:
                best_metric = metric
                best_metric_epoch = epoch + 1
                torch.save(model.module.state_dict(), "best_metric_model_classification3d_array.pth")
                print("saved new best metric model")

            print(f"Current epoch: {epoch+1} current F1-macro: {metric:.4f}")
            print(f"Best F1-macro: {best_metric:.4f} at epoch {best_metric_epoch}")
            writer.add_scalar("val_f1_macro", metric, epoch + 1)

# Finalize training
if rank == 0:
    print(f"Training completed, best_metric: {best_metric:.4f} at epoch: {best_metric_epoch}")
    writer.close()

    # Save final metrics to a file
    with open("training_results.txt", "w") as f:
        f.write(f"Best Accuracy: {best_metric:.4f} at Epoch: {best_metric_epoch}\n")
        f.write("Validation Accuracy History:\n")
        for i, acc in enumerate(metric_values):
            f.write(f"Epoch {i*val_interval + 1}: {acc:.4f}\n")

    # Classification Report on Test Set
    if isinstance(model, torch.nn.parallel.DistributedDataParallel):
        model = model.module
    else: 
        model.load_state_dict(torch.load("best_metric_model_classification3d_array.pth"))
    model.eval()

    all_preds = []
    all_labels = []

    test_data = [{"img": img, "label": label} for img, label in zip(test_paths, test_labels)]
    test_ds = Dataset(data=test_data, transform=val_transforms)
    test_loader = DataLoader(test_ds, batch_size=batch_size, num_workers=2, pin_memory=pin_memory)

    for batch in test_loader:
        test_images = batch["img"].to(device)
        test_labels_ = batch["label"].to(device)
        with torch.no_grad():
            outputs = model(test_images)
            preds = outputs.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(test_labels_.cpu().numpy())

    target_names = ["AD", "MCI", "CN"]
    report = classification_report(all_labels, all_preds, target_names=target_names, zero_division=0)
    print(report)

    with open("classification_report.txt", "w") as f:
        f.write(report)

    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(6,6))
    sns.heatmap(cm, annot=True, fmt="d", xticklabels=target_names, yticklabels=target_names)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")
    plt.savefig("confusion_matrix.png")
    plt.close()

    # Plot Training Loss and Validation F1 Score
    epochs_range = range(1, max_epochs + 1)
    val_epochs_range = range(val_interval, max_epochs + 1, val_interval)

    plt.figure(figsize=(10, 6))
    plt.plot(epochs_range, epoch_loss_values, label="Training Loss")
    plt.plot(val_epochs_range, metric_values, label="Validation F1 Score (macro)")
    plt.xlabel("Epoch")
    plt.ylabel("Loss / F1 Score")
    plt.title("Training Loss and Validation F1 Score over Epochs")
    plt.legend(loc="upper right")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("training_curve.png")
    plt.show()


# Run in ROSIE shell:
# conda activate /data/csc4611/conda-csc4611
# srun --partition=dgxh100 --gpus=1 --cpus-per-gpu=8 /data/csc4611/conda-csc4611/bin/python /home/swensonk/bardunias-team-13/monai_kade.py
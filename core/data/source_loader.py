import logging
import random
import numpy as np
import torch
import torchvision
import torchvision.transforms as transforms
from pathlib import Path

logger = logging.getLogger(__name__)


def get_source_loader(dataset_name, root_dir, batch_size, train_split=False, 
                     num_samples=None, percentage=1.0, workers=4):
    """Load clean source dataset for Fisher information computation."""
    
    # Extract base dataset name
    dataset_name = dataset_name.split("_")[0] if dataset_name in {
        "cifar10_c", "cifar100_c", "imagenet_c", "imagenet_k"
    } else dataset_name
    
    # Setup transformation pipeline
    if dataset_name == "cifar10":
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
        ])
        source_dataset = torchvision.datasets.CIFAR10(
            root=root_dir,
            train=train_split,
            download=True,
            transform=transform
        )
    elif dataset_name == "cifar100":
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))
        ])
        source_dataset = torchvision.datasets.CIFAR100(
            root=root_dir,
            train=train_split,
            download=True,
            transform=transform
        )
    elif dataset_name == "imagenet":
        from torchvision.transforms import InterpolationMode
        transform = transforms.Compose([
            transforms.Resize(256, interpolation=InterpolationMode.BILINEAR),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        split = "train" if train_split else "val"
        data_dir = Path(root_dir) / dataset_name / split
        source_dataset = torchvision.datasets.ImageFolder(
            root=str(data_dir),
            transform=transform
        )
    else:
        raise ValueError(f"Dataset {dataset_name} not supported.")
    
    # Reduce number of samples if specified
    if percentage < 1.0 or num_samples:
        if dataset_name in {"cifar10", "cifar100"}:
            nr_src_samples = source_dataset.data.shape[0]
            nr_reduced = min(num_samples, nr_src_samples) if num_samples else int(np.ceil(nr_src_samples * percentage))
            inds = random.sample(range(0, nr_src_samples), nr_reduced)
            source_dataset.data = source_dataset.data[inds]
            source_dataset.targets = [source_dataset.targets[k] for k in inds]
        else:
            nr_src_samples = len(source_dataset.samples)
            nr_reduced = min(num_samples, nr_src_samples) if num_samples else int(np.ceil(nr_src_samples * percentage))
            source_dataset.samples = random.sample(source_dataset.samples, nr_reduced)
        
        logger.info(f"Number of images in source loader: {nr_reduced}/{nr_src_samples} \t "
                   f"Reduction factor = {nr_reduced / nr_src_samples:.4f}")
    
    # Create source data loader
    source_loader = torch.utils.data.DataLoader(
        source_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        drop_last=False
    )
    
    logger.info(f"Number of images and batches in source loader: "
               f"#img = {len(source_dataset)} #batches = {len(source_loader)}")
    
    return source_dataset, source_loader
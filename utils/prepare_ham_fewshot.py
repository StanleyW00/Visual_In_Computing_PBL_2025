import os
import json
from easyfsl.datasets import EasySet
from torchvision import transforms
import torch
from easyfsl.samplers import TaskSampler
import numpy as np
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD

# Paths
dataset_path = "HAM10000_dataset"  # Relative to root folder
train_dir = os.path.join(dataset_path, "Train")
test_dir = os.path.join(dataset_path, "Test")
output_json_dir = dataset_path

# Class names (HAM10000)
class_names = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']

# Debug folder structure
print(f"Checking dataset path: {dataset_path}")
if not os.path.exists(dataset_path):
    raise FileNotFoundError(f"Dataset path {dataset_path} not found")
print(f"Dataset contents: {os.listdir(dataset_path)}")
for folder in [train_dir, test_dir]:
    if not os.path.exists(folder):
        raise FileNotFoundError(f"{folder} not found")
    subfolders = os.listdir(folder)
    print(f"Checking {folder}: {subfolders}")
    for cls in class_names:
        cls_dir = os.path.join(folder, cls)
        if not os.path.exists(cls_dir):
            print(f"Warning: {cls_dir} not found")
        elif not os.listdir(cls_dir):
            print(f"Warning: {cls_dir} is empty")
        else:
            print(f"Found {cls_dir}: {len(os.listdir(cls_dir))} images")

# Create JSON specs for EasySet
def create_specs_json(folder, output_file):
    class_roots = []
    missing_classes = []
    for cls in class_names:
        cls_dir = os.path.join(folder, cls)
        if not os.path.exists(cls_dir) or not os.listdir(cls_dir):
            print(f"Warning: {cls_dir} not found or empty")
            missing_classes.append(cls)
            continue
        class_roots.append(cls_dir)
    if not class_roots:
        raise ValueError(f"No valid class folders found in {folder}. Missing: {missing_classes}")
    specs = {
        "class_names": class_names,
        "class_roots": class_roots
    }
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, 'w') as f:
        json.dump(specs, f, indent=2)
    print(f"Created {output_file}: {specs}")
    return specs

# Generate specs
train_specs_file = os.path.join(output_json_dir, "train_specs.json")
test_specs_file = os.path.join(output_json_dir, "test_specs.json")
create_specs_json(train_dir, train_specs_file)
create_specs_json(test_dir, test_specs_file)

# Transforms (from train_isic_mae.py)
train_tf = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD),
])
val_tf = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD),
])

# Create EasySet
try:
    train_set = EasySet(
        specs_file=train_specs_file,
        image_size=(224, 224),
        training=True,
        transform=train_tf
    )
    val_set = EasySet(
        specs_file=test_specs_file,
        image_size=(224, 224),
        training=False,
        transform=val_tf
    )
except Exception as e:
    raise RuntimeError(f"Failed to create EasySet: {str(e)}")

# Custom sampler for rare classes
class RareClassSampler(TaskSampler):
    def __init__(self, dataset, n_way, n_shot, n_query, n_tasks, rare_classes):
        super().__init__(dataset, n_way, n_shot, n_query, n_tasks)
        self.dataset = dataset  # Store dataset explicitly
        self.rare_classes = [dataset.class_names.index(cls) for cls in rare_classes if cls in dataset.class_names]
        self.n_way = n_way
        self.n_shot = n_shot
        self.n_query = n_query
    
    def __iter__(self):
        for _ in range(self.n_tasks):
            selected_classes = self.rare_classes[:min(len(self.rare_classes), self.n_way//2)]
            remaining = [c for c in range(len(self.dataset.class_names)) if c not in selected_classes]
            if len(selected_classes) < self.n_way and remaining:
                selected_classes += np.random.choice(remaining, self.n_way - len(selected_classes), replace=False).tolist()
            
            # Sample indices for support and query sets
            support_indices = []
            query_indices = []
            for cls in selected_classes:
                class_indices = [i for i, label in enumerate(self.dataset.labels) if label == cls]
                if len(class_indices) < self.n_shot + self.n_query:
                    raise ValueError(f"Not enough samples for class {self.dataset.class_names[cls]}: need {self.n_shot + self.n_query}, got {len(class_indices)}")
                sampled_indices = np.random.choice(class_indices, size=self.n_shot + self.n_query, replace=False)
                support_indices.extend(sampled_indices[:self.n_shot])
                query_indices.extend(sampled_indices[self.n_shot:])
            
            # Yield combined indices (support + query)
            yield support_indices + query_indices

# Episode samplers
train_sampler = RareClassSampler(
    train_set, n_way=5, n_shot=5, n_query=10, n_tasks=1000, rare_classes=['df', 'akiec', 'vasc']
)
val_sampler = RareClassSampler(
    val_set, n_way=5, n_shot=5, n_query=10, n_tasks=100, rare_classes=['df', 'akiec', 'vasc']
)

# DataLoaders
train_loader = torch.utils.data.DataLoader(
    train_set, batch_sampler=train_sampler, num_workers=4, pin_memory=False
)
val_loader = torch.utils.data.DataLoader(
    val_set, batch_sampler=val_sampler, num_workers=4, pin_memory=False
)
test_loader = val_loader  # Use validation loader for testing

print("Dataset ready! Train samples:", len(train_set), "Val samples:", len(val_set))
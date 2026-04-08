#!/usr/bin/env python
"""
DataLoader para ModelNet-10, listo para Colab.
Incluye augmentations, auto-resample y detección de clases automática.
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, random_split
import urllib.request
import zipfile
import trimesh
from tqdm import tqdm


# -----------------------------
# AUGMENTATION
# -----------------------------
class PointCloudAugmentation:
    def __init__(self, num_points=2048):
        self.num_points = num_points

    @staticmethod
    def random_rotation(pc):
        angles = np.random.uniform(0, 2*np.pi, size=3)
        Rx = np.array([[1,0,0],[0,np.cos(angles[0]),-np.sin(angles[0])],[0,np.sin(angles[0]),np.cos(angles[0])]])
        Ry = np.array([[np.cos(angles[1]),0,np.sin(angles[1])],[0,1,0],[-np.sin(angles[1]),0,np.cos(angles[1])]])
        Rz = np.array([[np.cos(angles[2]),-np.sin(angles[2]),0],[np.sin(angles[2]),np.cos(angles[2]),0],[0,0,1]])
        R = Rx @ Ry @ Rz
        return (pc @ R.T).astype(np.float32)

    @staticmethod
    def random_scaling(pc, scale_range=(0.8, 1.2)):
        scale = np.random.uniform(*scale_range)
        return (pc * scale).astype(np.float32)

    @staticmethod
    def random_translation(pc, translation_range=0.2):
        translation = np.random.uniform(-translation_range, translation_range, size=3)
        return (pc + translation).astype(np.float32)

    @staticmethod
    def random_jittering(pc, jitter_scale=0.01):
        noise = np.random.normal(0, jitter_scale, pc.shape)
        return (pc + noise).astype(np.float32)

    @staticmethod
    def random_permutation(pc):
        return pc[np.random.permutation(pc.shape[0])].astype(np.float32)

    def augment(self, pc):
        if np.random.rand() > 0.5: pc = self.random_rotation(pc)
        if np.random.rand() > 0.5: pc = self.random_scaling(pc)
        if np.random.rand() > 0.5: pc = self.random_translation(pc)
        if np.random.rand() > 0.5: pc = self.random_jittering(pc)
        pc = self.random_permutation(pc)
        return pc


# -----------------------------
# DATASET
# -----------------------------
class ModelNet10Dataset(Dataset):
    def __init__(self, root_dir, split='train', num_points=2048, augment=False):
        self.root_dir = root_dir
        self.split = split
        self.num_points = num_points
        self.augment = augment
        self.augmentation = PointCloudAugmentation(num_points)

        # Detect class 
        self.classes = sorted([d for d in os.listdir(os.path.join(root_dir)) 
                               if os.path.isdir(os.path.join(root_dir, d))])
        self.class_to_idx = {c:i for i,c in enumerate(self.classes)}

        self.data = []
        self.labels = []
        self._load_data()

    def _load_data(self):
        for cls in self.classes:
            class_dir = os.path.join(self.root_dir, cls, self.split)
            if not os.path.exists(class_dir):
                print(f"⚠️  Clase no encontrada: {class_dir}")
                continue
            for f in os.listdir(class_dir):
                if f.endswith('.off'):
                    self.data.append(os.path.join(class_dir, f))
                    self.labels.append(self.class_to_idx[cls])
        print(f"✔️  {len(self.data)} samples cargados desde {self.split}")

    def _load_mesh_and_sample(self, mesh_path):
        try:
            mesh = trimesh.load(mesh_path)
            points, _ = trimesh.sample.sample_surface(mesh, self.num_points)
            # NormalizaTión
            points -= np.mean(points, axis=0)
            max_dist = np.max(np.linalg.norm(points, axis=1))
            if max_dist > 0:
                points /= max_dist
            points = self._resample_pointcloud(points, self.num_points)
            return np.ascontiguousarray(points, dtype=np.float32)
        except Exception as e:
            print(f"⚠️ Error al cargar mesh {mesh_path}: {e}")
            return np.random.randn(self.num_points,3).astype(np.float32)

    def _resample_pointcloud(self, pc, num_points):
        if pc.shape[0] > num_points:
            indices = np.random.choice(pc.shape[0], num_points, replace=False)
            pc = pc[indices, :]
        elif pc.shape[0] < num_points:
            indices = np.random.choice(pc.shape[0], num_points - pc.shape[0], replace=True)
            pc = np.concatenate([pc, pc[indices, :]], axis=0)
        return pc

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        pc = self._load_mesh_and_sample(self.data[idx])
        label = self.labels[idx]
        if self.augment:
            pc = self.augmentation.augment(pc)
        pc = np.ascontiguousarray(pc)
        return torch.from_numpy(pc).float(), label


# -----------------------------
# DOWNLOAD DATASET
# -----------------------------
def download_modelnet10(root_dir):
    url = "http://3dvision.princeton.edu/projects/2014/3DShapeNets/ModelNet10.zip"
    filepath = os.path.join(root_dir, "ModelNet10.zip")
    if os.path.exists(os.path.join(root_dir, "ModelNet10")):
        print("Dataset ya existe!")
        return
    os.makedirs(root_dir, exist_ok=True)
    print(f"Descargando ModelNet10 desde {url}...")
    urllib.request.urlretrieve(url, filepath)
    print("Extrayendo...")
    with zipfile.ZipFile(filepath, 'r') as zip_ref:
        zip_ref.extractall(root_dir)
    print("¡Extracción completa!")
    os.remove(filepath)


# -----------------------------
# CREATE DATALOADERS
# -----------------------------
def create_dataloaders(root_dir='./data/modelnet10',
                       num_points=2048,
                       batch_size=32,
                       validation_split=0.2,
                       seed=42,
                       num_workers=0):
    dataset_root = os.path.join(root_dir, 'ModelNet10')
    if not os.path.exists(dataset_root):
        download_modelnet10(root_dir)

    full_dataset = ModelNet10Dataset(root_dir=dataset_root, split='train',
                                     num_points=num_points, augment=True)
    train_size = int(len(full_dataset) * (1 - validation_split))
    val_size = len(full_dataset) - train_size

    torch.manual_seed(seed)
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

    test_dataset = ModelNet10Dataset(root_dir=dataset_root, split='test',
                                     num_points=num_points, augment=False)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers)

    return train_loader, val_loader, test_loader
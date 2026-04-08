"""
Utility functions for point cloud classification.
"""

import numpy as np
import torch
import os
import json
from pathlib import Path
from datetime import datetime
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend


def ensure_dir(directory):
    """Create directory if it doesn't exist."""
    Path(directory).mkdir(parents=True, exist_ok=True)


def set_seed(seed=42):
    """Set random seed for reproducibility."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(device_name='cuda'):
    """Get torch device."""
    if device_name == 'cuda' and torch.cuda.is_available():
        return torch.device('cuda')
    return torch.device('cpu')


def count_parameters(model):
    """Count trainable parameters in model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_checkpoint(model, optimizer, epoch, accuracy, filepath):
    """Save model checkpoint."""
    ensure_dir(os.path.dirname(filepath))
    checkpoint = {
        'epoch': epoch,
        'model_state': model.state_dict(),
        'optimizer_state': optimizer.state_dict(),
        'accuracy': accuracy,
        'timestamp': datetime.now().isoformat()
    }
    torch.save(checkpoint, filepath)
    print(f"Checkpoint saved to {filepath}")


def load_checkpoint(model, optimizer, filepath, device):
    """Load model checkpoint."""
    checkpoint = torch.load(filepath, map_location=device)
    model.load_state_dict(checkpoint['model_state'])
    optimizer.load_state_dict(checkpoint['optimizer_state'])
    epoch = checkpoint['epoch']
    accuracy = checkpoint['accuracy']
    print(f"Loaded checkpoint from {filepath} (epoch {epoch}, acc {accuracy:.4f})")
    return model, optimizer, epoch, accuracy


def plot_point_clouds(point_clouds, titles, output_path):
    """Plot point clouds and save as image."""
    num_clouds = len(point_clouds)
    fig = plt.figure(figsize=(4*num_clouds, 4))
    
    for idx, (pc, title) in enumerate(zip(point_clouds, titles)):
        ax = fig.add_subplot(1, num_clouds, idx+1, projection='3d')
        
        if isinstance(pc, torch.Tensor):
            pc = pc.cpu().numpy()
        
        ax.scatter(pc[:, 0], pc[:, 1], pc[:, 2], c=pc[:, 2], cmap='viridis', s=1)
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.set_title(title)
    
    plt.tight_layout()
    ensure_dir(os.path.dirname(output_path))
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved visualization to {output_path}")


def plot_training_history(history, output_path):
    """Plot training history (loss and accuracy curves)."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    # Loss plot
    axes[0].plot(history['train_loss'], label='Train Loss', linewidth=2)
    axes[0].plot(history['val_loss'], label='Validation Loss', linewidth=2)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training and Validation Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Accuracy plot
    axes[1].plot(history['train_acc'], label='Train Accuracy', linewidth=2)
    axes[1].plot(history['val_acc'], label='Validation Accuracy', linewidth=2)
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].set_title('Training and Validation Accuracy')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    ensure_dir(os.path.dirname(output_path))
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved training history to {output_path}")


def save_json(data, filepath):
    """Save data as JSON."""
    ensure_dir(os.path.dirname(filepath))
    with open(filepath, 'w') as f:
        json.dump(data, f, indent=2)
    print(f"Saved JSON to {filepath}")


def load_json(filepath):
    """Load data from JSON."""
    with open(filepath, 'r') as f:
        return json.load(f)


def compute_metrics(predictions, targets):
    """Compute accuracy metrics."""
    predictions = np.array(predictions)
    targets = np.array(targets)
    
    # Overall accuracy
    overall_acc = np.mean(predictions == targets)
    
    # Per-class accuracy
    num_classes = len(np.unique(targets))
    per_class_acc = {}
    
    for class_id in range(num_classes):
        mask = targets == class_id
        if mask.sum() > 0:
            per_class_acc[class_id] = np.mean(predictions[mask] == targets[mask])
        else:
            per_class_acc[class_id] = 0.0
    
    return overall_acc, per_class_acc


def format_metrics(overall_acc, per_class_acc, class_names=None):
    """Format metrics for display."""
    output = f"\nOverall Accuracy: {overall_acc:.4f} ({overall_acc*100:.2f}%)\n"
    output += "\nPer-Class Accuracy:\n"
    
    for class_id, acc in per_class_acc.items():
        class_name = class_names[class_id] if class_names else f"Class {class_id}"
        output += f"  {class_name}: {acc:.4f} ({acc*100:.2f}%)\n"
    
    return output


def normalize_point_cloud(point_cloud):
    """Normalize point cloud to unit sphere."""
    if isinstance(point_cloud, torch.Tensor):
        point_cloud = point_cloud.numpy()
    
    # Center
    center = np.mean(point_cloud, axis=0)
    point_cloud = point_cloud - center
    
    # Scale
    max_dist = np.max(np.sqrt(np.sum(point_cloud**2, axis=1)))
    point_cloud = point_cloud / max_dist
    
    return point_cloud


class AverageMeter:
    """Compute and store the average and current value."""
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


class ProgressTracker:
    """Track training progress."""
    
    def __init__(self, total_epochs):
        self.total_epochs = total_epochs
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'train_acc': [],
            'val_acc': []
        }
    
    def update(self, train_loss, val_loss, train_acc, val_acc):
        self.history['train_loss'].append(train_loss)
        self.history['val_loss'].append(val_loss)
        self.history['train_acc'].append(train_acc)
        self.history['val_acc'].append(val_acc)
    
    def get_history(self):
        return self.history

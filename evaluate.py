"""
Evaluation and visualization utilities for model results.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import matplotlib
matplotlib.use('Agg')
import os
from tqdm import tqdm

from utils import ensure_dir, plot_point_clouds, normalize_point_cloud
from dataloader import ModelNet10Dataset


class ResultVisualizer:
    """Visualize model predictions and results."""
    
    def __init__(self, model, test_dataset, device, output_dir='./outputs'):
        """
        Initialize visualizer.
        
        Args:
            model: trained model
            test_dataset: test dataset
            device: torch device
            output_dir: directory to save visualizations
        """
        self.model = model.to(device)
        self.test_dataset = test_dataset
        self.device = device
        self.output_dir = output_dir
        ensure_dir(output_dir)
        
        self.classes = ModelNet10Dataset.CLASSES
    
    def visualize_predictions(self, num_samples=10):
        """
        Visualize predictions for samples from each class.
        
        Args:
            num_samples: number of samples per class
        """
        self.model.eval()
        
        # Select one sample from each class
        class_indices = {class_id: [] for class_id in range(len(self.classes))}
        
        for idx in range(len(self.test_dataset)):
            label = self.test_dataset.labels[idx]
            if len(class_indices[label]) < num_samples:
                class_indices[label].append(idx)
        
        print("Generating prediction visualizations...")
        
        for class_id in range(len(self.classes)):
            for sample_idx, dataset_idx in enumerate(class_indices[class_id]):
                if sample_idx >= num_samples:
                    break
                
                # Get sample
                point_cloud, label = self.test_dataset[dataset_idx]
                
                # Predict
                with torch.no_grad():
                    point_cloud_batch = point_cloud.unsqueeze(0).to(self.device)
                    output = self.model(point_cloud_batch)
                    probs = torch.softmax(output, dim=1)[0]
                    pred_label = torch.argmax(probs).item()
                
                # Get top 3 predictions
                top_probs, top_indices = torch.topk(probs, 3)
                
                # Visualize
                self._save_prediction_visualization(
                    point_cloud.numpy(),
                    label,
                    pred_label,
                    top_indices.cpu().numpy(),
                    top_probs.cpu().numpy(),
                    sample_idx
                )
    
    def _save_prediction_visualization(self, point_cloud, true_label, 
                                       pred_label, top_indices, top_probs, sample_idx):
        """Save visualization of a single prediction."""
        fig = plt.figure(figsize=(12, 5))
        
        # Plot point cloud
        ax = fig.add_subplot(121, projection='3d')
        ax.scatter(point_cloud[:, 0], point_cloud[:, 1], point_cloud[:, 2],
                  c=point_cloud[:, 2], cmap='viridis', s=1)
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.set_title(f'Point Cloud - True: {self.classes[true_label]}')
        
        # Plot predictions
        ax2 = fig.add_subplot(122)
        ax2.axis('off')
        
        text = f"True Label: {self.classes[true_label]}\n\n"
        text += f"Predicted Label: {self.classes[pred_label]}\n\n"
        text += "Top 3 Predictions:\n"
        
        for rank, (idx, prob) in enumerate(zip(top_indices, top_probs), 1):
            text += f"{rank}. {self.classes[idx]}: {prob:.4f}\n"
        
        ax2.text(0.1, 0.5, text, fontsize=11, verticalalignment='center',
                family='monospace', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        filename = f"{self.classes[true_label]}_sample_{sample_idx}.png"
        filepath = os.path.join(self.output_dir, 'predictions', filename)
        ensure_dir(os.path.dirname(filepath))
        
        plt.tight_layout()
        plt.savefig(filepath, dpi=100, bbox_inches='tight')
        plt.close()
    
    def visualize_augmentations(self):
        """Visualize data augmentations."""
        from dataloader import PointCloudAugmentation
        
        print("Generating augmentation visualizations...")
        
        # Get a sample point cloud
        point_cloud, label = self.test_dataset[0]
        point_cloud_np = point_cloud.numpy()
        
        augmentor = PointCloudAugmentation()
        
        # Augmentation configurations
        augmentations = {
            'rotation': [augmentor.random_rotation(point_cloud_np) for _ in range(2)],
            'scaling': [augmentor.random_scaling(point_cloud_np) for _ in range(2)],
            'translation': [augmentor.random_translation(point_cloud_np) for _ in range(2)],
            'jittering': [augmentor.random_jittering(point_cloud_np) for _ in range(2)],
            'dropping': [augmentor.random_dropping(point_cloud_np) for _ in range(2)],
        }
        
        # Visualize each augmentation
        for aug_name, aug_samples in augmentations.items():
            fig = plt.figure(figsize=(14, 4))
            
            # Original
            ax = fig.add_subplot(131, projection='3d')
            ax.scatter(point_cloud_np[:, 0], point_cloud_np[:, 1], point_cloud_np[:, 2],
                      c=point_cloud_np[:, 2], cmap='viridis', s=1)
            ax.set_title('Original')
            ax.set_xlabel('X')
            ax.set_ylabel('Y')
            ax.set_zlabel('Z')
            
            # Augmented samples
            for idx, sample in enumerate(aug_samples):
                ax = fig.add_subplot(1, 3, idx+2, projection='3d')
                ax.scatter(sample[:, 0], sample[:, 1], sample[:, 2],
                          c=sample[:, 2], cmap='viridis', s=1)
                ax.set_title(f'{aug_name.capitalize()} {idx+1}')
                ax.set_xlabel('X')
                ax.set_ylabel('Y')
                ax.set_zlabel('Z')
            
            plt.tight_layout()
            filepath = os.path.join(self.output_dir, 'augmentations', f'{aug_name}.png')
            ensure_dir(os.path.dirname(filepath))
            plt.savefig(filepath, dpi=100, bbox_inches='tight')
            plt.close()
    
    def visualize_confidence_distribution(self, predictions, probabilities):
        """Visualize prediction confidence distribution."""
        max_probs = np.max(probabilities, axis=1)
        
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.hist(max_probs, bins=30, edgecolor='black', alpha=0.7)
        ax.set_xlabel('Maximum Prediction Probability')
        ax.set_ylabel('Frequency')
        ax.set_title('Distribution of Prediction Confidence')
        ax.grid(True, alpha=0.3)
        
        filepath = os.path.join(self.output_dir, 'confidence_distribution.png')
        ensure_dir(os.path.dirname(filepath))
        plt.savefig(filepath, dpi=100, bbox_inches='tight')
        plt.close()


class PerformanceAnalyzer:
    """Analyze model performance."""
    
    def __init__(self, predictions, targets, class_names, output_dir='./outputs'):
        """
        Initialize analyzer.
        
        Args:
            predictions: predicted labels
            targets: ground truth labels
            class_names: list of class names
            output_dir: directory to save analysis
        """
        self.predictions = np.array(predictions)
        self.targets = np.array(targets)
        self.class_names = class_names
        self.output_dir = output_dir
        ensure_dir(output_dir)
    
    def analyze_per_class_performance(self):
        """Analyze per-class performance."""
        num_classes = len(self.class_names)
        
        results = {
            'strengths': {},
            'weaknesses': {}
        }
        
        for class_id in range(num_classes):
            mask = self.targets == class_id
            if mask.sum() == 0:
                continue
            
            class_preds = self.predictions[mask]
            class_targets = self.targets[mask]
            
            accuracy = np.mean(class_preds == class_targets)
            
            results['strengths' if accuracy > 0.85 else 'weaknesses'][class_id] = {
                'name': self.class_names[class_id],
                'accuracy': accuracy,
                'samples': mask.sum()
            }
        
        return results
    
    def visualize_confusion_matrix(self):
        """Visualize confusion matrix."""
        from sklearn.metrics import confusion_matrix
        
        cm = confusion_matrix(self.targets, self.predictions)
        
        fig, ax = plt.subplots(figsize=(12, 10))
        
        im = ax.imshow(cm, interpolation='nearest', cmap='Blues')
        plt.colorbar(im, ax=ax)
        
        ax.set_xlabel('Predicted Label')
        ax.set_ylabel('True Label')
        ax.set_title('Confusion Matrix')
        
        tick_marks = np.arange(len(self.class_names))
        ax.set_xticks(tick_marks)
        ax.set_yticks(tick_marks)
        ax.set_xticklabels(self.class_names, rotation=45, ha='right')
        ax.set_yticklabels(self.class_names)
        
        # Add text annotations
        for i in range(len(self.class_names)):
            for j in range(len(self.class_names)):
                ax.text(j, i, cm[i, j], ha='center', va='center',
                       color='white' if cm[i, j] > cm.max() / 2 else 'black')
        
        plt.tight_layout()
        filepath = os.path.join(self.output_dir, 'confusion_matrix.png')
        ensure_dir(os.path.dirname(filepath))
        plt.savefig(filepath, dpi=100, bbox_inches='tight')
        plt.close()
    
    def print_performance_summary(self):
        """Print performance summary."""
        print("\n" + "="*50)
        print("PERFORMANCE ANALYSIS")
        print("="*50)
        
        overall_acc = np.mean(self.predictions == self.targets)
        print(f"\nOverall Accuracy: {overall_acc:.4f} ({overall_acc*100:.2f}%)")
        
        print("\nPer-Class Accuracy:")
        for class_id, class_name in enumerate(self.class_names):
            mask = self.targets == class_id
            if mask.sum() > 0:
                acc = np.mean(self.predictions[mask] == self.targets[mask])
                print(f"  {class_name:15s}: {acc:.4f} ({acc*100:.2f}%)")

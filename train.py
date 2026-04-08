"""
Training logic for point cloud classification.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR
from tqdm import tqdm
import os

from utils import (AverageMeter, save_checkpoint, load_checkpoint, 
                   plot_training_history, ProgressTracker, format_metrics, 
                   compute_metrics, ensure_dir)


class Trainer:
    """Trainer class for point cloud classification."""
    
    def __init__(self, model, train_loader, val_loader, device, 
                 learning_rate=0.001, weight_decay=0.0001):
        """
        Initialize trainer.
        
        Args:
            model: neural network model
            train_loader: training data loader
            val_loader: validation data loader
            device: torch device
            learning_rate: initial learning rate
            weight_decay: L2 regularization
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(model.parameters(), 
                                    lr=learning_rate,
                                    weight_decay=weight_decay)
        self.scheduler = CosineAnnealingLR(self.optimizer, T_max=100, eta_min=0.00001)
        
        self.best_val_acc = 0.0
        self.progress_tracker = None
    
    def train_epoch(self):
        """Train for one epoch."""
        self.model.train()
        
        loss_meter = AverageMeter()
        acc_meter = AverageMeter()
        
        pbar = tqdm(self.train_loader, desc='Train')
        
        for point_clouds, labels in pbar:
            point_clouds = point_clouds.to(self.device)
            labels = labels.to(self.device)
            
            # Forward pass
            outputs = self.model(point_clouds)
            loss = self.criterion(outputs, labels)
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            # Update metrics
            batch_size = point_clouds.size(0)
            loss_meter.update(loss.item(), batch_size)
            
            _, predictions = torch.max(outputs, 1)
            accuracy = (predictions == labels).float().mean()
            acc_meter.update(accuracy.item(), batch_size)
            
            pbar.set_postfix({'loss': loss_meter.avg, 'acc': acc_meter.avg})
        
        return loss_meter.avg, acc_meter.avg
    
    def validate(self):
        """Validate on validation set."""
        self.model.eval()
        
        loss_meter = AverageMeter()
        acc_meter = AverageMeter()
        
        with torch.no_grad():
            pbar = tqdm(self.val_loader, desc='Validation')
            
            for point_clouds, labels in pbar:
                point_clouds = point_clouds.to(self.device)
                labels = labels.to(self.device)
                
                outputs = self.model(point_clouds)
                loss = self.criterion(outputs, labels)
                
                batch_size = point_clouds.size(0)
                loss_meter.update(loss.item(), batch_size)
                
                _, predictions = torch.max(outputs, 1)
                accuracy = (predictions == labels).float().mean()
                acc_meter.update(accuracy.item(), batch_size)
                
                pbar.set_postfix({'loss': loss_meter.avg, 'acc': acc_meter.avg})
        
        return loss_meter.avg, acc_meter.avg
    
    def train(self, num_epochs, checkpoint_dir='./checkpoints'):
        """
        Train model for multiple epochs.
        
        Args:
            num_epochs: number of training epochs
            checkpoint_dir: directory to save checkpoints
        
        Returns:
            Training history dictionary
        """
        self.progress_tracker = ProgressTracker(num_epochs)
        ensure_dir(checkpoint_dir)
        
        print(f"Training on {self.device}")
        
        for epoch in range(1, num_epochs + 1):
            print(f"\nEpoch {epoch}/{num_epochs}")
            
            # Train
            train_loss, train_acc = self.train_epoch()
            
            # Validate
            val_loss, val_acc = self.validate()
            
            # Update progress
            self.progress_tracker.update(train_loss, val_loss, train_acc, val_acc)
            
            # Learning rate scheduling
            self.scheduler.step()
            
            # Save checkpoint
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                checkpoint_path = os.path.join(checkpoint_dir, 'best_model.pt')
                save_checkpoint(self.model, self.optimizer, epoch, val_acc, checkpoint_path)
                print(f"New best accuracy: {val_acc:.4f}")
            
            # Print summary
            print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
            print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
        
        return self.progress_tracker.get_history()


class Tester:
    """Tester class for model evaluation."""
    
    def __init__(self, model, test_loader, device):
        """
        Initialize tester.
        
        Args:
            model: neural network model
            test_loader: test data loader
            device: torch device
        """
        self.model = model.to(device)
        self.test_loader = test_loader
        self.device = device
    
    def test(self):
        """
        Test model on test set.
        
        Returns:
            predictions: predicted class indices
            targets: ground truth class indices
            probabilities: prediction probabilities
        """
        self.model.eval()
        
        predictions = []
        targets = []
        probabilities = []
        
        print(f"Testing on {self.device}")
        
        with torch.no_grad():
            pbar = tqdm(self.test_loader, desc='Testing')
            
            for point_clouds, labels in pbar:
                point_clouds = point_clouds.to(self.device)
                labels = labels.to(self.device)
                
                outputs = self.model(point_clouds)
                probs = torch.softmax(outputs, dim=1)
                
                _, preds = torch.max(outputs, 1)
                
                predictions.extend(preds.cpu().numpy())
                targets.extend(labels.cpu().numpy())
                probabilities.extend(probs.cpu().numpy())
        
        return predictions, targets, probabilities
    
    def get_metrics(self, predictions, targets, class_names=None):
        """
        Compute metrics.
        
        Returns:
            overall_acc: overall accuracy
            per_class_acc: per-class accuracy dictionary
        """
        overall_acc, per_class_acc = compute_metrics(predictions, targets)
        
        # Print metrics
        print(format_metrics(overall_acc, per_class_acc, class_names))
        
        return overall_acc, per_class_acc

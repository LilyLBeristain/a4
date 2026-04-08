"""
Main driver script for 3D Point Cloud Classification.
"""

import argparse
import os
import torch
from pathlib import Path

from model import CustomPointNet, PointNetClassification
from dataloader import create_dataloaders, ModelNet10Dataset
from train import Trainer, Tester
from evaluate import ResultVisualizer, PerformanceAnalyzer
from utils import (set_seed, get_device, ensure_dir, count_parameters,
                   plot_training_history, save_json, load_checkpoint)


def parse_arguments():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description='3D Point Cloud Classification'
    )
    
    # Mode
    parser.add_argument('--mode', type=str, default='train',
                       choices=['train', 'test', 'visualize'],
                       help='Operation mode')
    
    # Model parameters
    parser.add_argument('--model', type=str, default='custom',
                       choices=['custom', 'simple'],
                       help='Model architecture')
    
    # Training parameters
    parser.add_argument('--epochs', type=int, default=100,
                       help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size')
    parser.add_argument('--learning_rate', type=float, default=0.001,
                       help='Initial learning rate')
    parser.add_argument('--weight_decay', type=float, default=0.0001,
                       help='Weight decay for optimizer')
    
    # Data parameters
    parser.add_argument('--num_points', type=int, default=2048,
                       help='Number of points to sample from each mesh')
    parser.add_argument('--validation_split', type=float, default=0.2,
                       help='Fraction of training data for validation')
    parser.add_argument('--data_dir', type=str, default='./data',
                       help='Directory containing dataset')
    
    # Directories
    parser.add_argument('--checkpoint_dir', type=str, default='./checkpoints',
                       help='Directory to save model checkpoints')
    parser.add_argument('--checkpoint_path', type=str, default=None,
                       help='Path to pre-trained model checkpoint')
    parser.add_argument('--output_dir', type=str, default='./outputs',
                       help='Directory for output visualizations')
    parser.add_argument('--log_dir', type=str, default='./logs',
                       help='Directory for training logs')
    
    # System parameters
    parser.add_argument('--device', type=str, default='cuda',
                       choices=['cuda', 'cpu'],
                       help='Device to use for training')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    parser.add_argument('--num_workers', type=int, default=4,
                       help='Number of data loading workers')
    
    return parser.parse_args()


def create_model(args, device):
    """Create model."""
    if args.model == 'custom':
        model = CustomPointNet(num_classes=10, num_points=args.num_points)
    else:
        model = PointNetClassification(num_classes=10)
    
    print(f"\nModel: {args.model.upper()}")
    print(f"Total parameters: {count_parameters(model)}")
    
    return model


def train_model(args):
    """Train model."""
    print("\n" + "="*50)
    print("TRAINING MODE")
    print("="*50)
    
    # Setup
    set_seed(args.seed)
    device = get_device(args.device)
    ensure_dir(args.checkpoint_dir)
    ensure_dir(args.log_dir)
    
    # Create dataloaders
    print("\nLoading dataset...")
    train_loader, val_loader, test_loader = create_dataloaders(
        root_dir=args.data_dir,
        num_points=args.num_points,
        batch_size=args.batch_size,
        validation_split=args.validation_split,
        num_workers=args.num_workers,
        seed=args.seed
    )
    
    # Create model
    model = create_model(args, device)
    
    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay
    )
    
    # Train
    print(f"\nTraining for {args.epochs} epochs...")
    history = trainer.train(
        num_epochs=args.epochs,
        checkpoint_dir=args.checkpoint_dir
    )
    
    # Save history
    save_json(history, os.path.join(args.log_dir, 'training_history.json'))
    plot_training_history(history, os.path.join(args.output_dir, 'training_history.png'))
    
    # Test on test set
    print("\n" + "="*50)
    print("TESTING ON TEST SET")
    print("="*50)
    
    best_checkpoint_path = os.path.join(args.checkpoint_dir, 'best_model.pt')
    model, _, _, _ = load_checkpoint(model, trainer.optimizer, best_checkpoint_path, device)
    
    tester = Tester(model, test_loader, device)
    predictions, targets, probabilities = tester.test()
    
    overall_acc, per_class_acc = tester.get_metrics(
        predictions, targets,
        class_names=ModelNet10Dataset.CLASSES
    )
    
    # Save results
    results = {
        'overall_accuracy': float(overall_acc),
        'per_class_accuracy': {int(k): float(v) for k, v in per_class_acc.items()},
        'num_test_samples': len(targets),
        'model_architecture': args.model
    }
    save_json(results, os.path.join(args.log_dir, 'test_results.json'))


def test_model(args):
    """Test model with pre-trained checkpoint."""
    print("\n" + "="*50)
    print("TESTING MODE")
    print("="*50)
    
    if args.checkpoint_path is None:
        print("Error: --checkpoint_path required for test mode")
        return
    
    # Setup
    set_seed(args.seed)
    device = get_device(args.device)
    
    # Load dataloaders
    print("\nLoading dataset...")
    _, _, test_loader = create_dataloaders(
        root_dir=args.data_dir,
        num_points=args.num_points,
        batch_size=args.batch_size,
        validation_split=args.validation_split,
        num_workers=args.num_workers,
        seed=args.seed
    )
    
    # Create model
    model = create_model(args, device)
    
    # Load checkpoint
    print(f"\nLoading checkpoint from {args.checkpoint_path}")
    optimizer = torch.optim.Adam(model.parameters())
    model, optimizer, epoch, acc = load_checkpoint(
        model, optimizer, args.checkpoint_path, device
    )
    
    # Test
    tester = Tester(model, test_loader, device)
    predictions, targets, probabilities = tester.test()
    
    overall_acc, per_class_acc = tester.get_metrics(
        predictions, targets,
        class_names=ModelNet10Dataset.CLASSES
    )
    
    # Performance analysis
    analyzer = PerformanceAnalyzer(
        predictions, targets,
        ModelNet10Dataset.CLASSES,
        output_dir=args.output_dir
    )
    analyzer.visualize_confusion_matrix()
    analyzer.print_performance_summary()


def visualize_results(args):
    """Generate visualizations."""
    print("\n" + "="*50)
    print("VISUALIZATION MODE")
    print("="*50)
    
    if args.checkpoint_path is None:
        print("Error: --checkpoint_path required for visualization mode")
        return
    
    # Setup
    set_seed(args.seed)
    device = get_device(args.device)
    ensure_dir(args.output_dir)
    
    # Load dataset
    print("\nLoading dataset...")
    dataset_root = os.path.join(args.data_dir, 'modelnet10', 'ModelNet10')
    test_dataset = ModelNet10Dataset(
        root_dir=dataset_root,
        split='test',
        num_points=args.num_points,
        augment=False
    )
    
    # Create model
    model = create_model(args, device)
    
    # Load checkpoint
    print(f"\nLoading checkpoint from {args.checkpoint_path}")
    optimizer = torch.optim.Adam(model.parameters())
    model, optimizer, epoch, acc = load_checkpoint(
        model, optimizer, args.checkpoint_path, device
    )
    
    # Visualize
    visualizer = ResultVisualizer(model, test_dataset, device, args.output_dir)
    
    print("\nGenerating visualizations...")
    visualizer.visualize_predictions(num_samples=10)
    visualizer.visualize_augmentations()
    
    # Get predictions for confidence distribution
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=args.batch_size, shuffle=False
    )
    tester = Tester(model, test_loader, device)
    predictions, targets, probabilities = tester.test()
    
    visualizer.visualize_confidence_distribution(predictions, probabilities)
    
    # Analyze performance
    analyzer = PerformanceAnalyzer(
        predictions, targets,
        ModelNet10Dataset.CLASSES,
        output_dir=args.output_dir
    )
    analyzer.visualize_confusion_matrix()
    analyzer.print_performance_summary()
    
    print(f"\nVisualizations saved to {args.output_dir}")


def main():
    """Main function."""
    args = parse_arguments()
    
    print("\n" + "="*50)
    print("3D POINT CLOUD CLASSIFICATION")
    print("="*50)
    
    if args.mode == 'train':
        train_model(args)
    elif args.mode == 'test':
        test_model(args)
    elif args.mode == 'visualize':
        visualize_results(args)
    
    print("\n" + "="*50)
    print("DONE")
    print("="*50 + "\n")


if __name__ == "__main__":
    main()

"""
Custom Point Cloud Classification Model inspired by PointNet.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class TransformNet(nn.Module):
    """
    Spatial Transformer Network for point clouds.
    Learns an affine transformation matrix.
    """
    
    def __init__(self, input_dim=3, output_dim=3):
        super(TransformNet, self).__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        
        self.conv1 = nn.Conv1d(input_dim, 64, 1)
        self.conv2 = nn.Conv1d(64, 128, 1)
        self.conv3 = nn.Conv1d(128, 1024, 1)
        
        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(128)
        self.bn3 = nn.BatchNorm1d(1024)
        
        self.fc1 = nn.Linear(1024, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, output_dim * output_dim)
        
        self.bn4 = nn.BatchNorm1d(512)
        self.bn5 = nn.BatchNorm1d(256)
    
    def forward(self, x):
        """
        Args:
            x: (batch_size, input_dim, num_points)
        
        Returns:
            Transformation matrix (batch_size, output_dim, output_dim)
        """
        batch_size = x.size(0)
        
        # Shared MLP
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        
        # Global feature
        x = torch.max(x, dim=2)[0]
        
        # FC layers
        x = F.relu(self.bn4(self.fc1(x)))
        x = F.relu(self.bn5(self.fc2(x)))
        x = self.fc3(x)
        
        # Initialize as identity matrix
        identity = torch.eye(self.output_dim, device=x.device).view(1, -1)
        identity = identity.repeat(batch_size, 1)
        x = x + identity
        
        x = x.view(batch_size, self.output_dim, self.output_dim)
        return x


class FeatureExtractionBlock(nn.Module):
    """
    Feature extraction block with residual connection.
    """
    
    def __init__(self, in_channels, out_channels, use_residual=False):
        super(FeatureExtractionBlock, self).__init__()
        self.use_residual = use_residual and (in_channels == out_channels)
        
        self.conv = nn.Conv1d(in_channels, out_channels, 1)
        self.bn = nn.BatchNorm1d(out_channels)
    
    def forward(self, x):
        """
        Args:
            x: (batch_size, in_channels, num_points)
        
        Returns:
            Feature map (batch_size, out_channels, num_points)
        """
        residual = x if self.use_residual else None
        
        x = self.conv(x)
        x = self.bn(x)
        x = F.relu(x)
        
        if residual is not None:
            x = x + residual
        
        return x


class CustomPointNet(nn.Module):
    """
    Custom Point Cloud Classification Network.
    
    Architecture inspired by PointNet with the following enhancements:
    1. Two spatial transformers (for points and features)
    2. Residual connections in feature extraction
    3. Multi-scale feature extraction
    4. Dropout for regularization
    5. Adaptive average pooling
    """
    
    def __init__(self, num_classes=10, num_points=2048, dropout_rate=0.3):
        super(CustomPointNet, self).__init__()
        
        self.num_classes = num_classes
        self.num_points = num_points
        
        # Input transformation (point transformation)
        self.point_transform = TransformNet(input_dim=3, output_dim=3)
        
        # Initial feature extraction
        self.feat1 = FeatureExtractionBlock(3, 64, use_residual=False)
        self.feat2 = FeatureExtractionBlock(64, 64, use_residual=True)
        
        # Feature transformation
        self.feature_transform = TransformNet(input_dim=64, output_dim=64)
        
        # Multi-scale feature extraction
        self.feat3 = FeatureExtractionBlock(64, 128, use_residual=False)
        self.feat4 = FeatureExtractionBlock(128, 256, use_residual=False)
        self.feat5 = FeatureExtractionBlock(256, 512, use_residual=True)
        self.feat6 = FeatureExtractionBlock(512, 1024, use_residual=False)
        
        # Global feature aggregation
        self.global_feat_channels = 1024
        
        # Classification head
        self.fc1 = nn.Linear(1024, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, num_classes)
        
        self.bn_fc1 = nn.BatchNorm1d(512)
        self.bn_fc2 = nn.BatchNorm1d(256)
        
        self.dropout = nn.Dropout(dropout_rate)
    
    def forward(self, x):
        """
        Forward pass through the network.
        
        Args:
            x: Point cloud (batch_size, num_points, 3)
        
        Returns:
            Logits (batch_size, num_classes)
        """
        batch_size = x.size(0)
        
        # Convert to (batch_size, 3, num_points)
        x = x.transpose(2, 1)
        
        # Input transformation
        transform_matrix = self.point_transform(x)
        x = torch.bmm(x.transpose(2, 1), transform_matrix).transpose(2, 1)
        
        # Initial feature extraction
        x = self.feat1(x)
        x = self.feat2(x)
        
        # Feature transformation
        feature_transform = self.feature_transform(x)
        x = torch.bmm(x.transpose(2, 1), feature_transform).transpose(2, 1)
        
        # Multi-scale features
        x = self.feat3(x)
        x = self.feat4(x)
        x = self.feat5(x)
        x = self.feat6(x)
        
        # Global feature aggregation via max pooling
        x = torch.max(x, dim=2)[0]  # (batch_size, 1024)
        
        # Classification head
        x = F.relu(self.bn_fc1(self.fc1(x)))
        x = self.dropout(x)
        x = F.relu(self.bn_fc2(self.fc2(x)))
        x = self.dropout(x)
        x = self.fc3(x)  # (batch_size, num_classes)
        
        return x


class PointNetClassification(nn.Module):
    """
    Simpler PointNet-style architecture for faster training.
    Can be used as alternative to CustomPointNet.
    """
    
    def __init__(self, num_classes=10, dropout_rate=0.3):
        super(PointNetClassification, self).__init__()
        
        # Feature extraction
        self.conv1 = nn.Conv1d(3, 64, 1)
        self.conv2 = nn.Conv1d(64, 128, 1)
        self.conv3 = nn.Conv1d(128, 256, 1)
        self.conv4 = nn.Conv1d(256, 512, 1)
        self.conv5 = nn.Conv1d(512, 1024, 1)
        
        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(128)
        self.bn3 = nn.BatchNorm1d(256)
        self.bn4 = nn.BatchNorm1d(512)
        self.bn5 = nn.BatchNorm1d(1024)
        
        # Classification head
        self.fc1 = nn.Linear(1024, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, num_classes)
        
        self.bn_fc1 = nn.BatchNorm1d(512)
        self.bn_fc2 = nn.BatchNorm1d(256)
        
        self.dropout = nn.Dropout(dropout_rate)
    
    def forward(self, x):
        """
        Args:
            x: (batch_size, num_points, 3)
        
        Returns:
            Logits (batch_size, num_classes)
        """
        # Convert to (batch_size, 3, num_points)
        x = x.transpose(2, 1)
        
        # Feature extraction
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = F.relu(self.bn4(self.conv4(x)))
        x = F.relu(self.bn5(self.conv5(x)))
        
        # Global max pooling
        x = torch.max(x, dim=2)[0]
        
        # Classification head
        x = F.relu(self.bn_fc1(self.fc1(x)))
        x = self.dropout(x)
        x = F.relu(self.bn_fc2(self.fc2(x)))
        x = self.dropout(x)
        x = self.fc3(x)
        
        return x


def test_model():
    """Test model architecture."""
    print("Testing CustomPointNet...")
    
    model = CustomPointNet(num_classes=10, num_points=2048)
    
    # Create dummy input
    x = torch.randn(4, 2048, 3)
    
    # Forward pass
    output = model(x)
    
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Total parameters: {sum(p.numel() for p in model.parameters())}")
    
    assert output.shape == (4, 10), "Output shape mismatch!"
    
    print("Model test passed!")


if __name__ == "__main__":
    test_model()

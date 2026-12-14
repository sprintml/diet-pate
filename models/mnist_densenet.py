import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

class DenseBlock(nn.Module):
    def __init__(self, in_channels, growth_rate, num_layers):
        """
        Create a dense block with specified number of layers for MNIST.
        
        Args:
            in_channels (int): Number of input channels
            growth_rate (int): Number of new feature maps created by each layer
            num_layers (int): Number of convolutional layers in the block
        """
        super(DenseBlock, self).__init__()
        
        self.layers = nn.ModuleList()
        current_channels = in_channels
        
        for _ in range(num_layers):
            # Batch Normalization -> ReLU -> Convolution pattern
            layer = nn.Sequential(
                nn.BatchNorm2d(current_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(current_channels, growth_rate, kernel_size=3, padding=1, bias=False)
            )
            self.layers.append(layer)
            current_channels += growth_rate
    
    def forward(self, x):
        """
        Forward pass for the dense block.
        Concatenates outputs of all previous layers as input to subsequent layers.
        """
        features = [x]
        for layer in self.layers:
            # Concatenate all previous features
            inputs = torch.cat(features, dim=1)
            # Pass through current layer
            output = layer(inputs)
            features.append(output)
        
        # Return concatenated features
        return torch.cat(features, dim=1)

class TransitionLayer(nn.Module):
    def __init__(self, in_channels, compression_factor=0.5):
        """
        Transition layer to reduce spatial and channel dimensions.
        
        Args:
            in_channels (int): Number of input channels
            compression_factor (float): Reduction factor for channels
        """
        super(TransitionLayer, self).__init__()
        
        out_channels = int(in_channels * compression_factor)
        
        self.transition = nn.Sequential(
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.AvgPool2d(kernel_size=2, stride=2)
        )
    
    def forward(self, x):
        return self.transition(x)

class MNISTDenseNet(nn.Module):
    def __init__(self, num_classes=10, growth_rate=12, block_layers=[4, 4, 4], 
                 init_channels=16, compression_factor=0.5):
        """
        DenseNet implementation for MNIST (single-channel input).
        
        Args:
            num_classes (int): Number of output classes
            growth_rate (int): Growth rate for dense blocks
            block_layers (list): Number of layers in each dense block
            init_channels (int): Initial convolution channels
            compression_factor (float): Channel reduction in transition layers
        """
        super(MNISTDenseNet, self).__init__()
        
        # Initial convolution (note: single input channel for MNIST)
        self.init_conv = nn.Conv2d(1, init_channels, kernel_size=3, padding=1, bias=False)
        
        # Dense blocks and transition layers
        current_channels = init_channels
        self.features = nn.ModuleList()
        
        for num_layers in block_layers:
            # Dense block
            dense_block = DenseBlock(current_channels, growth_rate, num_layers)
            self.features.append(dense_block)
            
            # Update channel count
            current_channels += growth_rate * num_layers
            
            # Transition layer (except after last block)
            if num_layers != block_layers[-1]:
                transition = TransitionLayer(current_channels, compression_factor)
                self.features.append(transition)
                current_channels = int(current_channels * compression_factor)
        
        # Global Average Pooling and Classification
        self.classifier = nn.Sequential(
            nn.BatchNorm2d(current_channels),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(current_channels, num_classes)
        )
    
    def forward(self, x):
        # Initial convolution
        x = self.init_conv(x)
        
        # Pass through dense blocks and transition layers
        for layer in self.features:
            x = layer(x)
        
        # Classification
        return self.classifier(x)
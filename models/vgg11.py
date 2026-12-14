import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()

        self.conv1 = nn.Conv2d(1, 64, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1)
        self.conv3 = nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1)
        self.conv4 = nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1)
        self.conv5 = nn.Conv2d(256, 512, kernel_size=3, stride=1, padding=1)
        self.conv6 = nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1)

        self.pool = nn.MaxPool2d(2, 2)  # 2x2 MaxPooling
        self.global_pool = nn.AdaptiveAvgPool2d(1)  # Global average pooling

        self.dropout = nn.Dropout(0.5)

        self.batchnorm1 = nn.BatchNorm2d(64)
        self.batchnorm2 = nn.BatchNorm2d(128)
        self.batchnorm3 = nn.BatchNorm2d(256)
        self.batchnorm4 = nn.BatchNorm2d(256)
        self.batchnorm5 = nn.BatchNorm2d(512)
        self.batchnorm6 = nn.BatchNorm2d(512)

        self.fc1 = nn.Linear(512, 4096)
        self.fc2 = nn.Linear(4096, 1024)
        self.fc3 = nn.Linear(1024, 10)  # 10 classes for MNIST

        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(self.parameters(), lr=0.001)

    def forward(self, x):
        x = self.pool(F.relu(self.batchnorm1(self.conv1(x))))  # (1,28,28) -> (64,14,14)
        x = self.pool(F.relu(self.batchnorm2(self.conv2(x))))  # (64,14,14) -> (128,7,7)

        x = F.relu(self.batchnorm3(self.conv3(x)))  # No Pooling (7x7)
        x = self.pool(F.relu(self.batchnorm4(self.conv4(x))))  # (256,7,7) -> (256,4,4)

        x = F.relu(self.batchnorm5(self.conv5(x)))  # No Pooling
        x = self.global_pool(F.relu(self.batchnorm6(self.conv6(x))))  # (512,4,4) -> (512,1,1)

        x = x.view(x.size(0), -1)  # Flatten (512)
        x = self.dropout(F.relu(self.fc1(x)))
        x = self.dropout(F.relu(self.fc2(x)))
        x = self.fc3(x)
        return x
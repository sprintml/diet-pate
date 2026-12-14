import torch
import torch.nn as nn
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.datasets import fetch_openml
from sklearn.preprocessing import StandardScaler
import torchvision
from torchvision import transforms, datasets
# PFL imports
from pfl.data import ArtificialFederatedDataset, get_data_sampler
from pfl.data.dataset import Dataset
from pfl.model.pytorch import PyTorchModel
from pfl.aggregate.simulate import SimulatedBackend
from pfl.algorithm import FederatedAveraging, NNAlgorithmParams
from pfl.callback.central_evaluation import CentralEvaluationCallback
from pfl.callback.aggregate_metrics_to_disk import AggregateMetricsToDisk
from pfl.hyperparam import NNTrainHyperParams, NNEvalHyperParams
from pfl.privacy import GaussianMechanism
from pfl.privacy import (PLDPrivacyAccountant, CentrallyAppliedPrivacyMechanism)
from pfl.metrics import Weighted, user_average
import models
from copy import deepcopy
import os
import argparse

# Create output directory
os.makedirs('pfl_training_metrics', exist_ok=True)

# Define a simple DNN model for MNIST

class ResNet10Model(nn.Module):
    def __init__(self, num_classes=1, pretrained=False):
        super().__init__()
        # Load ResNet18 backbone
        self.resnet = models.resnet.ResNet10()

        # Add sigmoid if binary classification

    def forward(self, x):  # pylint: disable=arguments-differ
        x = self.resnet(x)
        return x

    def loss(self, x, y, eval=False):
        self.eval() if eval else self.train()
 
        criterion = nn.CrossEntropyLoss(reduction="sum")
        y = torch.as_tensor(y, dtype=torch.long, device="cuda")  
        
        return criterion(self(x), y)

    def metrics(self, x, y):
        loss_value = self.loss(x, y, eval=True)
        num_samples = len(y)

        preds = self(x)

        preds = preds.argmax(dim=1)
        y = torch.as_tensor(y, dtype=torch.long, device="cuda")  

        correct = (preds == y).float().sum()

        return {
            "loss": Weighted(loss_value, num_samples),
            "accuracy": Weighted(correct, num_samples),
        }
    def eval(self):
        self.resnet.eval()


class ResNet18Model(nn.Module):
    def __init__(self, num_classes=1, pretrained=False):
        super().__init__()
        # Load ResNet18 backbone
        self.resnet = torchvision.models.resnet18(pretrained=pretrained, num_classes=num_classes)

        # Add sigmoid if binary classification

    def forward(self, x):  # pylint: disable=arguments-differ
        x = self.resnet(x)
        return x

    def loss(self, x, y, eval=False):
        self.eval() if eval else self.train()
 
        criterion = nn.CrossEntropyLoss(reduction="sum")
        y = torch.as_tensor(y, dtype=torch.long, device="cuda")  
        
        return criterion(self(x), y)

    def metrics(self, x, y):
        loss_value = self.loss(x, y, eval=True)
        num_samples = len(y)

        preds = self(x)

        preds = preds.argmax(dim=1)
        y = torch.as_tensor(y, dtype=torch.long, device="cuda")  

        correct = (preds == y).float().sum()

        return {
            "loss": Weighted(loss_value, num_samples),
            "accuracy": Weighted(correct, num_samples),
        }
    def eval(self):
        self.resnet.eval()
        
class ResNet9Model(nn.Module):
    def __init__(self, num_classes=1, pretrained=False):
        super().__init__()
        # Load ResNet18 backbone
        self.resnet = models.resnet.ResNet9()
        # Add sigmoid if binary classification

    def forward(self, x):  # pylint: disable=arguments-differ
        x = self.resnet(x)
        return x

    def loss(self, x, y, eval=False):
        self.eval() if eval else self.train()
 
        criterion = nn.CrossEntropyLoss(reduction="sum")
        y = torch.as_tensor(y, dtype=torch.long, device="cuda")  
        
        return criterion(self(x), y)

    def metrics(self, x, y):
        loss_value = self.loss(x, y, eval=True)
        num_samples = len(y)

        preds = self(x)

        preds = preds.argmax(dim=1)
        y = torch.as_tensor(y, dtype=torch.long, device="cuda")  

        correct = (preds == y).float().sum()

        return {
            "loss": Weighted(loss_value, num_samples),
            "accuracy": Weighted(correct, num_samples),
        }
    def eval(self):
        self.resnet.eval()


def load_cifar_data(n_samples=5000):
    """Load and preprocess MNIST data"""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.49421429, 0.4851314, 0.45040911), (0.24665252, 0.24289226, 0.26159238))
    ])
    
    train_dataset = datasets.CIFAR10(
        "/data", train=True, transform=transform
    )
    
    test_dataset = datasets.CIFAR10(
        "/data", train=False, transform=transform
    )
    
    return train_dataset, test_dataset


def main():
    
    print("Starting DP Federated Learning on CIFAR-10 with PFL")
    
    # Set random seeds for reproducibility
    np.random.seed(42)
    torch.manual_seed(42)
    
    cohort_size = 50  # Number of clients per round
    central_num_iterations = 50  # Number of federated rounds
    num_epochs = 2  # Local epochs per client
    
    
    # Load MNIST data
    train_dataset, test_dataset = load_cifar_data()
    
    # Convert numpy arrays to tensors properly
    X_train = torch.from_numpy(train_dataset.data).float()  # Shape: (50000, 32, 32, 3)
    X_train = X_train.permute(0, 3, 1, 2)  # Convert to (50000, 3, 32, 32) for PyTorch
    y_train = np.array(train_dataset.targets)
    
    X_val = torch.from_numpy(test_dataset.data).float()  # Shape: (10000, 32, 32, 3)  
    X_val = X_val.permute(0, 3, 1, 2)  # Convert to (10000, 3, 32, 32) for PyTorch
    y_val = np.array(test_dataset.targets)
    
    # Take subset
    # X_train, y_train = X_train, y_train[:4000]
    # X_val, y_val = X_val[:1000], y_val[:1000]
    print(f'Train data shape: X:{X_train.shape}, y:{y_train.shape}')
    print(f'Val data shape: X:{X_val.shape}, y:{y_val.shape}', flush=True)
    
    # Create data samplers
    train_data_sampler = get_data_sampler(sample_type="random", max_bound=len(X_train))
    val_data_sampler = get_data_sampler(sample_type="random", max_bound=len(X_val))
    
    
    # Create federated datasets with constant size per user
    sample_dataset_len = lambda: int(len(train_dataset) / cohort_size) #int(len(train_dataset) / cohort_size)  # Each federated client gets 50 samples
    
    train_federated_dataset = ArtificialFederatedDataset.from_slices(
        data=[X_train, y_train], 
        data_sampler=train_data_sampler,
        sample_dataset_len=sample_dataset_len,
    )
    
    val_federated_dataset = ArtificialFederatedDataset.from_slices(
        data=[X_val, y_val], 
        data_sampler=val_data_sampler,
        sample_dataset_len=sample_dataset_len,
    )
    
    # Create central validation dataset
    central_data = Dataset(raw_data=[X_val, y_val])
    
    # Create models
    n_features = X_train.shape[1]  # 784 for MNIST
    n_classes = len(np.unique(y_train))  # 10 for MNIST
    
    # PFL model
    # pfl_pytorch_model = ResNet18Model(num_classes=n_classes)
    
    pfl_pytorch_model = ResNet9Model(num_classes=n_classes)
    
    
    
    print(f'PFL model: \n{pfl_pytorch_model}')
    pfl_params = [p for p in pfl_pytorch_model.parameters() if p.requires_grad]
    
    central_learning_rate = 0.1
    
    pfl_model = PyTorchModel(
        model=pfl_pytorch_model,
        local_optimizer_create=torch.optim.SGD,
        central_optimizer=torch.optim.SGD(pfl_params, central_learning_rate)
    )
    
    
    # Set up federated learning parameters
    sampling_probability = cohort_size / (len(X_train) // 50)  # Approximate number of clients
    
    # Privacy parameters
    epsilon = 10.0
    delta = 1e-5
    clipping_bound = 1.0
    
    # Set up differential privacy
    pld_accountant = PLDPrivacyAccountant(
        num_compositions=central_num_iterations,  # Fixed: use central_num_iterations
        sampling_probability=sampling_probability,
        mechanism='gaussian',
        epsilon=epsilon,
        delta=delta
    )
    
    # Create Gaussian noise mechanism
    pld_gaussian_noise_mechanism = GaussianMechanism.from_privacy_accountant(
        accountant=pld_accountant, 
        clipping_bound=clipping_bound
    )
    
    # Wrap with central privacy mechanism
    pld_central_privacy = CentrallyAppliedPrivacyMechanism(pld_gaussian_noise_mechanism)
    postprocessors = [pld_central_privacy]
    
    # Create simulated backend
    pfl_simulated_backend = SimulatedBackend(
        training_data=train_federated_dataset,
        val_data=val_federated_dataset,
        postprocessors=postprocessors
    )
    
    # Training hyperparameters
    model_train_params = NNTrainHyperParams(
        local_learning_rate=0.01,  # Reduced learning rate for MNIST
        local_num_epochs=num_epochs,
        local_batch_size=16
    )
    
    # Evaluation hyperparameters (full-batch)
    model_eval_params = NNEvalHyperParams(local_batch_size=None)
    
    # Algorithm parameters
    evaluation_frequency = 5
    algorithm_params = NNAlgorithmParams(
        central_num_iterations=central_num_iterations,
        evaluation_frequency=evaluation_frequency,
        train_cohort_size=cohort_size,
        val_cohort_size=10  # Smaller validation cohort
    )
    
    # Callbacks for evaluation and metrics
    pfl_callbacks = [
        CentralEvaluationCallback(central_data, model_eval_params, evaluation_frequency),
        AggregateMetricsToDisk(output_path='pfl_training_metrics/metrics_cifar10.csv')
    ]
    
    # Run federated learning
    print("\nStarting Federated Learning with Differential Privacy...", flush=True)
    algorithm = FederatedAveraging()
    
    trained_pfl_model = algorithm.run(
        backend=pfl_simulated_backend,
        model=pfl_model,
        algorithm_params=algorithm_params,
        model_train_params=model_train_params,
        model_eval_params=model_eval_params,
        callbacks=pfl_callbacks,
        send_metrics_to_platform=True
    )
    
    print("\nFederated Learning completed!")
    print(f"Metrics saved to: pfl_training_metrics/metrics_cifar10.csv")
    
    # Evaluate final model
    print("\nEvaluating final model on validation set...")
    # trained_pfl_model.eval()
    with torch.no_grad():
        X_val_tensor = torch.FloatTensor(X_val).to("cuda")
        y_val_tensor = torch.LongTensor(y_val).to("cuda")

        outputs = trained_pfl_model._model(X_val_tensor)
        _, predicted = torch.max(outputs, 1)
        accuracy = (predicted == y_val_tensor).float().mean().item()
        
        print(f"Final Validation Accuracy: {accuracy:.4f}")

    return accuracy


if __name__ == "__main__":
    
    parser = argparse.ArgumentParser()

    parser.add_argument('--num_iterations', type=int, default=1)
    
    args = parser.parse_args()
    
    all_accuracies = []
    print(f"CIFAR10, {args}", flush=True)
    
    for i in range(args.num_iterations):
        accuracy = main()
        all_accuracies.append(accuracy)
    
    print(f"Average Accuracy: {np.mean(all_accuracies)} +- {np.std(all_accuracies)}")
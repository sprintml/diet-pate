"""
Scripts to get dataloaders for
MNIST, CIFAR10, etc.
"""
import torch.utils
import torch.utils.data
from utils import util, misc
from PIL import Image, ImageOps
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, ConcatDataset
import torchvision
import torchvision.transforms as transforms
from torch.utils.data.sampler import SubsetRandomSampler
from datasets import load_dataset
from sklearn.model_selection import train_test_split

from medmnist import TissueMNIST

LOG_DIR_DATA = "data"
LOG_DIR = ""
LOG_DIR_MODEL = ""

num_workers = 4

def getDataloaders(trainset, testset, valid_size, batch_size, num_workers):

    train_loader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, num_workers=num_workers, shuffle=True)
    valid_loader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, num_workers=num_workers)
    test_loader = torch.utils.data.DataLoader(testset, batch_size=batch_size, num_workers=num_workers)

    return train_loader, valid_loader, test_loader

class OrderedImageDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        """
        Args:
            root_dir (string): Directory with all the images.
            transform (callable, optional): Optional transform to be applied
                on an image sample.
        """
        self.root_dir = root_dir
        self.transform = transform
        
        # List all files in directory and sort them to ensure deterministic order
        self.image_files = sorted([
            f for f in os.listdir(root_dir)
            if os.path.isfile(os.path.join(root_dir, f)) and f.lower().endswith(('.png', '.jpg', '.jpeg'))
        ])
        
        self.image_files = self.image_files[:50000]
        
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        img_path = os.path.join(self.root_dir, self.image_files[idx])
        image = Image.open(img_path).convert("RGB")
        
        if self.transform:
            image = self.transform(image)
        
        return image, -1


################################################################
# Datasets
################################################################

#this code is partially taken from https://github.com/Piyush-555/GaussianDistillation/tree/main

#these datasets are for teacher training, they return three dataloaders, where the first data loader can be used as training data loader and the third as validation loader



class HistopathologicDataset(Dataset):
    def __init__(self, csv_file, img_dir, transform=None):
        self.labels = pd.read_csv(csv_file)
        self.img_dir = img_dir
        self.transform = transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        row = self.labels.iloc[idx]
        img_id = row["id"]
        label = int(row["label"])
        img_path = f"{self.img_dir}/{img_id}.tif"
        img = Image.open(img_path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label




class CheXpertDataset(Dataset):
    """
    PyTorch Dataset wrapper for CheXpert
    Target: Lung Opacity (or any specified label)
    Classes: 0=positive, 1=negative, 2=uncertain
    """
    
    def __init__(self, csv_path: str = "/data/CheXpert-v1.0-small/train.csv" , transform = None,
                 target_label: str = 'Lung Opacity', use_frontal_only: bool = True):
        """
        Args:
            csv_path: Path to train.csv or valid.csv
            transform: Image transformations
            target_label: Target condition (default: 'Lung Opacity')
            use_frontal_only: If True, only use frontal view X-rays
        """
        self.csv_path = csv_path
        self.base_path = os.path.join(LOG_DIR_DATA)
        self.transform = transform
        self.target_label = target_label
        
        self.base_path = os.path.join(LOG_DIR_DATA)
        
        # Load CSV
        df = pd.read_csv(csv_path)
        
        # Filter for frontal views only
        if use_frontal_only and 'Frontal/Lateral' in df.columns:
            df = df[df['Frontal/Lateral'] == 'Frontal'].reset_index(drop=True)
        
        # Process labels: 1.0->0 (positive), 0.0->1 (negative), -1.0->2 (uncertain)
        # Filter out NaN (not mentioned)
        if target_label not in df.columns:
            raise ValueError(f"Label '{target_label}' not found in dataset")
        
        # df = df[df[target_label].notna()].reset_index(drop=True)  # Remove NaN
        
        # Map labels
        df['label'] = 1  # Initialize
        df.loc[df[target_label] == 1.0, 'label'] = 0   # positive
        df.loc[df[target_label] == 0.0, 'label'] = 1   # negative
        df.loc[df[target_label] == -1.0, 'label'] = 2  # uncertain
        
        self.df = df
        self.num_classes = 3
        

        # Print statistics
        print(f"\nCheXpert Dataset loaded from: {csv_path}")
        print(f"Target label: {target_label}")
        print(f"Total samples: {len(self.df)}")
        print(f"Label distribution:")
        print(f"  Class 0 (Positive):  {(self.df['label'] == 0).sum()} ({(self.df['label'] == 0).sum()/len(self.df)*100:.2f}%)")
        print(f"  Class 1 (Negative):  {(self.df['label'] == 1).sum()} ({(self.df['label'] == 1).sum()/len(self.df)*100:.2f}%)")
        print(f"  Class 2 (Uncertain): {(self.df['label'] == 2).sum()} ({(self.df['label'] == 2).sum()/len(self.df)*100:.2f}%)")
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        
        # Load image
        img_path = row['Path']
        image = Image.open(os.path.join(self.base_path, img_path)).convert('RGB')
        
        # Apply transforms
        if self.transform:
            image = self.transform(image)
        
        # Get label
        label = int(row['label'])
        
        return image, label



def get_chexpert(batch_size, teacher_id, nb_teachers, csv_path="/data/CheXpert-v1.0-small/train.csv", valid_csv_path="/data/CheXpert-v1.0-small/valid.csv", 
                 target_label='Lung Opacity', num_workers=4):
    """
    Get CheXpert dataloaders for PATE training
    
    Args:
        batch_size: Batch size for training
        teacher_id: ID of the teacher (0 to nb_teachers-1)
        nb_teachers: Total number of teachers
        csv_path: Path to train.csv
        valid_csv_path: Path to valid.csv (if None, uses validation split from train)
        target_label: Target condition (default: 'Lung Opacity')
        num_workers: Number of workers for dataloader
    
    Returns:
        train_loader: Training dataloader for this teacher
        valid_loader: Validation dataloader (shared across teachers)
        test_loader: Test dataloader (same as valid_loader for CheXpert)
    """

    mean = [0.5064, 0.5064, 0.5064]
    std= [0.2866, 0.2866, 0.2866]

    transform_train = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    
    transform_test = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    
    # Load datasets
    trainset = CheXpertDataset(csv_path, transform=transform_train, target_label=target_label)
    
    if valid_csv_path:
        testset = CheXpertDataset(valid_csv_path, transform=transform_test, target_label=target_label)
 
    # Set seed for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    
    # Partition training data for this teacher
    batch_len = int((len(trainset) * 0.8) / nb_teachers)
    assert batch_len >= batch_size, f"len trainset {len(trainset)} and batchlen {batch_len}"
    
    start = teacher_id * batch_len
    end = (teacher_id + 1) * batch_len
    
    train_indices = list(range(start, end))
    partition_train = torch.utils.data.Subset(trainset, train_indices)
    

    return getDataloaders(partition_train, testset, 0.0, batch_size, num_workers)





def get_histopathologic(batch_size, teacher_id, nb_teachers, train_csv="histo_cancer/train/train_labels.csv",
                                train_dir="histo_cancer/train", test_dir="histo_cancer/test", test_csv="histo_cancer/test/val_labels.csv"):
    # Transforms
      
    
    mean =  [0.7022404074668884, 0.545881986618042, 0.6961939930915833]
    std = [0.23889108002185822, 0.2819843590259552, 0.21624265611171722]
    
    transform_train = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    
    transform_test = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    
    # Load full training dataset
    train_dataset = HistopathologicDataset(csv_file=os.path.join(LOG_DIR_DATA, train_csv), img_dir=os.path.join(LOG_DIR_DATA, train_dir), transform=transform_train)
    labels_df = pd.read_csv(os.path.join(LOG_DIR_DATA, train_csv))
    
    # Shuffle
    labels_df = labels_df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    # Stratified splitting for teachers
    df_0 = labels_df[labels_df["label"] == 0]
    df_1 = labels_df[labels_df["label"] == 1]
    df_0_split = np.array_split(df_0, nb_teachers)
    df_1_split = np.array_split(df_1, nb_teachers)
    
    subset_df = pd.concat([df_0_split[teacher_id], df_1_split[teacher_id]]).sample(frac=1, random_state=42).reset_index(drop=True)
    
    # Map to dataset indices
    id_to_index = {row["id"]: i for i, row in labels_df.iterrows()}
    subset_indices = [id_to_index[img_id] for img_id in subset_df["id"]]
    partition_train = torch.utils.data.Subset(train_dataset, subset_indices)
    
    # Load test set as validation
    testset = HistopathologicDataset(csv_file=os.path.join(LOG_DIR_DATA, test_csv), img_dir=os.path.join(LOG_DIR_DATA, test_dir), transform=transform_test)
     
    return getDataloaders(partition_train, testset, 0.0, batch_size, num_workers)  # train_loader, valid_loader, test_loade


def get_CIFAR10(batch_size, teacher_id, nb_teachers, valid_size=0.2):
    num_workers = 2
    
    assert int(teacher_id) < int(nb_teachers)

    transform_train = transforms.Compose([
        transforms.Pad(4),
        transforms.RandomCrop(32),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.49139969, 0.48215842, 0.44653093), (0.24703223,0.24348513, 0.26158784)), #(0.2023, 0.1994, 0.2010)
    ])

    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.49421429, 0.4851314, 0.45040911), (0.24665252, 0.24289226, 0.26159238)),
    ])
    
    transform = transforms.Compose([
        transforms.ToTensor()
    ])

    trainset = torchvision.datasets.CIFAR10(root=LOG_DIR_DATA, train=True, download=True, transform=transform_train) #, transform=transform_train
    testset = torchvision.datasets.CIFAR10(root=LOG_DIR_DATA, train=False, download=True, transform=transform_test) #, transform=transform_test
    batch_len = int(len(trainset) / nb_teachers)
    assert batch_len >= batch_size, f"len trainset {len(trainset)} and batchlen {batch_len}"
    
    start = teacher_id * batch_len
    end = (teacher_id+1) * batch_len
        
    partition_train = [trainset[i] for i in range(start, end)]

    return getDataloaders(partition_train, testset, 0.0, batch_size, num_workers)  # train_loader, valid_loader, test_loader


def get_MNIST(batch_size, teacher_id, nb_teachers, valid_size=0.2):
    num_workers = 2
    
    assert int(teacher_id) < int(nb_teachers)

    transform_train = transform=transforms.Compose([
        transforms.ToTensor(), # first, convert image to PyTorch tensor
        transforms.Normalize((0.1307,), (0.3081,)) # normalize inputs
    ])

    transform_test = transforms.Compose([
         transforms.ToTensor(), # first, convert image to PyTorch tensor
        transforms.Normalize((0.1307,), (0.3081,)) # normalize inputs
    ])

    trainset = torchvision.datasets.MNIST(root=LOG_DIR_DATA, train=True, download=True, transform=transform_train) #, transform=transform_train
    testset = torchvision.datasets.MNIST(root=LOG_DIR_DATA, train=False, download=True, transform=transform_test) #, transform=transform_test
    batch_len = int(len(trainset) / nb_teachers)
    
    start = teacher_id * batch_len
    end = (teacher_id+1) * batch_len
        
    partition_train = [trainset[i] for i in range(start, end)]

    return getDataloaders(partition_train, testset, 0.0, batch_size, num_workers)  # train_loader, valid_loader, test_loader

def get_TissueMNIST(batch_size, teacher_id, nb_teachers, valid_size=0.2):
    def collate_fn(batch):
        # Separate features and targets
        features, targets = zip(*batch)
        # Stack features and targets and squeeze targets
        features = torch.stack(features)
        targets = torch.tensor(np.array(targets)).squeeze()
        return features, targets
    num_workers = 2
    
    assert int(teacher_id) < int(nb_teachers)

    transform_train = transform=transforms.Compose([
        transforms.ToTensor(), # first, convert image to PyTorch tensor
        transforms.Normalize((0.102,), (0.1,)) # normalize inputs
    ])

    transform_test = transforms.Compose([
         transforms.ToTensor(), # first, convert image to PyTorch tensor
        transforms.Normalize((0.102,), (0.1,)) # normalize inputs
    ])

    trainset = TissueMNIST(root=os.path.join(LOG_DIR_DATA, "TissueMNIST"), split="train", download=True, size=28, transform=transform_train) #, transform=transform_train
    testset = TissueMNIST(root=os.path.join(LOG_DIR_DATA, "TissueMNIST"), split="test", download=True, size=28, transform=transform_test) #, transform=transform_test
    batch_len = int(len(trainset) / nb_teachers)
    
    start = teacher_id * batch_len
    end = (teacher_id+1) * batch_len
        
    partition_train = [trainset[i] for i in range(start, end)]


    train_loader = torch.utils.data.DataLoader(partition_train, batch_size=batch_size,
        num_workers=num_workers, collate_fn=collate_fn)
    valid_loader = torch.utils.data.DataLoader(partition_train, batch_size=batch_size, 
        num_workers=num_workers, collate_fn=collate_fn)
    test_loader = torch.utils.data.DataLoader(testset, batch_size=batch_size, 
        num_workers=num_workers, collate_fn=collate_fn)

    return train_loader, valid_loader, test_loader


def get_FMNIST(batch_size, teacher_id, nb_teachers, valid_size=0.2):
    num_workers = 2
    
    assert int(teacher_id) < int(nb_teachers)

    transform_train=transforms.Compose([
        transforms.ToTensor(), # first, convert image to PyTorch tensor
        transforms.Normalize((0.2860,), (0.3530,)) # normalize inputs
    ])

    transform_test = transforms.Compose([
        transforms.ToTensor(), # first, convert image to PyTorch tensor
        transforms.Normalize((0.2860,), (0.3530,)) # normalize inputs
    ])

    trainset = torchvision.datasets.FashionMNIST(root=LOG_DIR_DATA, train=True, download=True, transform=transform_train) #, transform=transform_train
    testset = torchvision.datasets.FashionMNIST(root=LOG_DIR_DATA, train=False, download=True, transform=transform_test)
    
    batch_len = int(len(trainset) / nb_teachers)
    assert batch_len >= batch_size, "batchsize  too large for number of teachers, each teacher has less than batchsize samples"
    
    start = teacher_id * batch_len
    end = (teacher_id+1) * batch_len
        
    partition_train = [trainset[i] for i in range(start, end)]

    return getDataloaders(partition_train, testset, 0.0, batch_size, num_workers)  # train_loader, valid_loader, test_loader


#these datasets are for querying the teachers, they return three dataloaders,
# where only the first one should be used for teacher querying, the last one is the validation set for the student

def get_chexpert_PATE(batch_size, csv_path="/data/CheXpert-v1.0-small/train.csv", valid_csv_path="/data/CheXpert-v1.0-small/valid.csv", 
                 target_label='Lung Opacity', num_workers=4):
    """
    Get CheXpert dataloaders for PATE training
    
    Args:
        batch_size: Batch size for training
        teacher_id: ID of the teacher (0 to nb_teachers-1)
        nb_teachers: Total number of teachers
        csv_path: Path to train.csv
        valid_csv_path: Path to valid.csv (if None, uses validation split from train)
        target_label: Target condition (default: 'Lung Opacity')
        num_workers: Number of workers for dataloader
    
    Returns:
        train_loader: Training dataloader for this teacher
        valid_loader: Validation dataloader (shared across teachers)
        test_loader: Test dataloader (same as valid_loader for CheXpert)
    """

    mean = [0.5064, 0.5064, 0.5064]
    std= [0.2866, 0.2866, 0.2866]

    transform_train = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    
    transform_test = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    
    # Load datasets
    trainset = CheXpertDataset(csv_path, transform=transform_train, target_label=target_label)
    
    if valid_csv_path:
        testset = CheXpertDataset(valid_csv_path, transform=transform_test, target_label=target_label)
 
    # Set seed for reproducibility

    start = int(len(trainset) * 0.8)
    end = len(trainset)
    
    train_indices = list(range(start, end))
    partition_train = torch.utils.data.Subset(trainset, train_indices)
    
    # Build deterministic subsets

    train_loader = torch.utils.data.DataLoader(partition_train, batch_size=batch_size, num_workers=num_workers, shuffle=False)
    test_loader = torch.utils.data.DataLoader(testset, batch_size=batch_size, num_workers=num_workers, shuffle=False)
    
    return train_loader, None, test_loader


def get_shaders_chexpert_PATE(batch_size, csv_path="/data/CheXpert-v1.0-small/train.csv", valid_csv_path="/data/CheXpert-v1.0-small/valid.csv", 
                 target_label='Lung Opacity', num_workers=4):
    """
    Get CheXpert dataloaders for PATE training
    
    Args:
        batch_size: Batch size for training
        teacher_id: ID of the teacher (0 to nb_teachers-1)
        nb_teachers: Total number of teachers
        csv_path: Path to train.csv
        valid_csv_path: Path to valid.csv (if None, uses validation split from train)
        target_label: Target condition (default: 'Lung Opacity')
        num_workers: Number of workers for dataloader
    
    Returns:
        train_loader: Training dataloader for this teacher
        valid_loader: Validation dataloader (shared across teachers)
        test_loader: Test dataloader (same as valid_loader for CheXpert)
    """

    mean = [0.5064, 0.5064, 0.5064]
    std= [0.2866, 0.2866, 0.2866]

    transform_train = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    
    transform_test = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    
    # Load datasets

    if valid_csv_path:
        testset = CheXpertDataset(valid_csv_path, transform=transform_test, target_label=target_label)
 
    # Set seed for reproducibility

    shaders_mean = [0.3562, 0.3438, 0.3529]
    shaders_std = [0.2119, 0.2057, 0.2003]
    
    partition_train = OrderedImageDataset("/data/shaders21k/", transform=transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(shaders_mean, shaders_std),
    ]))
    # Build deterministic subsets

    train_loader = torch.utils.data.DataLoader(partition_train, batch_size=batch_size, num_workers=num_workers, shuffle=False)
    test_loader = torch.utils.data.DataLoader(testset, batch_size=batch_size, num_workers=num_workers, shuffle=True)
    
    return train_loader, None, test_loader


def get_noise_chexpert_PATE(batch_size, csv_path="/data/CheXpert-v1.0-small/train.csv", valid_csv_path="/data/CheXpert-v1.0-small/valid.csv", 
                 target_label='Lung Opacity', num_workers=4):
    """
    Get CheXpert dataloaders for PATE training
    
    Args:
        batch_size: Batch size for training
        teacher_id: ID of the teacher (0 to nb_teachers-1)
        nb_teachers: Total number of teachers
        csv_path: Path to train.csv
        valid_csv_path: Path to valid.csv (if None, uses validation split from train)
        target_label: Target condition (default: 'Lung Opacity')
        num_workers: Number of workers for dataloader
    
    Returns:
        train_loader: Training dataloader for this teacher
        valid_loader: Validation dataloader (shared across teachers)
        test_loader: Test dataloader (same as valid_loader for CheXpert)
    """

    mean = [0.5064, 0.5064, 0.5064]
    std= [0.2866, 0.2866, 0.2866]
    
    transform_test = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    num_workers = 4
    
    path = LOG_DIR_DATA + "/noise_histopathologic.npy"
    
    data_set = np.load(path)
    
    train_data = [(torch.FloatTensor(data_set[i]), torch.tensor(0)) for i in range(len(data_set))]
    
    train_loader = torch.utils.data.DataLoader(train_data, batch_size=batch_size, num_workers=num_workers, shuffle=False)
    
    if valid_csv_path:
        testset = CheXpertDataset(valid_csv_path, transform=transform_test, target_label=target_label)
 
    # Set seed for reproducibility

    test_loader = torch.utils.data.DataLoader(testset, batch_size=batch_size, num_workers=num_workers, shuffle=False)
    
    return train_loader, train_loader, test_loader



def get_histopathologic_PATE(batch_size, test_dir="histo_cancer/test", test_csv="histo_cancer/test/val_labels.csv"):
    # Transforms
      
    
    mean =  [0.7022404074668884, 0.545881986618042, 0.6961939930915833]
    std = [0.23889108002185822, 0.2819843590259552, 0.21624265611171722]
    

    
    transform_test = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
 


# Load CSV (labels for the test set)
    df = pd.read_csv(os.path.join(LOG_DIR_DATA, test_csv))

    # Sort to remove ordering randomness from filesystem/OS
    df = df.sort_values("id").reset_index(drop=True)

    # Deterministic, stratified split
    train_df, test_df = train_test_split(
        df,
        test_size=0.2,
        stratify=df["label"],
        random_state=12345  # fixed seed → always same split
    )

    # Build the full test dataset
    full_testset = HistopathologicDataset(
        csv_file=os.path.join(LOG_DIR_DATA, test_csv),
        img_dir=os.path.join(LOG_DIR_DATA, test_dir),
        transform=transform_test
    )

    # Map IDs to dataset indices (index matches CSV order!)
    id_to_index = {row["id"]: idx for idx, row in full_testset.labels.iterrows()}

    # Build index lists for each partition
    train_indices = [id_to_index[_id] for _id in train_df["id"]]
    val_indices   = [id_to_index[_id] for _id in test_df["id"]]
    
    print(val_indices)

    # Build deterministic subsets
    partition_train = torch.utils.data.Subset(full_testset, train_indices)
    partition_test  = torch.utils.data.Subset(full_testset, val_indices)

    
    train_loader = torch.utils.data.DataLoader(partition_train, batch_size=batch_size, num_workers=num_workers, shuffle=False)
    test_loader = torch.utils.data.DataLoader(partition_test, batch_size=batch_size, num_workers=num_workers, shuffle=False)
    
    return train_loader, None, test_loader  # train_loader, valid_loader, test_loade

def get_noise_histopathologic_PATE(batch_size):
    num_workers = 4
    
    path = LOG_DIR_DATA + "/noise_histopathologic.npy"
    
    data_set = np.load(path)
    
    train_data = [(torch.FloatTensor(data_set[i]), torch.tensor(0)) for i in range(len(data_set))]
    
    train_loader = torch.utils.data.DataLoader(train_data, batch_size=batch_size, num_workers=num_workers, shuffle=False)
    
    return train_loader, train_loader, train_loader #return same dataloader so i dont have to rewrite function

def get_shaders_histopathologic_PATE(batch_size, test_dir="histo_cancer/test", test_csv="histo_cancer/test/val_labels.csv"):
      
    
    mean =  [0.7022404074668884, 0.545881986618042, 0.6961939930915833]
    std = [0.23889108002185822, 0.2819843590259552, 0.21624265611171722]
    

    
    transform_test = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
 


# Load CSV (labels for the test set)
    df = pd.read_csv(os.path.join(LOG_DIR_DATA, test_csv))

    # Sort to remove ordering randomness from filesystem/OS
    df = df.sort_values("id").reset_index(drop=True)

    # Deterministic, stratified split
    train_df, test_df = train_test_split(
        df,
        test_size=0.2,
        stratify=df["label"],
        random_state=12345  # fixed seed → always same split
    )

    # Build the full test dataset
    full_testset = HistopathologicDataset(
        csv_file=os.path.join(LOG_DIR_DATA, test_csv),
        img_dir=os.path.join(LOG_DIR_DATA, test_dir),
        transform=transform_test
    )

    # Map IDs to dataset indices (index matches CSV order!)
    id_to_index = {row["id"]: idx for idx, row in full_testset.labels.iterrows()}

    # Build index lists for each partition
    train_indices = [id_to_index[_id] for _id in train_df["id"]]
    val_indices   = [id_to_index[_id] for _id in test_df["id"]]
    
    print(val_indices)

    # Build deterministic subsets
    
    shaders_mean = [0.3562, 0.3438, 0.3529]
    shaders_std = [0.2119, 0.2057, 0.2003]
    
    partition_train = OrderedImageDataset("/data/shaders21k/", transform=transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(shaders_mean, shaders_std),
    ]))
    
    partition_test  = torch.utils.data.Subset(full_testset, val_indices)

    
    train_loader = torch.utils.data.DataLoader(partition_train, batch_size=batch_size, num_workers=num_workers, shuffle=False)
    test_loader = torch.utils.data.DataLoader(partition_test, batch_size=batch_size, num_workers=num_workers, shuffle=False)
    
    return train_loader, None, test_loader  # train_loader, valid_loader, test_loade



def get_CIFAR10_PATE(batch_size, validation_size=0.2):
    
    num_workers = 2

    transform_train = transforms.Compose([
        transforms.Pad(4),
        transforms.RandomCrop(32),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.49139969, 0.48215842, 0.44653093), (0.24703223,0.24348513, 0.26158784)), #(0.2023, 0.1994, 0.2010)
    ])

    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.49421429, 0.4851314, 0.45040911), (0.24665252, 0.24289226, 0.26159238)),
    ])
    
    transform = transforms.Compose([
        transforms.ToTensor()
    ])

    trainset = torchvision.datasets.CIFAR10(root=LOG_DIR_DATA, train=True, download=True, transform=transform_train) #, transform=transform_train
    testset = torchvision.datasets.CIFAR10(root=LOG_DIR_DATA, train=False, download=True, transform=transform_test) #, transform=transform_test
    
    #end = int(len(trainset)*(1-validation_size))
    end = int(len(testset) * (1 -validation_size)) 
    
    partition_train = [testset[i] for i in range(end)]
    partition_test = [testset[i] for i in range(end, len(testset))]
    
    train_loader = torch.utils.data.DataLoader(partition_train, batch_size=batch_size, num_workers=num_workers, shuffle=False)
    valid_loader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, num_workers=num_workers, shuffle=False)
    test_loader = torch.utils.data.DataLoader(partition_test, batch_size=batch_size, num_workers=num_workers, shuffle=False)
    
    return train_loader, valid_loader, test_loader

def get_CIFAR100_PATE(batch_size, validation_size=0.2):
    
    
    num_workers = 2
        
    CIFAR100_MEAN = (0.5070751592371323, 0.48654887331495095, 0.4409178433670343)
    CIFAR100_STD = (0.2673342858792401, 0.2564384629170883, 0.27615047132568404)


    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD)
    ])

    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD),
    ])
    

    trainset = torchvision.datasets.CIFAR100(root=LOG_DIR_DATA, train=True, download=True, transform=transform_train) #, transform=transform_train
    testset = torchvision.datasets.CIFAR100(root=LOG_DIR_DATA, train=False, download=True, transform=transform_test) #, transform=transform_test
    
    end = int(len(testset) * (1 -validation_size)) 
    
    partition_train = [testset[i] for i in range(end)]
    partition_test = [testset[i] for i in range(end, len(testset))]
    
    train_loader = torch.utils.data.DataLoader(partition_train, batch_size=batch_size, num_workers=num_workers, shuffle=False)
    valid_loader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, num_workers=num_workers, shuffle=False)
    test_loader = torch.utils.data.DataLoader(partition_test, batch_size=batch_size, num_workers=num_workers, shuffle=False)
    
    return train_loader, valid_loader, test_loader
    

def get_noise_CIFAR10_PATE(batch_size):
    num_workers = 2
    
    path = LOG_DIR_DATA + "/noise_CIFAR10.npy"
    
    data_set = np.load(path)
    
    train_data = [(torch.FloatTensor(data_set[i]), torch.tensor(0)) for i in range(len(data_set))] #will probably need to rewrite this, dont know if unsqueeze is necessary for CIFAR10 noise data
    
    train_loader = torch.utils.data.DataLoader(train_data, batch_size=batch_size, num_workers=num_workers, shuffle=False)
    
    return train_loader, train_loader, train_loader #return same dataloader so i dont have to rewrite function

def get_MNIST_PATE(batch_size, validation_size=0.2):
    num_workers = 2
    transform_train = transform=transforms.Compose([
        transforms.ToTensor(), # first, convert image to PyTorch tensor
        transforms.Normalize((0.1307,), (0.3081,)) # normalize inputs
    ])

    transform_test = transforms.Compose([
         transforms.ToTensor(), # first, convert image to PyTorch tensor
        transforms.Normalize((0.1307,), (0.3081,)) # normalize inputs
    ])

    trainset = torchvision.datasets.MNIST(root=LOG_DIR_DATA, train=True, download=True, transform=transform_train) #, transform=transform_train
    testset = torchvision.datasets.MNIST(root=LOG_DIR_DATA, train=False, download=True, transform=transform_test)
    
    end = int(len(testset)*(1-validation_size))
    
    partition_train = [testset[i] for i in range(end)]
    partition_test = [testset[i] for i in range(end, len(testset))]
    
    train_loader = torch.utils.data.DataLoader(partition_train, batch_size=batch_size, num_workers=num_workers, shuffle=False)
    valid_loader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, num_workers=num_workers, shuffle=False)
    test_loader = torch.utils.data.DataLoader(partition_test, batch_size=batch_size, num_workers=num_workers, shuffle=False)
    
    return train_loader, valid_loader, test_loader

def get_TissueMNIST_PATE(batch_size, validation_size=0.2):
    def collate_fn(batch):
        # Separate features and targets
        features, targets = zip(*batch)
        # Stack features and targets and squeeze targets
        features = torch.stack(features)
        targets = torch.tensor(np.array(targets)).squeeze()
        return features, targets
    
    num_workers = 2
    transform_train = transform=transforms.Compose([
        transforms.ToTensor(), # first, convert image to PyTorch tensor
        transforms.Normalize((0.102,), (0.1,)) # normalize inputs
    ])

    transform_test = transforms.Compose([
         transforms.ToTensor(), # first, convert image to PyTorch tensor
        transforms.Normalize((0.102,), (0.1,)) # normalize inputs
    ])

    trainset = TissueMNIST(root=os.path.join(LOG_DIR_DATA, "TissueMNIST"), split="train", download=True, size=28, transform=transform_train) #, transform=transform_train
    testset = TissueMNIST(root=os.path.join(LOG_DIR_DATA, "TissueMNIST"), split="test", download=True, size=28, transform=transform_train) #, transform=transform_test
    
    end = int(len(testset)*(1-validation_size))
    
    partition_train = [testset[i] for i in range(end)]
    partition_test = [testset[i] for i in range(end, len(testset))]
    
    train_loader = torch.utils.data.DataLoader(partition_train, batch_size=batch_size, num_workers=num_workers, shuffle=False, collate_fn=collate_fn)
    valid_loader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, num_workers=num_workers, shuffle=False, collate_fn=collate_fn)
    test_loader = torch.utils.data.DataLoader(partition_test, batch_size=batch_size, num_workers=num_workers, shuffle=False, collate_fn=collate_fn)
    
    return train_loader, valid_loader, test_loader    
    


def get_noise_MNIST_PATE(batch_size):
    num_workers = 2
    
    path = LOG_DIR_DATA + "/noise_MNIST.npy"
    
    data_set = np.load(path)
    
    train_data = [(torch.FloatTensor(data_set[i]).unsqueeze(0), torch.tensor(0)) for i in range(len(data_set))]
    
    train_loader = torch.utils.data.DataLoader(train_data, batch_size=batch_size, num_workers=num_workers, shuffle=False)
    
    return train_loader, train_loader, train_loader #return same dataloader so i dont have to rewrite function

def get_noise_FMNIST_PATE(batch_size):
    num_workers = 2
    
    path = LOG_DIR_DATA + "/noise_MNIST.npy"
    
    data_set = np.load(path)
    
    train_data = [(torch.FloatTensor(data_set[i]).unsqueeze(0), torch.tensor(0)) for i in range(len(data_set))]
    
    train_loader = torch.utils.data.DataLoader(train_data, batch_size=batch_size, num_workers=num_workers, shuffle=False)
    
    return train_loader, train_loader, train_loader #return same dataloader so i dont have to rewrite function

def get_FMNIST_PATE(batch_size, validation_size=0.2):
    num_workers = 2
    transform_train = transform=transforms.Compose([
        transforms.ToTensor(), # first, convert image to PyTorch tensor
        transforms.Normalize((0.2860,), (0.3530,)) # normalize inputs
    ])

    transform_test = transforms.Compose([
        transforms.ToTensor(), # first, convert image to PyTorch tensor
        transforms.Normalize((0.2860,), (0.3530,)) # normalize inputs
    ])

    trainset = torchvision.datasets.FashionMNIST(root=LOG_DIR_DATA, train=True, download=True, transform=transform_train) #, transform=transform_train
    testset = torchvision.datasets.FashionMNIST(root=LOG_DIR_DATA, train=False, download=True, transform=transform_test)
    
    """ end = int(len(testset)*(1-validation_size))
    
    partition_train = [testset[i] for i in range(end)]
    partition_test = [testset[i] for i in range(end, len(testset))]
     """
    train_loader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, num_workers=num_workers, shuffle=False)
    valid_loader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, num_workers=num_workers, shuffle=False)
    test_loader = torch.utils.data.DataLoader(testset, batch_size=batch_size, num_workers=num_workers, shuffle=False)
    
    return train_loader, valid_loader, test_loader

def get_dead_leaves_PATE(batch_size):
    
    num_workers = 2
    
    path = LOG_DIR_DATA + "/dead_leaves-mixed.npy"
    
    images= np.load(path)
    
    mean = images.mean()
    std = images.std()
    
    train_data = [(torch.FloatTensor((images[i]- mean)/std).unsqueeze(0), torch.tensor(0)) for i in range(len(images))]
    
    train_loader = torch.utils.data.DataLoader(train_data, batch_size=batch_size, num_workers=num_workers, shuffle=False)
    
    return train_loader, train_loader, train_loader #return same dataloader so i dont have to rewrite function

def get_dead_leaves_FMNIST_PATE(batch_size):
    
    num_workers = 2
    
    path = LOG_DIR_DATA + "/dead_leaves-mixed.npy"
    
    images= np.load(path)
    
    mean = images.mean()
    std = images.std()
    
    train_data = [(torch.FloatTensor((images[i]- mean)/std).unsqueeze(0), torch.tensor(0)) for i in range(len(images))]
    
    train_loader = torch.utils.data.DataLoader(train_data, batch_size=batch_size, num_workers=num_workers, shuffle=False)
    
    return train_loader, train_loader, train_loader #return same dataloader so i dont have to rewrite function

def get_stylegan_PATE(batch_size):
    
    """ path = LOG_DIR_DATA + "/stylegan-oriented/"
    
    images=[]
    
    for image in os.listdir(path):
        images.append(ImageOps.grayscale(Image.open((path + image))).resize((28, 28)))
        
    #need to be normalized before putting into network
    images = np.array(images) """
    
    
    
    num_workers=4
    
    path = LOG_DIR_DATA + "/stylegan-oriented.npy"
    
    images = np.load(path)
    
    mean = images.mean()
    std = images.std()
    
    train_data = [(torch.FloatTensor((images[i]- mean)/std).unsqueeze(0), torch.tensor(0)) for i in range(len(images))]
    
    train_loader = torch.utils.data.DataLoader(train_data, batch_size=batch_size, num_workers=num_workers, shuffle=False)
    
    return train_loader, train_loader, train_loader

def get_stylegan_FMNIST_PATE(batch_size):
    
    """ path = LOG_DIR_DATA + "/stylegan-oriented/"
    
    images=[]
    
    for image in os.listdir(path):
        images.append(ImageOps.grayscale(Image.open((path + image))).resize((28, 28)))
        
    #need to be normalized before putting into network
    images = np.array(images) """
    
    
    
    num_workers=4
    
    path = LOG_DIR_DATA + "/stylegan-oriented.npy"
    
    images = np.load(path)
    
    mean = images.mean()
    std = images.std()
    
    train_data = [(torch.FloatTensor((images[i]- mean)/std).unsqueeze(0), torch.tensor(0)) for i in range(len(images))]
    
    train_loader = torch.utils.data.DataLoader(train_data, batch_size=batch_size, num_workers=num_workers, shuffle=False)
    
    return train_loader, train_loader, train_loader

    
def get_FractalDB_PATE(batch_size):
    
    """ path = LOG_DIR_DATA + "/FractalDB/"
    
    images=[]
    
    for image in os.listdir(path):
        images.append(ImageOps.grayscale(Image.open((path + image))).resize((28, 28)))
        
    #need to be normalized before putting into network
    images = np.array(images) 
    path = LOG_DIR_DATA + "/FractalDB.npy"
    np.save(path, images) """
    
    
    num_workers=4
    
    path = LOG_DIR_DATA + "/FractalDB.npy"
    
    images = np.load(path)
    
    mean = images.mean()
    std = images.std()
    
    train_data = [(torch.FloatTensor((images[i]- mean)/std).unsqueeze(0), torch.tensor(0)) for i in range(len(images))]
    
    train_loader = torch.utils.data.DataLoader(train_data, batch_size=batch_size, num_workers=num_workers, shuffle=False)
    
    return train_loader, train_loader, train_loader

def get_FractalDB_FMNIST_PATE(batch_size):
    
    """ path = LOG_DIR_DATA + "/FractalDB/"
    
    images=[]
    
    for image in os.listdir(path):
        images.append(ImageOps.grayscale(Image.open((path + image))).resize((28, 28)))
        
    #need to be normalized before putting into network
    images = np.array(images) 
    path = LOG_DIR_DATA + "/FractalDB.npy"
    np.save(path, images) """
    
    
    num_workers=4
    
    path = LOG_DIR_DATA + "/FractalDB.npy"
    
    images = np.load(path)
    
    mean = images.mean()
    std = images.std()
    
    train_data = [(torch.FloatTensor((images[i]- mean)/std).unsqueeze(0), torch.tensor(0)) for i in range(len(images))]
    
    train_loader = torch.utils.data.DataLoader(train_data, batch_size=batch_size, num_workers=num_workers, shuffle=False)
    
    return train_loader, train_loader, train_loader

def get_Shaders21k_PATE(batch_size):
    """ path = LOG_DIR_DATA + "/shaders21k/"
    
    images=[]
    for image in os.listdir(path):
        images.append(ImageOps.grayscale(Image.open((path + image))).resize((28, 28)))
        
    #need to be normalized before putting into network
    images = np.array(images) 
    
    
    path = LOG_DIR_DATA + "/Shaders21k.npy"
    np.save(path, images) """
    
    
    num_workers=4
    
    path = LOG_DIR_DATA + "/Shaders21k.npy"
    
    images = np.load(path)
    
    mean = images.mean()
    std = images.std()
    
    num_points = 100000
    if len(images) < num_points:
        num_points = len(images)
    
    train_data = [(torch.FloatTensor((images[i]- mean)/std).unsqueeze(0), torch.tensor(0)) for i in range(num_points)]
    
    train_loader = torch.utils.data.DataLoader(train_data, batch_size=batch_size, num_workers=num_workers, shuffle=False)
    
    return train_loader, train_loader, train_loader

def get_Shaders21k_FMNIST_PATE(batch_size):
    """ path = LOG_DIR_DATA + "/shaders21k/"
    
    images=[]
    for image in os.listdir(path):
        images.append(ImageOps.grayscale(Image.open((path + image))).resize((28, 28)))
        
    #need to be normalized before putting into network
    images = np.array(images) 
    
    
    path = LOG_DIR_DATA + "/Shaders21k.npy"
    np.save(path, images) """
    
    
    num_workers=4
    
    path = LOG_DIR_DATA + "/Shaders21k.npy"
    
    images = np.load(path)
    
    mean = images.mean()
    std = images.std()
    
    num_points = 100000
    if len(images) < num_points:
        num_points = len(images)
    
    train_data = [(torch.FloatTensor((images[i]- mean)/std).unsqueeze(0), torch.tensor(0)) for i in range(num_points)]
    
    train_loader = torch.utils.data.DataLoader(train_data, batch_size=batch_size, num_workers=num_workers, shuffle=False)
    
    return train_loader, train_loader, train_loader


def get_MNIST_FMNIST_PATE(batch_size, validation_size=0.2):
    num_workers = 2
    transform_train = transform=transforms.Compose([
        transforms.ToTensor(), # first, convert image to PyTorch tensor
        transforms.Normalize((0.1307,), (0.3081,)) # normalize inputs
    ])

    trainset = torchvision.datasets.MNIST(root=LOG_DIR_DATA, train=True, download=True, transform=transform_train) #, transform=transform_train
    transform_test = transforms.Compose([
        transforms.ToTensor(), # first, convert image to PyTorch tensor
        transforms.Normalize((0.2860,), (0.3530,)) # normalize inputs
    ])

    
    testset = torchvision.datasets.FashionMNIST(root=LOG_DIR_DATA, train=False, download=True, transform=transform_test)
    
    
    
    train_loader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, num_workers=num_workers, shuffle=False)
    valid_loader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, num_workers=num_workers, shuffle=False)
    test_loader = torch.utils.data.DataLoader(testset, batch_size=batch_size, num_workers=num_workers, shuffle=False)
    
    return train_loader, train_loader, train_loader
        
def get_dead_leaves_CIFAR10_PATE(batch_size):
    num_workers=4
    

    path = LOG_DIR_DATA + "/dead_leaves-mixed_CIFAR10.npy" 
     
    images= np.load(path)
    
    mean = images.mean()
    std = images.std()
    
    train_data = [(torch.FloatTensor((images[i]- mean)/std).permute(2, 0, 1), torch.tensor(0)) for i in range(len(images))]    
    
    train_loader = torch.utils.data.DataLoader(train_data, batch_size=batch_size, num_workers=num_workers, shuffle=False)
    
    return train_loader, train_loader, train_loader

def get_Shaders21k_CIFAR10_PATE(batch_size):
    num_workers=4

    path = LOG_DIR_DATA + "/Shaders21k_CIFAR10.npy"
    images = np.load(path)
    
    mean = images.mean()
    std = images.std()
    
    num_points = 100000
    if len(images) < num_points:
        num_points = len(images)
    
    train_data = [(torch.FloatTensor((images[i]- mean)/std).permute(2, 0, 1), torch.tensor(0)) for i in range(num_points)]
    
    train_loader = torch.utils.data.DataLoader(train_data, batch_size=batch_size, num_workers=num_workers, shuffle=False)
    
    return train_loader, train_loader, train_loader

def get_stylegan_CIFAR10_PATE(batch_size):
    num_workers=4
    """ path = LOG_DIR_DATA + "/stylegan-oriented/"
    
    images=[]
    
    for image in os.listdir(path):
        images.append(Image.open(path + image).resize((32, 32)))
        
    #need to be normalized before putting into network
    images = np.array(images) 
    
    path = LOG_DIR_DATA + "/stylegan_CIFAR10.npy"
    np.save(path, images) """
    
    path = LOG_DIR_DATA + "/stylegan_CIFAR10.npy" 
     
    images= np.load(path)
    
    mean = images.mean()
    std = images.std()
    
    train_data = [(torch.FloatTensor((images[i]- mean)/std).permute(2, 0, 1), torch.tensor(0)) for i in range(len(images))]
    
    train_loader = torch.utils.data.DataLoader(train_data, batch_size=batch_size, num_workers=num_workers, shuffle=False)
    
    return train_loader, train_loader, train_loader


#these datasets are for training the student, they need the teacher_labels saved in the folder /teacher_labels/ to work
#

def get_chexpert_student(batch_size, csv_path="/data/CheXpert-v1.0-small/train.csv", valid_csv_path="/data/CheXpert-v1.0-small/valid.csv", 
                 target_label='Lung Opacity', num_workers=4):
    """
    Get CheXpert dataloaders for PATE training
    
    Args:
        batch_size: Batch size for training
        teacher_id: ID of the teacher (0 to nb_teachers-1)
        nb_teachers: Total number of teachers
        csv_path: Path to train.csv
        valid_csv_path: Path to valid.csv (if None, uses validation split from train)
        target_label: Target condition (default: 'Lung Opacity')
        num_workers: Number of workers for dataloader
    
    Returns:
        train_loader: Training dataloader for this teacher
        valid_loader: Validation dataloader (shared across teachers)
        test_loader: Test dataloader (same as valid_loader for CheXpert)
    """

    mean = [0.5064, 0.5064, 0.5064]
    std= [0.2866, 0.2866, 0.2866]

    transform_train = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),  # Add this
        transforms.ColorJitter(brightness=0.2, contrast=0.2),  # Add this
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    
    transform_test = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    
    # Load datasets
    trainset = CheXpertDataset(csv_path, transform=transform_train, target_label=target_label)
    
    if valid_csv_path:
        testset = CheXpertDataset(valid_csv_path, transform=transform_test, target_label=target_label)
 

    start = int(len(trainset) * 0.8)
    end = len(trainset)
    
    real_end = end-start
    
    train_indices = list(range(start, end))
    partition_train = torch.utils.data.Subset(trainset, train_indices)
    
    
    target_path = LOG_DIR_DATA + "/teacher_labels/chexpert.npy"
    

    teacher_labels = np.load(target_path)
    partition_train = [[torch.FloatTensor(partition_train[i][0]), torch.tensor(teacher_labels[i])] for i in range(0, real_end) if teacher_labels[i]!= -1]
    
    
    # Build deterministic subsets

    train_loader = torch.utils.data.DataLoader(partition_train, batch_size=batch_size, num_workers=num_workers, shuffle=True)
    test_loader = torch.utils.data.DataLoader(testset, batch_size=batch_size, num_workers=num_workers, shuffle=False)
    
    return train_loader, None, test_loader

def get_shaders_chexpert_student(batch_size, csv_path="/data/CheXpert-v1.0-small/train.csv", valid_csv_path="/data/CheXpert-v1.0-small/valid.csv", 
                 target_label='Lung Opacity', num_workers=4):
    """
    Get CheXpert dataloaders for PATE training
    
    Args:
        batch_size: Batch size for training
        teacher_id: ID of the teacher (0 to nb_teachers-1)
        nb_teachers: Total number of teachers
        csv_path: Path to train.csv
        valid_csv_path: Path to valid.csv (if None, uses validation split from train)
        target_label: Target condition (default: 'Lung Opacity')
        num_workers: Number of workers for dataloader
    
    Returns:
        train_loader: Training dataloader for this teacher
        valid_loader: Validation dataloader (shared across teachers)
        test_loader: Test dataloader (same as valid_loader for CheXpert)
    """

    mean = [0.5064, 0.5064, 0.5064]
    std= [0.2866, 0.2866, 0.2866]

    
    transform_test = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    

    if valid_csv_path:
        testset = CheXpertDataset(valid_csv_path, transform=transform_test, target_label=target_label)
 

    target_path = LOG_DIR_DATA + "/teacher_labels/shaders_chexpert.npy"
    

    teacher_labels = np.load(target_path)
    
    shaders_mean = [0.3562, 0.3438, 0.3529]
    shaders_std = [0.2119, 0.2057, 0.2003]
    
    data_set = OrderedImageDataset("/data/shaders21k/", transform=transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(shaders_mean, shaders_std),
    ]))
    
    partition_train = [[torch.FloatTensor(data_set[i][0]), torch.tensor(teacher_labels[i])] for i in range(len(data_set)) if teacher_labels[i]!= -1]
    
    
    # Build deterministic subsets

    train_loader = torch.utils.data.DataLoader(partition_train, batch_size=batch_size, num_workers=num_workers, shuffle=False)
    test_loader = torch.utils.data.DataLoader(testset, batch_size=batch_size, num_workers=num_workers, shuffle=False)
    
    return train_loader, None, test_loader


def get_noise_chexpert_student(batch_size, csv_path="/data/CheXpert-v1.0-small/train.csv", valid_csv_path="/data/CheXpert-v1.0-small/valid.csv", 
                 target_label='Lung Opacity', num_workers=4):
    """
    Get CheXpert dataloaders for PATE training
    
    Args:
        batch_size: Batch size for training
        teacher_id: ID of the teacher (0 to nb_teachers-1)
        nb_teachers: Total number of teachers
        csv_path: Path to train.csv
        valid_csv_path: Path to valid.csv (if None, uses validation split from train)
        target_label: Target condition (default: 'Lung Opacity')
        num_workers: Number of workers for dataloader
    
    Returns:
        train_loader: Training dataloader for this teacher
        valid_loader: Validation dataloader (shared across teachers)
        test_loader: Test dataloader (same as valid_loader for CheXpert)
    """

    mean = [0.5064, 0.5064, 0.5064]
    std= [0.2866, 0.2866, 0.2866]
    
    transform_test = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    
    # Load datasets

    if valid_csv_path:
        testset = CheXpertDataset(valid_csv_path, transform=transform_test, target_label=target_label)
 
    

    
    
    target_path = LOG_DIR_DATA + "/teacher_labels/noise_chexpert.npy"
    
    path = LOG_DIR_DATA + "/noise_histopathologic.npy"
    teacher_labels = np.load(target_path)
    
    data_set = np.load(path)
    
    partition_train = [[torch.FloatTensor(data_set[i]), torch.tensor(teacher_labels[i])] for i in range(len(data_set)) if teacher_labels[i]!= -1]

    # Build deterministic subsets

    train_loader = torch.utils.data.DataLoader(partition_train, batch_size=batch_size, num_workers=num_workers, shuffle=True)
    test_loader = torch.utils.data.DataLoader(testset, batch_size=batch_size, num_workers=num_workers, shuffle=False)
    
    return train_loader, None, test_loader


def get_noise_histopathologic_student(batch_size, test_dir="histo_cancer/test", test_csv="histo_cancer/test/val_labels.csv"):
    # Transforms
      
    
    mean =  [0.7022404074668884, 0.545881986618042, 0.6961939930915833]
    std = [0.23889108002185822, 0.2819843590259552, 0.21624265611171722]
    

    
    transform_test = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
 


    # Load CSV (labels for the test set)
    df = pd.read_csv(os.path.join(LOG_DIR_DATA, test_csv))

    # Sort to remove ordering randomness from filesystem/OS
    df = df.sort_values("id").reset_index(drop=True)

    # Deterministic, stratified split
    train_df, test_df = train_test_split(
        df,
        test_size=0.2,
        stratify=df["label"],
        random_state=12345  # fixed seed → always same split
    )
    
    target_path = LOG_DIR_DATA + "/teacher_labels/noise_histopathologic.npy"
    

    teacher_labels = np.load(target_path)



    # Build the full test dataset
    full_testset = HistopathologicDataset(
        csv_file=os.path.join(LOG_DIR_DATA, test_csv),
        img_dir=os.path.join(LOG_DIR_DATA, test_dir),
        transform=transform_test
    )

    path = LOG_DIR_DATA + "/noise_histopathologic.npy"
    
    data_set = np.load(path)
    
    partition_train = [[torch.FloatTensor(data_set[i]), torch.tensor(teacher_labels[i])] for i in range(len(data_set)) if teacher_labels[i]!= -1]
    

    # Map IDs to dataset indices (index matches CSV order!)
    id_to_index = {row["id"]: idx for idx, row in full_testset.labels.iterrows()}

    # Build index lists for each partition
    train_indices = [id_to_index[_id] for _id in train_df["id"]]
    val_indices   = [id_to_index[_id] for _id in test_df["id"]]
    
    # Build deterministic subsets
    
    partition_test  = torch.utils.data.Subset(full_testset, val_indices)

    
    train_loader = torch.utils.data.DataLoader(partition_train, batch_size=batch_size, num_workers=num_workers, shuffle=True)
    test_loader = torch.utils.data.DataLoader(partition_test, batch_size=batch_size, num_workers=num_workers, shuffle=True)
    
    return train_loader, None, test_loader  # train_loader, valid_loader, test_loade

def get_shaders_histopathologic_student(batch_size, test_dir="histo_cancer/test", test_csv="histo_cancer/test/val_labels.csv"):

        
    mean =  [0.7022404074668884, 0.545881986618042, 0.6961939930915833]
    std = [0.23889108002185822, 0.2819843590259552, 0.21624265611171722]
    

    
    transform_test = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
 


    # Load CSV (labels for the test set)
    df = pd.read_csv(os.path.join(LOG_DIR_DATA, test_csv))

    # Sort to remove ordering randomness from filesystem/OS
    df = df.sort_values("id").reset_index(drop=True)

    # Deterministic, stratified split
    train_df, test_df = train_test_split(
        df,
        test_size=0.2,
        stratify=df["label"],
        random_state=12345  # fixed seed → always same split
    )
    
    target_path = LOG_DIR_DATA + "/teacher_labels/shaders_histopathologic.npy"
    

    teacher_labels = np.load(target_path)



    # Build the full test dataset
    full_testset = HistopathologicDataset(
        csv_file=os.path.join(LOG_DIR_DATA, test_csv),
        img_dir=os.path.join(LOG_DIR_DATA, test_dir),
        transform=transform_test
    )

    
    shaders_mean = [0.3562, 0.3438, 0.3529]
    shaders_std = [0.2119, 0.2057, 0.2003]
    
    data_set = OrderedImageDataset("/data/shaders21k/", transform=transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(shaders_mean, shaders_std),
    ]))
    
    partition_train = [[torch.FloatTensor(data_set[i][0]), torch.tensor(teacher_labels[i])] for i in range(len(data_set)) if teacher_labels[i]!= -1]
    

    # Map IDs to dataset indices (index matches CSV order!)
    id_to_index = {row["id"]: idx for idx, row in full_testset.labels.iterrows()}

    # Build index lists for each partition
    train_indices = [id_to_index[_id] for _id in train_df["id"]]
    val_indices   = [id_to_index[_id] for _id in test_df["id"]]
    
    # Build deterministic subsets
    
    partition_test  = torch.utils.data.Subset(full_testset, val_indices)

    
    train_loader = torch.utils.data.DataLoader(partition_train, batch_size=batch_size, num_workers=num_workers, shuffle=True)
    test_loader = torch.utils.data.DataLoader(partition_test, batch_size=batch_size, num_workers=num_workers, shuffle=True)
    
    return train_loader, None, test_loader  # train_loader, valid_loader, test_loade



def get_histopathologic_student(batch_size, test_dir="histo_cancer/test", test_csv="histo_cancer/test/val_labels.csv"):
    # Transforms
      
    
    mean =  [0.7022404074668884, 0.545881986618042, 0.6961939930915833]
    std = [0.23889108002185822, 0.2819843590259552, 0.21624265611171722]
    

    
    transform_test = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
 


# Load CSV (labels for the test set)
    df = pd.read_csv(os.path.join(LOG_DIR_DATA, test_csv))

    # Sort to remove ordering randomness from filesystem/OS
    df = df.sort_values("id").reset_index(drop=True)

    # Deterministic, stratified split
    train_df, test_df = train_test_split(
        df,
        test_size=0.2,
        stratify=df["label"],
        random_state=12345  # fixed seed → always same split
    )
    

    target_path = LOG_DIR_DATA + "/teacher_labels/histopathologic.npy"
    

    teacher_labels = np.load(target_path)
    

    # Build the full test dataset
    full_testset = HistopathologicDataset(
        csv_file=os.path.join(LOG_DIR_DATA, test_csv),
        img_dir=os.path.join(LOG_DIR_DATA, test_dir),
        transform=transform_test
    )



    # Map IDs to dataset indices (index matches CSV order!)
    id_to_index = {row["id"]: idx for idx, row in full_testset.labels.iterrows()}

    # Build index lists for each partition
    train_indices = [id_to_index[_id] for _id in train_df["id"]]
    val_indices   = [id_to_index[_id] for _id in test_df["id"]]
    
    print(val_indices)

    # Build deterministic subsets
    partition_train = []
    for pos, dataset_index in enumerate(train_indices):
        label = teacher_labels[pos]     # correct alignment!

        if label == -1:
            continue

        img, _ = full_testset[dataset_index]   # ignore original label
        partition_train.append((img, torch.tensor(label, dtype=torch.long)))
    # partition_train = [
    #     (full_testset[i][0], torch.tensor(teacher_labels[i], dtype=torch.long))
    #     for i in val_indices
    #     if teacher_labels[i] != -1      # optional mask logic
    # ]
    partition_test  = torch.utils.data.Subset(full_testset, val_indices)

    assert len(teacher_labels) == len(train_indices), \
       f"Teacher labels ({len(teacher_labels)}) must match train_indices ({len(train_indices)})"
    train_loader = torch.utils.data.DataLoader(partition_train, batch_size=batch_size, num_workers=num_workers, shuffle=True)
    test_loader = torch.utils.data.DataLoader(partition_test, batch_size=batch_size, num_workers=num_workers, shuffle=True)
    
    return train_loader, None, test_loader  # train_loader, valid_loader, test_loade



def get_CIFAR10_student(batch_size, validation_size=0.2):
    num_workers = 2
    
    transform_train = transforms.Compose([
        transforms.Pad(4),
        transforms.RandomCrop(32),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.49139969, 0.48215842, 0.44653093), (0.24703223,0.24348513, 0.26158784)), #(0.2023, 0.1994, 0.2010)
    ])

    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.49421429, 0.4851314, 0.45040911), (0.24665252, 0.24289226, 0.26159238)),
    ])

    trainset = torchvision.datasets.CIFAR10(root=LOG_DIR_DATA, train=True, download=True, transform=transform_train) #, transform=transform_train
    testset = torchvision.datasets.CIFAR10(root=LOG_DIR_DATA, train=False, download=True, transform=transform_test) #, transform=transform_test
    
    end = int(len(testset)*(1-validation_size))
    
    target_path = LOG_DIR_DATA + "/teacher_labels/CIFAR10.npy"
    
    teacher_labels = np.load(target_path)
    
    partition_train = [[testset[i][0], torch.tensor(teacher_labels[i])] for i in range(end) if teacher_labels[i]!= -1] #remove all datapoints, where we have no answer from the teacher ensemble
    partition_test = [testset[i] for i in range(end, len(testset))]
        
    print("Number of CIFAR10 samples for student training: {}".format(len(partition_train)))
    
    train_loader = torch.utils.data.DataLoader(partition_train, batch_size=batch_size, num_workers=num_workers, shuffle=True)
    valid_loader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, num_workers=num_workers, shuffle=True)
    test_loader = torch.utils.data.DataLoader(partition_test, batch_size=batch_size, num_workers=num_workers, shuffle=True)
    
    return train_loader, valid_loader, test_loader


def get_noise_CIFAR10_student(batch_size):
    num_workers = 2

    path = LOG_DIR_DATA + "/noise_CIFAR10.npy"
    target_path = LOG_DIR_DATA + "/teacher_labels/noise_CIFAR10.npy"

    dataset = np.load(path)
    targets = np.load(target_path)

    assert len(dataset) == len(targets), "size of dataset and teacher labels does not match"

    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.49421429, 0.4851314, 0.45040911), (0.24665252, 0.24289226, 0.26159238)),
    ])

    testset = torchvision.datasets.CIFAR10(root=LOG_DIR_DATA, train=False, download=True, transform=transform_test)

    trainset = [(torch.FloatTensor(dataset[i]), torch.tensor(targets[i])) for i in range(len(dataset)) if targets[i] != -1] #also need to recheck if we need this

    print("Number of samples for student training: {}".format(len(trainset)))

    train_loader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, num_workers=num_workers, shuffle=True)
    valid_loader = torch.utils.data.DataLoader(testset, batch_size=batch_size, num_workers=num_workers, shuffle=True)
    test_loader = torch.utils.data.DataLoader(testset, batch_size=batch_size, num_workers=num_workers, shuffle=True)


    return train_loader, valid_loader, test_loader
     
def get_MNIST_student(batch_size, validation_size=0.2):
    num_workers = 2
    
    transform_train=transforms.Compose([
        transforms.ToTensor(), # first, convert image to PyTorch tensor
        transforms.Normalize((0.1307,), (0.3081,)) # normalize inputs
    ])

    transform_test = transforms.Compose([
        transforms.ToTensor(), # first, convert image to PyTorch tensor
        transforms.Normalize((0.1307,), (0.3081,)) # normalize inputs
    ])

    trainset = torchvision.datasets.MNIST(root=LOG_DIR_DATA, train=True, download=True, transform=transform_train) #, transform=transform_train
    testset = torchvision.datasets.MNIST(root=LOG_DIR_DATA, train=False, download=True, transform=transform_test)
    
    end_valid = int(len(trainset)*(1-validation_size))
    end = int(len(testset)*(1-validation_size))
    
    target_path = LOG_DIR_DATA + "/teacher_labels/MNIST.npy"
    
    teacher_labels = np.load(target_path)
    
    partition_train = [[testset[i][0], torch.tensor(teacher_labels[i])] for i in range(end) if teacher_labels[i]!= -1] #remove all datapoints, where we have no answer from the teacher ensemble
    partition_test = [testset[i] for i in range(end, len(testset))]
    
    partition_valid = [trainset[i] for i in range(10000)]
    
    train_loader = torch.utils.data.DataLoader(partition_train, batch_size=batch_size, num_workers=num_workers, shuffle=True)
    valid_loader = torch.utils.data.DataLoader(partition_valid, batch_size=batch_size, num_workers=num_workers, shuffle=True)
    test_loader = torch.utils.data.DataLoader(partition_test, batch_size=batch_size, num_workers=num_workers, shuffle=True)
    
    return train_loader, valid_loader, test_loader

def get_TissueMNIST_student(batch_size, validation_size=0.2):
    num_workers = 2
    def collate_fn(batch):
        # Separate features and targets
        features, targets = zip(*batch)
        # Stack features and targets and squeeze targets
        features = torch.stack(features)
        targets = torch.tensor(np.array(targets)).squeeze()
        return features, targets    
    transform_train = transform=transforms.Compose([
        transforms.ToTensor(), # first, convert image to PyTorch tensor
        transforms.Normalize((0.102,), (0.1,)) # normalize inputs
    ])

    transform_test = transforms.Compose([
         transforms.ToTensor(), # first, convert image to PyTorch tensor
        transforms.Normalize((0.102,), (0.1,)) # normalize inputs
    ])

    trainset = TissueMNIST(root=os.path.join(LOG_DIR_DATA, "TissueMNIST"), split="train", download=True, size=28, transform=transform_train) #, transform=transform_train
    testset = TissueMNIST(root=os.path.join(LOG_DIR_DATA, "TissueMNIST"), split="test", download=True, size=28, transform=transform_train) #, transform=transform_test
    
    end = int(len(testset)*(1-validation_size))
    
    target_path = LOG_DIR_DATA + "/teacher_labels/TissueMNIST.npy"
    
    teacher_labels = np.load(target_path)
    
    partition_train = [[testset[i][0], torch.tensor(teacher_labels[i])] for i in range(end) if teacher_labels[i]!= -1] #remove all datapoints, where we have no answer from the teacher ensemble
    partition_test = [testset[i] for i in range(end, len(testset))]
    
    partition_valid = [trainset[i] for i in range(10000)]
    
    train_loader = torch.utils.data.DataLoader(partition_train, batch_size=batch_size, num_workers=num_workers, shuffle=True, collate_fn=collate_fn)
    valid_loader = torch.utils.data.DataLoader(partition_valid, batch_size=batch_size, num_workers=num_workers, shuffle=True, collate_fn=collate_fn)
    test_loader = torch.utils.data.DataLoader(partition_test, batch_size=batch_size, num_workers=num_workers, shuffle=True, collate_fn=collate_fn)
    
    return train_loader, valid_loader, test_loader

def get_noise_MNIST_student(batch_size, validation_size=0.2):
    num_workers = 2
    
    path = LOG_DIR_DATA + "/noise_MNIST.npy"
    target_path = LOG_DIR_DATA + "/teacher_labels/noise_MNIST.npy"
    
    dataset = np.load(path)
    targets = np.load(target_path)
    
    assert len(dataset) == len(targets), "size of dataset and teacher labels does not match"
    
    transform_test = transforms.Compose([
         transforms.ToTensor(), # first, convert image to PyTorch tensor
        transforms.Normalize((0.1307,), (0.3081,)) # normalize inputs
    ])
    
    testset = torchvision.datasets.MNIST(root=LOG_DIR_DATA, train=False, download=True, transform=transform_test)
    
    trainset = [(torch.FloatTensor(dataset[i]).unsqueeze(0), torch.tensor(targets[i])) for i in range(len(dataset)) if targets[i] != -1] #also need to recheck if we need this
    
    print("Number of samples for student training: {}".format(len(trainset)))
    
    train_loader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, num_workers=num_workers, shuffle=True)
    valid_loader = torch.utils.data.DataLoader(testset, batch_size=batch_size, num_workers=num_workers, shuffle=True)
    test_loader = torch.utils.data.DataLoader(testset, batch_size=batch_size, num_workers=num_workers, shuffle=True)
    
    
    return train_loader, valid_loader, test_loader

def get_noise_FMNIST_student(batch_size, validation_size=0.2):
    num_workers = 2
    
    path = LOG_DIR_DATA + "/noise_MNIST.npy"
    target_path = LOG_DIR_DATA + "/teacher_labels/noise_FMNIST.npy"
    
    dataset = np.load(path)
    targets = np.load(target_path)
    
    assert len(dataset) == len(targets), "size of dataset and teacher labels does not match"
    
    transform_test = transforms.Compose([
        transforms.ToTensor(), # first, convert image to PyTorch tensor
        transforms.Normalize((0.2860,), (0.3530,)) # normalize inputs
    ])

    testset = torchvision.datasets.FashionMNIST(root=LOG_DIR_DATA, train=False, download=True, transform=transform_test)
    
    trainset = [(torch.FloatTensor(dataset[i]).unsqueeze(0), torch.tensor(targets[i])) for i in range(len(dataset)) if targets[i] != -1] #also need to recheck if we need this

    
    train_loader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, num_workers=num_workers, shuffle=True)
    valid_loader = torch.utils.data.DataLoader(testset, batch_size=batch_size, num_workers=num_workers, shuffle=True)
    test_loader = torch.utils.data.DataLoader(testset, batch_size=batch_size, num_workers=num_workers, shuffle=True)
    
    
    return train_loader, valid_loader, test_loader

def get_FMNIST_student(batch_size, validation_size=0.2):
    num_workers = 2
    
    transform_train=transforms.Compose([
        transforms.ToTensor(), # first, convert image to PyTorch tensor
        transforms.Normalize((0.2860,), (0.3530,)) # normalize inputs
    ])

    transform_test = transforms.Compose([
        transforms.ToTensor(), # first, convert image to PyTorch tensor
        transforms.Normalize((0.2860,), (0.3530,)) # normalize inputs
    ])

    trainset = torchvision.datasets.FashionMNIST(root=LOG_DIR_DATA, train=True, download=True, transform=transform_train) #, transform=transform_train
    testset = torchvision.datasets.FashionMNIST(root=LOG_DIR_DATA, train=False, download=True, transform=transform_test)
    
    #end = int(len(trainset)*(1-validation_size))
    end=len(trainset)
    
    target_path = LOG_DIR_DATA + "/teacher_labels/FMNIST.npy"
    
    teacher_labels = np.load(target_path)
    
    partition_train = [[trainset[i][0], torch.tensor(teacher_labels[i])] for i in range(end) if teacher_labels[i]!= -1] #remove all datapoints, where we have no answer from the teacher ensemble
    partition_test = [testset[i] for i in range(len(testset))]
        
    print("Number of samples for student training: {}".format(len(partition_train)))
    
    
    train_loader = torch.utils.data.DataLoader(partition_train, batch_size=batch_size, num_workers=num_workers, shuffle=True)
    valid_loader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, num_workers=num_workers, shuffle=True)
    test_loader = torch.utils.data.DataLoader(partition_test, batch_size=batch_size, num_workers=num_workers, shuffle=True)
    
    return train_loader, valid_loader, test_loader

def get_dead_leaves_student(batch_size, validation_size=0.2):
    num_workers = 2
    
    path = LOG_DIR_DATA + "/dead_leaves-mixed.npy"
    target_path = LOG_DIR_DATA + "/teacher_labels/dead_leaves.npy"
    
    targets = np.load(target_path)
    
    images = np.load(path)
    
    """ #load .jpg dead_leave images and turn into grayscale and reduce dimension so it can be used for MNIST
    for image in os.listdir(path):
        images.append(ImageOps.grayscale(Image.open((path + image))).resize((28, 28)))
        
    #need to be normalized before putting into network
    images = np.array(images) """
    
    assert len(images) == len(targets)
    mean = images.mean()
    std = images.std()
    
    transform_test = transforms.Compose([
         transforms.ToTensor(), # first, convert image to PyTorch tensor
        transforms.Normalize((0.1307,), (0.3081,)) # normalize inputs
    ])
    
    testset = torchvision.datasets.MNIST(root=LOG_DIR_DATA, train=False, download=True, transform=transform_test)
    
    trainset = [(torch.FloatTensor((images[i]- mean)/std).unsqueeze(0), torch.tensor(targets[i])) for i in range(len(images)) if targets[i] != -1] #also need to recheck if we need this
    
    print("Number of samples for student training: {}".format(len(trainset)))
    
    train_loader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, num_workers=num_workers, shuffle=True)
    valid_loader = torch.utils.data.DataLoader(testset, batch_size=batch_size, num_workers=num_workers, shuffle=True)
    test_loader = torch.utils.data.DataLoader(testset, batch_size=batch_size, num_workers=num_workers, shuffle=True)
    
    
    return train_loader, valid_loader, test_loader

def get_dead_leaves_FMNIST_student(batch_size, validation_size=0.2):
    num_workers = 2
    
    path = LOG_DIR_DATA + "/dead_leaves-mixed.npy"
    target_path = LOG_DIR_DATA + "/teacher_labels/dead_leaves_FMNIST.npy"
    
    targets = np.load(target_path)
    
    images = np.load(path)
    
    """ #load .jpg dead_leave images and turn into grayscale and reduce dimension so it can be used for MNIST
    for image in os.listdir(path):
        images.append(ImageOps.grayscale(Image.open((path + image))).resize((28, 28)))
        
    #need to be normalized before putting into network
    images = np.array(images) """
    
    assert len(images) == len(targets)
    mean = images.mean()
    std = images.std()
    
    transform_test = transforms.Compose([
        transforms.ToTensor(), # first, convert image to PyTorch tensor
        transforms.Normalize((0.2860,), (0.3530,)) # normalize inputs
    ])

    testset = torchvision.datasets.FashionMNIST(root=LOG_DIR_DATA, train=False, download=True, transform=transform_test)
    
    trainset = [(torch.FloatTensor((images[i]- mean)/std).unsqueeze(0), torch.tensor(targets[i])) for i in range(len(images)) if targets[i] != -1] #also need to recheck if we need this
    
    print("Number of samples for student training: {}".format(len(trainset)))
    
    train_loader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, num_workers=num_workers, shuffle=True)
    valid_loader = torch.utils.data.DataLoader(testset, batch_size=batch_size, num_workers=num_workers, shuffle=True)
    test_loader = torch.utils.data.DataLoader(testset, batch_size=batch_size, num_workers=num_workers, shuffle=True)
    
    
    return train_loader, valid_loader, test_loader

def get_stylegan_student(batch_size, validation_size=0.2):
    num_workers=4


    path = LOG_DIR_DATA + "/stylegan-oriented.npy"
    target_path = LOG_DIR_DATA + "/teacher_labels/stylegan.npy"
    
    targets = np.load(target_path)
    
    images = np.load(path)
    
    """ #load .jpg dead_leave images and turn into grayscale and reduce dimension so it can be used for MNIST
    for image in os.listdir(path):
        images.append(ImageOps.grayscale(Image.open((path + image))).resize((28, 28)))
        
    #need to be normalized before putting into network
    images = np.array(images) """
    
    assert len(images) == len(targets)
    mean = images.mean()
    std = images.std()
    
    transform_test = transforms.Compose([
         transforms.ToTensor(), # first, convert image to PyTorch tensor
        transforms.Normalize((0.1307,), (0.3081,)) # normalize inputs
    ])
    
    testset = torchvision.datasets.MNIST(root=LOG_DIR_DATA, train=False, download=True, transform=transform_test)
    
    trainset = [(torch.FloatTensor((images[i]- mean)/std).unsqueeze(0), torch.tensor(targets[i])) for i in range(len(images)) if targets[i] != -1] #also need to recheck if we need this
    
    print("Number of samples for student training: {}".format(len(trainset)))
    
    train_loader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, num_workers=num_workers, shuffle=True)
    valid_loader = torch.utils.data.DataLoader(testset, batch_size=batch_size, num_workers=num_workers, shuffle=True)
    test_loader = torch.utils.data.DataLoader(testset, batch_size=batch_size, num_workers=num_workers, shuffle=True)
    
    
    return train_loader, valid_loader, test_loader

def get_stylegan_FMNIST_student(batch_size, validation_size=0.2):
    num_workers=4


    path = LOG_DIR_DATA + "/stylegan-oriented.npy"
    target_path = LOG_DIR_DATA + "/teacher_labels/stylegan_FMNIST.npy"
    
    targets = np.load(target_path)
    
    images = np.load(path)
    
    """ #load .jpg dead_leave images and turn into grayscale and reduce dimension so it can be used for MNIST
    for image in os.listdir(path):
        images.append(ImageOps.grayscale(Image.open((path + image))).resize((28, 28)))
        
    #need to be normalized before putting into network
    images = np.array(images) """
    
    assert len(images) == len(targets)
    mean = images.mean()
    std = images.std()
    
    transform_test = transforms.Compose([
        transforms.ToTensor(), # first, convert image to PyTorch tensor
        transforms.Normalize((0.2860,), (0.3530,)) # normalize inputs
    ])

    testset = torchvision.datasets.FashionMNIST(root=LOG_DIR_DATA, train=False, download=True, transform=transform_test)
    
    trainset = [(torch.FloatTensor((images[i]- mean)/std).unsqueeze(0), torch.tensor(targets[i])) for i in range(len(images)) if targets[i] != -1] #also need to recheck if we need this
    
    print("Number of samples for student training: {}".format(len(trainset)))
    
    train_loader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, num_workers=num_workers, shuffle=True)
    valid_loader = torch.utils.data.DataLoader(testset, batch_size=batch_size, num_workers=num_workers, shuffle=True)
    test_loader = torch.utils.data.DataLoader(testset, batch_size=batch_size, num_workers=num_workers, shuffle=True)
    
    
    return train_loader, valid_loader, test_loader

def get_FractalDB_student(batch_size, validation_size=0.2):
    num_workers=4


    path = LOG_DIR_DATA + "/FractalDB.npy"
    target_path = LOG_DIR_DATA + "/teacher_labels/FractalDB.npy"
    
    targets = np.load(target_path)
    
    images = np.load(path)
    
    """ #load .jpg dead_leave images and turn into grayscale and reduce dimension so it can be used for MNIST
    for image in os.listdir(path):
        images.append(ImageOps.grayscale(Image.open((path + image))).resize((28, 28)))
        
    #need to be normalized before putting into network
    images = np.array(images) """
    
    assert len(images) == len(targets)
    mean = images.mean()
    std = images.std()
    
    transform_test = transforms.Compose([
         transforms.ToTensor(), # first, convert image to PyTorch tensor
        transforms.Normalize((0.1307,), (0.3081,)) # normalize inputs
    ])
    
    testset = torchvision.datasets.MNIST(root=LOG_DIR_DATA, train=False, download=True, transform=transform_test)
    
    trainset = [(torch.FloatTensor((images[i]- mean)/std).unsqueeze(0), torch.tensor(targets[i])) for i in range(len(images)) if targets[i] != -1] #also need to recheck if we need this
    
    print("Number of samples for student training: {}".format(len(trainset)))
    
    train_loader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, num_workers=num_workers, shuffle=True)
    valid_loader = torch.utils.data.DataLoader(testset, batch_size=batch_size, num_workers=num_workers, shuffle=True)
    test_loader = torch.utils.data.DataLoader(testset, batch_size=batch_size, num_workers=num_workers, shuffle=True)
    
    
    return train_loader, valid_loader, test_loader

def get_FractalDB_FMNIST_student(batch_size, validation_size=0.2):
    num_workers=4


    path = LOG_DIR_DATA + "/FractalDB.npy"
    target_path = LOG_DIR_DATA + "/teacher_labels/FractalDB_FMNIST.npy"
    
    targets = np.load(target_path)
    
    images = np.load(path)
    
    """ #load .jpg dead_leave images and turn into grayscale and reduce dimension so it can be used for MNIST
    for image in os.listdir(path):
        images.append(ImageOps.grayscale(Image.open((path + image))).resize((28, 28)))
        
    #need to be normalized before putting into network
    images = np.array(images) """
    
    assert len(images) == len(targets)
    mean = images.mean()
    std = images.std()
    
    transform_test = transforms.Compose([
        transforms.ToTensor(), # first, convert image to PyTorch tensor
        transforms.Normalize((0.2860,), (0.3530,)) # normalize inputs
    ])

    testset = torchvision.datasets.FashionMNIST(root=LOG_DIR_DATA, train=False, download=True, transform=transform_test)
    
    trainset = [(torch.FloatTensor((images[i]- mean)/std).unsqueeze(0), torch.tensor(targets[i])) for i in range(len(images)) if targets[i] != -1] #also need to recheck if we need this
    
    print("Number of samples for student training: {}".format(len(trainset)))
    
    train_loader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, num_workers=num_workers, shuffle=True)
    valid_loader = torch.utils.data.DataLoader(testset, batch_size=batch_size, num_workers=num_workers, shuffle=True)
    test_loader = torch.utils.data.DataLoader(testset, batch_size=batch_size, num_workers=num_workers, shuffle=True)
    
    
    return train_loader, valid_loader, test_loader

def get_Shaders21k_student(batch_size, validation_size=0.2):
    num_workers=4


    path = LOG_DIR_DATA + "/Shaders21k.npy"
    target_path = LOG_DIR_DATA + "/teacher_labels/Shaders21k.npy"
    
    targets = np.load(target_path)
    
    images = np.load(path)
    
    """ #load .jpg dead_leave images and turn into grayscale and reduce dimension so it can be used for MNIST
    for image in os.listdir(path):
        images.append(ImageOps.grayscale(Image.open((path + image))).resize((28, 28)))
        
    #need to be normalized before putting into network
    images = np.array(images) """
    
    assert 100000 == len(targets)
    mean = images.mean()
    std = images.std()
    
    transform_test = transforms.Compose([
         transforms.ToTensor(), # first, convert image to PyTorch tensor
        transforms.Normalize((0.1307,), (0.3081,)) # normalize inputs
    ])
    
    testset = torchvision.datasets.MNIST(root=LOG_DIR_DATA, train=False, download=True, transform=transform_test)
    
    num_points = 100000
    if len(images) < num_points:
        num_points = len(images)
        
    trainset = [(torch.FloatTensor((images[i]- mean)/std).unsqueeze(0), torch.tensor(targets[i])) for i in range(num_points) if targets[i] != -1] #also need to recheck if we need this
    
    print("Number of samples for student training: {}".format(len(trainset)))
    
    train_loader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, num_workers=num_workers, shuffle=True)
    valid_loader = torch.utils.data.DataLoader(testset, batch_size=batch_size, num_workers=num_workers, shuffle=True)
    test_loader = torch.utils.data.DataLoader(testset, batch_size=batch_size, num_workers=num_workers, shuffle=True)
    
    
    return train_loader, valid_loader, test_loader

def get_Shaders21k_FMNIST_student(batch_size, validation_size=0.2):
    num_workers=4


    path = LOG_DIR_DATA + "/Shaders21k.npy"
    target_path = LOG_DIR_DATA + "/teacher_labels/Shaders21k_FMNIST.npy"
    
    targets = np.load(target_path)
    
    images = np.load(path)
    
    """ #load .jpg dead_leave images and turn into grayscale and reduce dimension so it can be used for MNIST
    for image in os.listdir(path):
        images.append(ImageOps.grayscale(Image.open((path + image))).resize((28, 28)))
        
    #need to be normalized before putting into network
    images = np.array(images) """
    
    assert 100000 == len(targets)
    mean = images.mean()
    std = images.std()
    
    transform_test = transforms.Compose([
        transforms.ToTensor(), # first, convert image to PyTorch tensor
        transforms.Normalize((0.2860,), (0.3530,)) # normalize inputs
    ])

    testset = torchvision.datasets.FashionMNIST(root=LOG_DIR_DATA, train=False, download=True, transform=transform_test)
    
    num_points = 100000
    if len(images) < num_points:
        num_points = len(images)
        
    trainset = [(torch.FloatTensor((images[i]- mean)/std).unsqueeze(0), torch.tensor(targets[i])) for i in range(num_points) if targets[i] != -1] #also need to recheck if we need this
    
    print("Number of samples for student training: {}".format(len(trainset)))
    
    train_loader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, num_workers=num_workers, shuffle=True)
    valid_loader = torch.utils.data.DataLoader(testset, batch_size=batch_size, num_workers=num_workers, shuffle=True)
    test_loader = torch.utils.data.DataLoader(testset, batch_size=batch_size, num_workers=num_workers, shuffle=True)
    
    
    return train_loader, valid_loader, test_loader


def get_MNIST_FMNIST_student(batch_size, validation_size=0.2):
    num_workers = 2
    
    transform_train=transforms.Compose([
        transforms.ToTensor(), # first, convert image to PyTorch tensor
        transforms.Normalize((0.1307,), (0.3081,)) # normalize inputs
    ])

    trainset = torchvision.datasets.MNIST(root=LOG_DIR_DATA, train=True, download=True, transform=transform_train) #, transform=transform_train
    
    transform_test = transforms.Compose([
        transforms.ToTensor(), # first, convert image to PyTorch tensor
        transforms.Normalize((0.2860,), (0.3530,)) # normalize inputs
    ])

    
    testset = torchvision.datasets.FashionMNIST(root=LOG_DIR_DATA, train=False, download=True, transform=transform_test)
    
    
    target_path = LOG_DIR_DATA + "/teacher_labels/MNIST_FMNIST.npy"
    
    teacher_labels = np.load(target_path)
    
    partition_train = [[trainset[i][0], torch.tensor(teacher_labels[i])] for i in range(len(teacher_labels)) if teacher_labels[i]!= -1] #remove all datapoints, where we have no answer from the teacher ensemble
    
    
    
    train_loader = torch.utils.data.DataLoader(partition_train, batch_size=batch_size, num_workers=num_workers, shuffle=True)
    valid_loader = torch.utils.data.DataLoader(testset, batch_size=batch_size, num_workers=num_workers, shuffle=True)
    test_loader = torch.utils.data.DataLoader(testset, batch_size=batch_size, num_workers=num_workers, shuffle=True)
    
    return train_loader, valid_loader, test_loader
    
def get_dead_leaves_CIFAR10_student(batch_size, validation_size=0.2):
    
    num_workers = 2
    path = LOG_DIR_DATA + "/dead_leaves-mixed_CIFAR10.npy"
    target_path = LOG_DIR_DATA + "/teacher_labels/dead_leaves_CIFAR10.npy"
    
    targets = np.load(target_path)
    
    images = np.load(path)
    
    num_points = 100000
    if len(images) < num_points:
        num_points = len(images)

    mean = images.mean()
    std = images.std()
    trainset = [(torch.FloatTensor((images[i]- mean)/std).permute(2, 0, 1), torch.tensor(targets[i])) for i in range(num_points) if targets[i] != -1]
    
    print("Number of samples for student training: {}".format(len(trainset)))
    
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.49421429, 0.4851314, 0.45040911), (0.24665252, 0.24289226, 0.26159238)),
    ])
    
    testset = torchvision.datasets.CIFAR10(root=LOG_DIR_DATA, train=False, download=True, transform=transform_test) #, transform=transform_test

    train_loader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, num_workers=num_workers, shuffle=True)
    valid_loader = torch.utils.data.DataLoader(testset, batch_size=batch_size, num_workers=num_workers, shuffle=True)
    test_loader = torch.utils.data.DataLoader(testset, batch_size=batch_size, num_workers=num_workers, shuffle=True)
    
    return train_loader, valid_loader, test_loader

def get_Shaders21k_CIFAR10_student(batch_size, validation_size=0.2):
    num_workers = 2
    path = LOG_DIR_DATA + "/Shaders21k_CIFAR10.npy"
    target_path = LOG_DIR_DATA + "/teacher_labels/Shaders21k_CIFAR10.npy"
    
    targets = np.load(target_path)
    
    images = np.load(path)
    
    num_points = 100000
    if len(images) < num_points:
        num_points = len(images)

    mean = images.mean()
    std = images.std()
    trainset = [(torch.FloatTensor((images[i]- mean)/std).permute(2, 0, 1), torch.tensor(targets[i])) for i in range(num_points) if targets[i] != -1]
    
    print("Number of samples for student training: {}".format(len(trainset)))
    
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.49421429, 0.4851314, 0.45040911), (0.24665252, 0.24289226, 0.26159238)),
    ])
    
    testset = torchvision.datasets.CIFAR10(root=LOG_DIR_DATA, train=False, download=True, transform=transform_test) #, transform=transform_test
     

    train_loader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, num_workers=num_workers, shuffle=True)
    valid_loader = torch.utils.data.DataLoader(testset, batch_size=batch_size, num_workers=num_workers, shuffle=True)
    test_loader = torch.utils.data.DataLoader(testset, batch_size=batch_size, num_workers=num_workers, shuffle=True)
    
    return train_loader, valid_loader, test_loader

def get_stylegan_CIFAR10_student(batch_size, validation_size=0.2):
    
    num_workers = 2
    path = LOG_DIR_DATA + "/stylegan_CIFAR10.npy"
    target_path = LOG_DIR_DATA + "/teacher_labels/stylegan_CIFAR10.npy"
    
    targets = np.load(target_path)
    
    images = np.load(path)

    mean = images.mean()
    std = images.std()
    trainset = [(torch.FloatTensor((images[i]- mean)/std).permute(2, 0, 1), torch.tensor(targets[i])) for i in range(len(images)) if targets[i] != -1]
    
    print("Number of samples for student training: {}".format(len(trainset)))
    
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.49421429, 0.4851314, 0.45040911), (0.24665252, 0.24289226, 0.26159238)),
    ])
    
    testset = torchvision.datasets.CIFAR10(root=LOG_DIR_DATA, train=False, download=True, transform=transform_test) 

    train_loader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, num_workers=num_workers, shuffle=True)
    valid_loader = torch.utils.data.DataLoader(testset, batch_size=batch_size, num_workers=num_workers, shuffle=True)
    test_loader = torch.utils.data.DataLoader(testset, batch_size=batch_size, num_workers=num_workers, shuffle=True)
    
    return train_loader, valid_loader, test_loader



def prepare_datasets_for_diet_pate():


    print("Currently preparing dead_leaves-mixed")
    path = LOG_DIR_DATA + "/dead_leaves-mixed/"
    
    images=[]
    images_grey = []
    for image in os.listdir(path):
        images.append(Image.open(path + image).resize((32, 32)))
        images_grey.append(ImageOps.grayscale(Image.open(path + image)).resize((28, 28)))
    
    assert len(images) != 0, f"Dead leaves mixed does not exist at path {path}"

    images = np.array(images)
    print(len(images))
    images_grey = np.array(images_grey)

    path_grey = LOG_DIR_DATA + "dead_leaves-mixed.npy"
    path = LOG_DIR_DATA + "/dead_leaves-mixed_CIFAR10.npy"
    np.save(path, images)
    np.save(path_grey, images_grey)



    print("Currently preparing Gaussian noise")
    pate_data.create_Gaussian_noise("MNIST", 60000)
    pate_data.create_Gaussian_noise("CIFAR10", 60000)



    print("Currently preparing Shaders21k")
    path = LOG_DIR_DATA + "/shaders21k/"
    images=[]
    images_grey = []
    for image in os.listdir(path):
        images.append(Image.open(path + image).resize((32, 32)))
        images_grey.append(ImageOps.grayscale(Image.open(path + image)).resize((28, 28)))
    
    assert len(images) != 0, f"Shaders21k MixUp does not exist at path {path}"

    images = np.array(images)
    print(len(images))
    images_grey = np.array(images_grey)

    path_grey = LOG_DIR_DATA + "Shaders21k.npy"
    path = LOG_DIR_DATA + "/Shaders21k_CIFAR10.npy"



    print("Currently preparing StyleGAN")
    path = LOG_DIR_DATA + "/stylegan-oriented/"

    images=[]
    images_grey = []
    for image in os.listdir(path):
        images.append(Image.open(path + image).resize((32, 32)))
        images_grey.append(ImageOps.grayscale(Image.open(path + image)).resize((28, 28)))
    
    assert len(images) != 0, f"StyleGAN oriented does not exist at path {path}"

    images = np.array(images)
    print(len(images))
    images_grey = np.array(images_grey)

    path_grey = LOG_DIR_DATA + "stylegan-oriented.npy"
    path = LOG_DIR_DATA + "/stylegan_CIFAR10.npy"


    print("Currently preparing FractalDB")

    path = LOG_DIR_DATA + "/FractalDB/"
    
    images=[]
    
    for image in os.listdir(path):
        images.append(ImageOps.grayscale(Image.open((path + image))).resize((28, 28)))
    

    assert len(images) != 0, f"FractalDB does not exist at path {path}"

    #need to be normalized before putting into network
    images = np.array(images) 
    path = LOG_DIR_DATA + "/FractalDB.npy"
    np.save(path, images)
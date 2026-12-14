# DIET-PATE: PATE without Public In-Distribution Data for Centralized and Distributed Private Learning

## Abstract
PATE (Private Aggregation of Teacher Ensembles) is a canonical framework for differentially private learning, but it depends on unlabeled public data from the same distribution as the private training data. This requirement is often unrealistic in sensitive domains and limits the applicability of PATE in distributed collaborative learning. To solve the problem, we introduce the DIET-PATE framework that removes this assumption on public in-distribution data. Therefore, it jointly leverages (1) programmatically generated synthetic data to pretrain teachers and student without consuming privacy budget, and (2) data-free knowledge distillation to mitigate the covariate shift when transferring knowledge using out-of-distribution synthetic queries. Furthermore, we show that our approach seamlessly extends to CaPC (Confidential and Private Collaborative) learning, where only PATE can be used to provide privacy guarantees since teacher models are trained by different entities and exchange knowledge only via labels. Therefore, we propose DIET-CaPC, which replaces CaPC’s encrypted private queries with non-private synthetic queries and trains a single shared student model from privately aggregated labels. This removes the main computational bottleneck of private inference in CaPC while preserving PATE-style differential privacy guarantees. Together, DIET-PATE and DIET-CaPC make PATE-based private learning practical without public in-distribution data.


## Preparation

### Installing requirements

The code was run in python 3.12.4, the requirements can be installed with ``` pip install -r requirements.txt```

### Setting up the data and models

To run this code, you will need to generate the synthetic datasets Shaders21k (https://github.com/mbaradad/shaders21k/tree/main), FractalDB (https://github.com/hirokatsukataoka16/FractalDB-Pretrained-ResNet-PyTorch), StyleGAN-oriented and Dead Leaves (https://github.com/mbaradad/learning_with_noise).
They have to be stored in LOG_DIR_DATA, which you have to set manually. The data has to be stored in subfolders: "/shaders21k/", "/FractalDB/", "/stylegan-oriented/" and "/dead_leaves-mixed/" respectively.  

Further you will have to use the SimCLR framework (https://github.com/sthalles/SimCLR) to pretrain ResNet18 on the synthetic data. The changes to the SimCLR framework to fit to the task at hand are stored in SimCLR_changes. Copy the files in SimCLR_changes over the corresponding files of the SimCLR repository (`run.py`, `simclr.py`, `data_aug/contrastive_learning_dataset.py`, `models/resnet_simclr.py`) and start the backbone training with `python run.py -data <path to synthetic data> -dataset-name <dataset>`; add `--single_channel` for the grayscale backbones. 

Finally in the diet_pate.py file execute the ```datasets_pate.prepare_datasets_for_diet_pate()``` function. This prepares all the data for the knowledge transfer.

## Executing DIET-PATE

The simplest way to start with the experiments is to first perform a full training run which trains all the teachers and a first student model. This can also be used to test if the datasets are stored correctly and the data directories have the correct naming across all files.

In the diet_pate.py file execute the full_run() function

```full_run(target_dataset="MNIST", transfer_dataset="MNIST", backbone_name="stylegan", nb_teachers=200, SSL_teachers=True, train_teachers=True, epsilon=5,  BN_trick=True) ```

and 

```full_run(target_dataset="MNIST", transfer_dataset="MNIST", backbone_name=None, nb_teachers=200, SSL_teachers=False, train_teachers=True, epsilon=5,  BN_trick=False) ```

You can then repeat the same for CIFAR10 by switching target_dataset and transfer_dataset to CIFAR10. For CIFAR10 use 50 teachers and for TissueMNIST 250. 

For the different methods, you will have to specify the variables as follows:

PATE : ```backbone_name=None, SSL_teachers=False, BN_trick=False ```  
DataFreeKD: ```backbone_name=None, SSL_teachers=False, BN_trick=True ```  
Pretraining: ```backbone_name=stylegan, SSL_teachers=True, BN_trick=False ```  
DIET-PATE: ```backbone_name=stylegan, SSL_teachers=True, BN_trick=True ```  

The function ```pate_data.query_teachers()``` is used to query the teachers, either with DataFreeKD (BN_trick=True) or with DIET-PATE (BN_trick=True, SSL=True). The answeres from the teachers are then stored at /vote_array/transfer_dataset.npy.  

The vote array is then given as input to the PATE privacy accounting via ```pate_main.inference_pate()``` and the final labels are stored at /teacher_labels/transfer_dataset.npy.  

Finally the answered queries are used to train a student model.


## Experimental results

The file plots.py was used to generate the main results for the plots in the paper.

The experiments for the CaPC results can be found in capc.py 

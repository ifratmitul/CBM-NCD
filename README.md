# Explainable Novel Category Discovery in Semantic Concept Space

## Abstract
Novel category discovery aims to identify unseen classes from unlabeled data by transferring knowledge from labeled categories, but most existing methods perform discovery in opaque latent feature spaces. As a result, they may separate novel categories accurately while providing little insight into what semantic evidence defines each discovered group. 
We propose xNCD, an explainable novel category discovery framework that performs both representation-based discovery and pseudo-label assignment directly in a structured semantic concept space. Instead of clustering arbitrary deep features, xNCD learns a label-free concept representation by aligning visual features with vision-language similarity priors from pretrained multimodal models, and then applies a unified labeled-and-unlabeled self-labeling objective over concept-space logits. This design makes each discovered category explainable by construction through stable concept signatures and instance-level concept evidence. 
Theoretically, we show that routing discovery through a semantic concept bottleneck induces a strict restriction of the feature-space hypothesis class, excluding a large family of unconstrained decision rules and biasing induced partitions toward semantically interpretable concept coordinates. 
Experiments on CIFAR-10, CIFAR-100, and CUB-200 demonstrate that xNCD preserves strong discovery performance while providing intrinsic explanations. Under task-agnostic evaluation, xNCD achieves 92.63% overall accuracy on CIFAR-10, close to UNO’s 93.4%, and improves CIFAR-100 overall accuracy from 73.2% to 76.45%, while being the only compared method that provides human-readable cluster- and instance-level explanations. 

---

## Table of Contents

- [Installation](#installation)
- [Datasets](#datasets)
- [Training Pipeline](#training-pipeline)
  - [Stage 1: Pretraining](#stage-1-pretraining)
  - [Stage 2: Concept Layer Training](#stage-2-concept-layer-training)
  - [Stage 3: Novel Class Discovery](#stage-3-novel-class-discovery)
- [Evaluation Metrics](#evaluation-metrics)
- [Visualization](#visualization)

---

## Installation

### Requirements

- Python 3.8+
- PyTorch 1.12+
- PyTorch Lightning 2.0+
- CUDA 11.x
- CLIP (OpenAI)

### Setup

```bash
# Clone the repository
# Code is provided as anonymous supplemental material.
# Extract the submitted zip file and navigate to the directory:
cd `name_of_folder/`
# Run the environment setup script
bash env-setup.sh

# Activate the environment
conda activate CB-NCD
```

## Datasets

Our code supports the following datasets:

| Dataset | Total Classes | Labeled | Unlabeled | Architecture |
|---------|---------------|---------|-----------|--------------|
| CIFAR-10 | 10 | 5 | 5 | ResNet-18 |
| CIFAR-100 | 100 | 80 | 20 | ResNet-18 |
| ImageNet | 912 | 882 | 30 | ResNet-18 | 
| CUB-200-2011 | 200 | 170 | 30 | ResNet-50 |


**Note on ImageNet:** ImageNet experiments are currently running at the time of submission. Results will be included in the camera-ready version if the paper is accepted. The full training pipeline and configuration file (`job_imagenet.yml`) are provided for reproducibility.

### Dataset Preparation

**CIFAR-10/100**: Downloaded automatically with `--download` flag.

**Imagenet**: Needs to download `Imagenet1k`

**CUB-200-2011**:
```bash
# Download and extract
wget https://data.caltech.edu/records/65de6-vp158/files/CUB_200_2011.tgz
tar -xzf CUB_200_2011.tgz -C datasets/

# After that run this to prepare original CUB concept vocabulary or combined with generated one.
python create_cub_concepts.py
```

---

## Training Pipeline

xNCD follows a three-stage training pipeline. For complete configurations including all hyperparameters, refer to the job files:

- CIFAR-10: `job.yml`
- CIFAR-100: `job_cifar100.yml`
- CUB-200: `job_cub.yml`
- Imagenet: `job_imagenet.yml`

**Runing the .yml file will run the full pipleline for its respctive dataset. Adjust the path and hyperparameters as per your configuration**

## Evaluation Metrics

xNCD reports the following metrics:

| Metric | Description | Computed On |
|--------|-------------|-------------|
| **Labeled Accuracy** | Classification accuracy | Labeled (known) classes |
| **Unlabeled Accuracy** | Clustering accuracy via Hungarian matching | Unlabeled (novel) classes |
| **All Accuracy** | Overall accuracy (incremental setting) | All classes |
| **NMI** | Normalized Mutual Information | Novel classes |
| **ARI** | Adjusted Rand Index | Novel classes |

Metrics are logged to Weights & Biases:
- `lab/test/acc` - Labeled class accuracy
- `unlab/test/acc/best` - Best head clustering accuracy on novel classes
- `unlab/test/nmi/best` - Best head NMI
- `unlab/test/ari/best` - Best head ARI


## Visualization

After training, use the provided Jupyter notebooks for visualization:

- `cifar10/cifar100_ncd_visualization.ipynb` - CIFAR-10/100 cluster and concept analysis
- `cub_ncd_visualization.ipynb` - CUB-200 fine-grained concept visualization



## Running on Kubernetes

Job configuration files are provided for running on Kubernetes clusters:

```bash
# Submit CIFAR-10 job
kubectl apply -f job.yml

# Submit CIFAR-100 job
kubectl apply -f job_cifar100.yml

# Submit CUB-200 job
kubectl apply -f job_cub.yml

# Submit Imagenet job
kubectl apply -f job_imagenet.yml

# Check job status
kubectl get jobs -n your-namespace
kubectl logs job/cb-ncd-cifar100 -n your-namespace
```

--
## Cluster-Level Signatures
<p align="center">
  <img src="output/cluster_N2_profile_balanced.png" width="49%"/>
  <img src="output/cluster_N4_profile_balanced.png" width="49%"/>
</p>

-- 
## Instance-Level Explanations

<p align="center">
  <img src="output/sample_2_image.png" width="12%"/>
  <img src="output/sample_2_concepts.png" width="35%"/>
  &nbsp;&nbsp;&nbsp;
  <img src="output/sample_7_image.png" width="12%"/>
  <img src="output/sample_7_concepts.png" width="35%"/>
</p>
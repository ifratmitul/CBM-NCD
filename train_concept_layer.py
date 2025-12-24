"""
train_concept_layer.py

Stage 2b: Train Concept Bottleneck Layer using CLIP Alignment
This script trains the concept projection layer W_c that maps 
UNO encoder features to interpretable concept space.

Based on Label-Free CBM approach (Oikarinen et al., ICLR 2023)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os
import random
from tqdm import tqdm
from argparse import ArgumentParser
from datetime import datetime

# Import from Label-Free CBM
from utils.similarity import cos_similarity_cubed_single
import clip

# Import from UNO
from utils.data import get_datamodule
from utils.nets import MultiHeadResNet


class ConceptProjection(nn.Module):
    """
    Learnable projection layer that maps encoder features to concept space.
    Trained to align with CLIP's understanding of concepts.
    """
    def __init__(self, feature_dim, num_concepts):
        super().__init__()
        self.projection = nn.Linear(feature_dim, num_concepts, bias=False)
        
    def forward(self, features):
        """
        Args:
            features: [batch_size, feature_dim] encoder outputs
        Returns:
            concepts: [batch_size, num_concepts] concept activations
        """
        return self.projection(features)


def load_uno_encoder(checkpoint_path, arch, low_res):
    """
    Load pretrained encoder from Stage 1 checkpoint.
    
    Args:
        checkpoint_path: Path to UNO pretrained checkpoint
        arch: Architecture name (e.g., 'resnet18')
        low_res: Whether using CIFAR (low-res modification)
    
    Returns:
        encoder: Pretrained encoder (eval mode, frozen)
        feat_dim: Feature dimension of encoder output
    """
    print(f"\n{'='*60}")
    print(f"Loading pretrained encoder from: {checkpoint_path}")
    print(f"{'='*60}\n")
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    
    # Extract encoder state dict from PyTorch Lightning checkpoint
    if 'state_dict' in checkpoint:
        # Standard PL checkpoint format
        state_dict = checkpoint['state_dict']
        encoder_state = {}
        for key, value in state_dict.items():
            if key.startswith('model.encoder.'):
                # Remove 'model.encoder.' prefix
                new_key = key.replace('model.encoder.', '')
                encoder_state[new_key] = value
    else:
        # Direct encoder state dict
        encoder_state = checkpoint
    
    # Create encoder architecture
    from torchvision import models
    encoder = models.__dict__[arch]()
    feat_dim = encoder.fc.weight.shape[1]
    encoder.fc = nn.Identity()
    
    # Apply low-res modifications for CIFAR
    if low_res:
        encoder.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        encoder.maxpool = nn.Identity()
    
    # Load weights
    encoder.load_state_dict(encoder_state)
    encoder.eval()
    
    print(f"Loaded encoder: {arch}")
    print(f"Feature dimension: {feat_dim}")
    print(f"Low-res mode: {low_res}\n")
    
    return encoder, feat_dim


def load_concepts(concept_set_path):
    """
    Load pre-filtered concepts from text file.
    
    Args:
        concept_set_path: Path to .txt file with one concept per line
    
    Returns:
        concepts: List of concept strings
    """
    print(f"\n{'='*60}")
    print(f"Loading concepts from: {concept_set_path}")
    print(f"{'='*60}\n")
    
    with open(concept_set_path, 'r') as f:
        concepts = [line.strip() for line in f.readlines() if line.strip()]
    
    print(f"✓ Loaded {len(concepts)} concepts")
    print(f"✓ Sample concepts: {concepts[:5]}\n")
    
    return concepts


@torch.no_grad()
def extract_features(encoder, dataloader, device):
    """
    Extract features from all images using pretrained encoder.
    
    Args:
        encoder: Pretrained encoder (frozen)
        dataloader: DataLoader with images
        device: torch device
    
    Returns:
        features: [N, feat_dim] stacked features
        labels: [N] ground truth labels (for validation)
    """
    print(f"\n{'='*60}")
    print(f"Extracting features from encoder...")
    print(f"{'='*60}\n")
    
    all_features = []
    all_labels = []
    
    encoder.eval()
    for images, labels in tqdm(dataloader, desc="Extracting features"):
        # Handle multi-crop transforms (returns list of tensors)
        if isinstance(images, list):
            images = images[0]  # Use first (large) crop only
        images = images.to(device)
        features = encoder(images)
        
        all_features.append(features.cpu())
        all_labels.append(labels)
    
    features = torch.cat(all_features, dim=0)
    labels = torch.cat(all_labels, dim=0)
    
    print(f"\n✓ Extracted features: {features.shape}")
    print(f"✓ Labels: {labels.shape}\n")
    
    return features, labels


@torch.no_grad()
def compute_clip_features(clip_model, dataloader, concepts, device, dataset_name="CIFAR10"):
    """
    Compute CLIP embeddings for images and concepts.

    Args:
        clip_model: CLIP model
        dataloader: DataLoader with images
        concepts: List of concept strings
        device: torch device
        dataset_name: Name of dataset (for normalization parameters)

    Returns:
        image_features: [N, clip_dim] CLIP image embeddings
        text_features: [K, clip_dim] CLIP text embeddings
        clip_matrix: [N, K] similarity matrix P
    """
    from torchvision import transforms

    print(f"\n{'='*60}")
    print(f"Computing CLIP embeddings...")
    print(f"{'='*60}\n")

    # 1. Compute CLIP text features (concept embeddings)
    print("Computing text embeddings for concepts...")
    text_tokens = clip.tokenize([f"{concept}" for concept in concepts]).to(device)

    # Process in batches to avoid OOM
    batch_size = 256
    text_features_list = []
    for i in tqdm(range(0, len(text_tokens), batch_size), desc="Text embeddings"):
        batch = text_tokens[i:i+batch_size]
        text_feats = clip_model.encode_text(batch)
        text_feats = F.normalize(text_feats, dim=1)
        text_features_list.append(text_feats.cpu())

    text_features = torch.cat(text_features_list, dim=0)

    print(f"Text features: {text_features.shape}\n")

    # 2. Compute CLIP image features
    # CLIP expects 224x224 images, so we need to resize from CIFAR's 32x32
    print("Computing image embeddings...")
    print("Note: Resizing images to 224x224 for CLIP...")
    all_image_features = []

    # Create a resize transform to upsample small images to CLIP's expected size
    # CLIP's preprocessing expects PIL images, so we'll use a simple resize for tensors
    clip_resize = transforms.Compose([
        transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.Normalize(
            mean=(0.48145466, 0.4578275, 0.40821073),
            std=(0.26862954, 0.26130258, 0.27577711)
        )
    ])

    # Denormalize transform (undo UNO's normalization to get back to [0,1] range)
    # Select normalization values based on dataset
    if "CIFAR" in dataset_name:
        # CIFAR normalization: mean=(0.4914, 0.4822, 0.4465), std=(0.2023, 0.1994, 0.2010)
        data_mean = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1).to(device)
        data_std = torch.tensor([0.2023, 0.1994, 0.2010]).view(1, 3, 1, 1).to(device)
    else:
        # ImageNet normalization: mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)
        data_mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(device)
        data_std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(device)

    for images, _ in tqdm(dataloader, desc="Image embeddings"):
        # Handle multi-crop transforms (returns list of tensors)
        if isinstance(images, list):
            images = images[0]  # Use first (large) crop only
        images = images.to(device)

        # Denormalize from UNO preprocessing (back to [0,1] range)
        images = images * data_std + data_mean
        images = images.clamp(0, 1)

        # Resize to 224x224 and apply CLIP normalization
        images = clip_resize(images)

        image_feats = clip_model.encode_image(images)
        image_feats = F.normalize(image_feats, dim=1)
        all_image_features.append(image_feats.cpu())

    image_features = torch.cat(all_image_features, dim=0)

    print(f"Image features: {image_features.shape}\n")

    # 3. Compute CLIP activation matrix P = E_I(x) @ E_T(c)^T
    # Convert to float32 for CPU matrix multiplication (half precision not supported on CPU)
    print("Computing CLIP activation matrix P...")
    image_features = image_features.float()
    text_features = text_features.float()
    clip_matrix = image_features @ text_features.T

    print(f"CLIP matrix P: {clip_matrix.shape}")
    print(f"P range: [{clip_matrix.min():.3f}, {clip_matrix.max():.3f}]\n")

    return image_features.to(device), text_features.to(device), clip_matrix.to(device)


def train_projection_layer(projection, train_features, train_clip_matrix,
                           val_features, val_clip_matrix, args, device):
    """
    Train concept projection layer W_c using CLIP alignment.

    Follows Label-Free CBM training procedure exactly:
    - Check validation every 50 iterations
    - Save best weights when validation improves
    - Stop when validation loss starts increasing
    - Restore best weights at end

    Args:
        projection: ConceptProjection module
        train_features: [N_train, feat_dim] training encoder features
        train_clip_matrix: [N_train, K] training CLIP activation matrix P
        val_features: [N_val, feat_dim] validation encoder features
        val_clip_matrix: [N_val, K] validation CLIP activation matrix P
        args: Training arguments
        device: torch device

    Returns:
        projection: Trained projection layer (with best weights restored)
        train_losses: List of training losses
    """
    print(f"\n{'='*60}")
    print(f"Training concept projection layer (Label-Free CBM style)...")
    print(f"{'='*60}\n")

    projection.to(device)
    train_features = train_features.to(device)
    train_clip_matrix = train_clip_matrix.to(device)
    val_features = val_features.to(device)
    val_clip_matrix = val_clip_matrix.to(device)

    # Optimizer (same as Label-Free CBM)
    optimizer = torch.optim.Adam(projection.parameters(), lr=args.learning_rate)

    # Training loop with patience-based early stopping
    train_losses = []
    best_val_loss = float('inf')
    best_step = 0
    best_weights = None
    patience_counter = 0  # Track consecutive non-improvements

    N_train = len(train_features)
    indices = list(range(N_train))
    proj_batch_size = min(args.batch_size, N_train)

    print(f"Training samples: {N_train}")
    print(f"Validation samples: {len(val_features)}")
    print(f"Batch size: {proj_batch_size}")
    print(f"Max iterations: {args.n_iters}")
    print(f"Early stopping patience: {args.patience} validation checks")
    print(f"Validation check: every 50 iterations\n")

    for iteration in range(args.n_iters):
        # Sample random batch (same as Label-Free CBM)
        batch = torch.LongTensor(random.sample(indices, k=proj_batch_size))
        batch_features = train_features[batch]
        batch_clip = train_clip_matrix[batch]

        # Forward pass - NO normalization (matching Label-Free CBM)
        outs = projection(batch_features)

        # Compute cos_cubed similarity loss
        loss = -cos_similarity_cubed_single(batch_clip, outs)
        loss = loss.mean()

        # Backward pass
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        train_losses.append(loss.item())

        # Validation check every 50 iterations
        if iteration % 50 == 0 or iteration == args.n_iters - 1:
            with torch.no_grad():
                val_output = projection(val_features)
                val_loss = -cos_similarity_cubed_single(val_clip_matrix, val_output)
                val_loss = val_loss.mean()

            if iteration == 0:
                # First iteration - initialize best
                best_val_loss = val_loss
                best_step = iteration
                best_weights = projection.projection.weight.clone()
                print(f"Step:{iteration:4d}, Train sim:{-loss.item():.4f}, Val sim:{-val_loss.item():.4f}")
            elif val_loss < best_val_loss:
                # Validation improved - save weights and reset patience
                best_val_loss = val_loss
                best_step = iteration
                best_weights = projection.projection.weight.clone()
                patience_counter = 0
                print(f"Step:{iteration:4d}, Train sim:{-loss.item():.4f}, Val sim:{-val_loss.item():.4f} ✓ (new best)")
            else:
                # Validation did not improve - increment patience counter
                patience_counter += 1
                print(f"Step:{iteration:4d}, Train sim:{-loss.item():.4f}, Val sim:{-val_loss.item():.4f} (patience: {patience_counter}/{args.patience})")

                if patience_counter >= args.patience:
                    print(f"\n✓ Early stopping at iteration {iteration}")
                    print(f"✓ No improvement for {args.patience} consecutive validation checks")
                    break

    # Restore best weights (critical)
    projection.projection.weight.data = best_weights
    print(f"\n✓ Restored best weights from step {best_step}")
    print(f"✓ Best validation similarity: {-best_val_loss.item():.4f}")

    print(f"\n{'='*60}")
    print(f"Training complete!")
    print(f"Best step: {best_step}")
    print(f"Best val similarity: {-best_val_loss.item():.4f}")
    print(f"{'='*60}\n")

    return projection, train_losses


@torch.no_grad()
def filter_concepts(projection, features, clip_matrix, concepts, cutoff, device):
    """
    Filter concepts by interpretability threshold.

    Keeps only concepts with cos_cubed similarity > cutoff.

    Args:
        projection: Trained ConceptProjection
        features: [N, feat_dim] encoder features
        clip_matrix: [N, K] CLIP activation matrix
        concepts: List of concept strings
        cutoff: Minimum similarity threshold
        device: torch device

    Returns:
        good_concepts: List of indices of interpretable concepts
        similarities: List of similarity scores
    """
    print(f"\n{'='*60}")
    print(f"Filtering concepts by interpretability...")
    print(f"{'='*60}\n")

    projection.eval()

    # Ensure tensors are on the same device as the projection model
    features = features.to(device)
    clip_matrix = clip_matrix.to(device)

    # Compute concept activations for all data
    all_activations = projection(features)
    
    # Compute similarity for each concept
    K = len(concepts)
    similarities = []
    
    for k in tqdm(range(K), desc="Computing similarities"):
        sim = cos_similarity_cubed_single(
            clip_matrix[:, k:k+1],  # CLIP activation for concept k
            all_activations[:, k:k+1]  # Predicted activation for concept k
        )
        # sim is a tensor with one element per column, take the first (and only) one
        similarities.append(sim[0].item())
    
    # Filter by threshold
    good_concepts = [k for k, sim in enumerate(similarities) if sim > cutoff]

    print(f"\n✓ Concept interpretability statistics:")
    print(f"  - Total concepts: {K}")
    print(f"  - Cutoff threshold: {cutoff}")
    print(f"  - Concepts above threshold: {len(good_concepts)}")
    print(f"  - Retention rate: {100*len(good_concepts)/K:.1f}%")
    print(f"  - Min similarity: {min(similarities):.3f}")
    print(f"  - Max similarity: {max(similarities):.3f}")
    print(f"  - Avg similarity: {np.mean(similarities):.3f}\n")

    # If no concepts pass, use top 50% as fallback
    if len(good_concepts) == 0:
        print("WARNING: No concepts passed the cutoff threshold!")
        print("Using top 50% of concepts as fallback...\n")
        sorted_indices = np.argsort(similarities)[::-1]
        num_keep = max(1, K // 2)  # Keep at least 1, up to 50%
        good_concepts = sorted_indices[:num_keep].tolist()
        print(f"  - Fallback concepts: {len(good_concepts)}")
    
    # Show best and worst concepts
    sorted_indices = np.argsort(similarities)[::-1]
    
    print("Top 10 most interpretable concepts:")
    for i in range(min(10, len(sorted_indices))):
        idx = sorted_indices[i]
        print(f"  {i+1}. {concepts[idx]:40s} (sim: {similarities[idx]:.3f})")
    
    print("\nBottom 10 least interpretable concepts:")
    for i in range(min(10, len(sorted_indices))):
        idx = sorted_indices[-(i+1)]
        print(f"  {i+1}. {concepts[idx]:40s} (sim: {similarities[idx]:.3f})")
    
    return good_concepts, similarities


def save_checkpoint(projection, concepts, good_concepts, similarities, save_path,
                    proj_mean=None, proj_std=None):
    """
    Save trained concept layer checkpoint.

    Args:
        projection: Trained ConceptProjection
        concepts: Full list of concepts
        good_concepts: Indices of interpretable concepts
        similarities: Similarity scores
        save_path: Path to save checkpoint
        proj_mean: Mean of concept activations for normalization
        proj_std: Std of concept activations for normalization
    """
    print(f"\n{'='*60}")
    print(f"Saving checkpoint...")
    print(f"{'='*60}\n")

    # Extract weights for good concepts only
    full_weights = projection.projection.weight.data  # [K, feat_dim]
    filtered_weights = full_weights[good_concepts]    # [K', feat_dim]

    # Filter mean/std to match good concepts
    if proj_mean is not None and proj_std is not None:
        filtered_mean = proj_mean[good_concepts]
        filtered_std = proj_std[good_concepts]
    else:
        filtered_mean = None
        filtered_std = None

    # Create checkpoint
    checkpoint = {
        'W_c': filtered_weights,
        'concepts': [concepts[k] for k in good_concepts],
        'concept_indices': good_concepts,
        'similarities': [similarities[k] for k in good_concepts],
        'num_concepts': len(good_concepts),
        'feature_dim': projection.projection.in_features,
        'all_concepts': concepts,  # Keep for reference
        'all_similarities': similarities,
        # NEW: Add normalization parameters (Label-Free CBM style)
        'proj_mean': filtered_mean,
        'proj_std': filtered_std,
    }
    
    # Save
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(checkpoint, save_path)
    
    print(f"✓ Saved checkpoint to: {save_path}")
    print(f"✓ Filtered concepts: {len(good_concepts)}")
    print(f"✓ Feature dimension: {checkpoint['feature_dim']}")
    print(f"✓ Weight matrix shape: {filtered_weights.shape}\n")
    
    # Also save in human-readable format
    txt_path = save_path.replace('.pth', '_concepts.txt')
    with open(txt_path, 'w') as f:
        f.write("# Filtered Interpretable Concepts\n")
        f.write(f"# Total: {len(good_concepts)}\n")
        if checkpoint['similarities']:
            f.write(f"# Min similarity: {min(checkpoint['similarities']):.3f}\n\n")
            for i, (concept, sim) in enumerate(zip(checkpoint['concepts'],
                                                    checkpoint['similarities'])):
                f.write(f"{i+1}. {concept:50s} (similarity: {sim:.3f})\n")
        else:
            f.write("# WARNING: No concepts passed the filter!\n")
            f.write("# Consider lowering --clip_cutoff threshold\n\n")

    print(f"✓ Saved concept list to: {txt_path}\n")


def main(args):
    """Main training pipeline for concept layer."""
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n{'='*60}")
    print(f"CB-NCD Concept Layer Training")
    print(f"{'='*60}")
    print(f"Device: {device}")
    print(f"Dataset: {args.dataset}")
    print(f"Architecture: {args.arch}")
    print(f"{'='*60}\n")
    
    # ========== 1. Load Concepts ==========
    concepts = load_concepts(args.concept_set)
    
    # ========== 2. Load UNO Pretrained Encoder ==========
    encoder, feat_dim = load_uno_encoder(
        args.pretrained_encoder,
        args.arch,
        low_res='CIFAR' in args.dataset
    )
    encoder = encoder.to(device)
    
    # ========== 3. Load CLIP Model ==========
    print(f"\n{'='*60}")
    print(f"Loading CLIP model: {args.clip_name}")
    print(f"{'='*60}\n")
    
    clip_model, clip_preprocess = clip.load(args.clip_name, device=device)
    clip_model.eval()
    
    print(f"✓ CLIP model loaded\n")
    
    # ========== 4. Prepare Data ==========
    print(f"\n{'='*60}")
    print(f"Preparing data...")
    print(f"{'='*60}\n")
    
    # Get datamodule - use "discover" mode to get all 100 classes
    dm = get_datamodule(args, mode="discover")
    dm.setup()
    
    # Use train dataloader (all classes)
    train_loader = dm.train_dataloader()
    
    print(f"✓ Data loaded")
    print(f"✓ Total samples: {len(train_loader.dataset)}\n")
    
    # ========== 5. Extract Features ==========
    backbone_features, labels = extract_features(encoder, train_loader, device)
    
    # ========== 6. Compute CLIP Embeddings ==========
    clip_image_features, clip_text_features, clip_matrix = compute_clip_features(
        clip_model, train_loader, concepts, device, dataset_name=args.dataset
    )

    # ========== 7. Create Train/Val Split (80/20) ==========
    # Following Label-Free CBM: use separate validation set for early stopping
    print(f"\n{'='*60}")
    print(f"Creating train/val split (80/20)...")
    print(f"{'='*60}\n")

    N = len(backbone_features)
    indices = list(range(N))
    random.shuffle(indices)

    split_idx = int(0.8 * N)
    train_indices = indices[:split_idx]
    val_indices = indices[split_idx:]

    train_features = backbone_features[train_indices]
    val_features = backbone_features[val_indices]
    train_clip_matrix = clip_matrix[train_indices]
    val_clip_matrix = clip_matrix[val_indices]

    print(f"✓ Training samples: {len(train_features)}")
    print(f"✓ Validation samples: {len(val_features)}\n")

    # ========== 8. Initialize Projection Layer ==========
    projection = ConceptProjection(feat_dim, len(concepts))

    # ========== 9. Train Projection Layer ==========
    # Following Label-Free CBM training procedure exactly
    projection, train_losses = train_projection_layer(
        projection, train_features, train_clip_matrix,
        val_features, val_clip_matrix, args, device
    )

    # ========== 10. Compute Normalization Parameters (Label-Free CBM style) ==========
    print(f"\n{'='*60}")
    print(f"Computing normalization parameters...")
    print(f"{'='*60}\n")

    with torch.no_grad():
        # Compute concept activations for all training data
        all_concept_acts = projection(backbone_features.to(device))

        # Compute mean and std across all samples (per-concept)
        proj_mean = all_concept_acts.mean(dim=0)  # [num_concepts]
        proj_std = all_concept_acts.std(dim=0)    # [num_concepts]

        # Avoid division by zero
        proj_std = torch.clamp(proj_std, min=1e-8)

    print(f"✓ Concept activation statistics:")
    print(f"  - Mean range: [{proj_mean.min():.4f}, {proj_mean.max():.4f}]")
    print(f"  - Std range: [{proj_std.min():.4f}, {proj_std.max():.4f}]")

    # ========== 11. Filter Concepts ==========
    # Use full dataset for filtering (not just training split)
    good_concepts, similarities = filter_concepts(
        projection, backbone_features, clip_matrix, concepts, args.clip_cutoff, device
    )

    # ========== 12. Save Checkpoint ==========
    save_path = os.path.join(
        args.checkpoint_dir,
        f"concept_layer-{args.arch}-{args.dataset}-{args.comment}.pth"
    )
    save_checkpoint(projection, concepts, good_concepts, similarities, save_path,
                    proj_mean=proj_mean.cpu(), proj_std=proj_std.cpu())
    
    print(f"\n{'='*60}")
    print(f"✅ Concept layer training complete!")
    print(f"{'='*60}\n")
    print(f"Summary:")
    print(f"  - Input concepts: {len(concepts)}")
    print(f"  - Filtered concepts: {len(good_concepts)}")
    print(f"  - Feature dimension: {feat_dim}")
    print(f"  - Training iterations: {len(train_losses)}")
    print(f"  - Final loss: {train_losses[-1]:.4f}")
    print(f"  - Checkpoint: {save_path}")
    print(f"\n{'='*60}\n")


if __name__ == "__main__":
    parser = ArgumentParser()
    
    # Paths
    parser.add_argument("--pretrained_encoder", type=str, required=True,
                        help="Path to UNO pretrained encoder checkpoint")
    parser.add_argument("--concept_set", type=str, required=True,
                        help="Path to filtered concepts .txt file")
    parser.add_argument("--data_dir", default="datasets", type=str,
                        help="Data directory")
    parser.add_argument("--checkpoint_dir", default="checkpoints", type=str,
                        help="Checkpoint save directory")
    
    # Model
    parser.add_argument("--dataset", default="CIFAR100", type=str,
                        help="Dataset name")
    parser.add_argument("--arch", default="resnet18", type=str,
                        help="Backbone architecture")
    parser.add_argument("--clip_name", default="ViT-B/16", type=str,
                        help="CLIP model name")
    
    # Training
    parser.add_argument("--n_iters", default=2000, type=int,
                        help="Number of training iterations")
    parser.add_argument("--batch_size", default=512, type=int,
                        help="Batch size for training")
    parser.add_argument("--learning_rate", default=1e-3, type=float,
                        help="Learning rate")
    parser.add_argument("--clip_cutoff", default=0.25, type=float,
                        help="CLIP similarity cutoff for filtering concepts")
    parser.add_argument("--patience", default=5, type=int,
                        help="Early stopping patience (number of validation checks without improvement)")
    parser.add_argument("--print_freq", default=100, type=int,
                        help="Print frequency")
    
    # Dataset splits
    parser.add_argument("--num_labeled_classes", default=80, type=int,
                        help="Number of labeled classes")
    parser.add_argument("--num_unlabeled_classes", default=20, type=int,
                        help="Number of unlabeled classes")
    parser.add_argument("--num_workers", default=8, type=int,
                        help="Number of workers for data loading")
    parser.add_argument("--download", default=False, action="store_true",
                        help="Download dataset if not available")
    parser.add_argument("--multicrop", default=False, action="store_true",
                        help="Use multicrop augmentation (not used for concept training)")
    parser.add_argument("--num_large_crops", default=2, type=int,
                        help="Number of large crops (not used for concept training)")
    parser.add_argument("--num_small_crops", default=2, type=int,
                        help="Number of small crops (not used for concept training)")

    # Misc
    parser.add_argument("--comment", default=datetime.now().strftime("%b%d_%H-%M-%S"),
                        type=str, help="Comment for checkpoint naming")
    parser.add_argument("--seed", default=42, type=int,
                        help="Random seed")
    
    args = parser.parse_args()
    
    # Set random seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    main(args)
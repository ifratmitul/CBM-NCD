import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os
import random
from tqdm import tqdm
from argparse import ArgumentParser
from datetime import datetime

import wandb

from utils.similarity import cos_similarity_cubed_single
import clip

from utils.data import get_datamodule
from utils.nets import MultiHeadResNet


class ConceptProjection(nn.Module):
    """
    Learnable projection layer that maps encoder features to concept space.
    Trained to align with CLIP's understanding of concepts.

    Dimensions (ResNet18/34 + CUB example):
        - feature_dim (d_z): 512 (ResNet18/34) or 2048 (ResNet50)
        - num_concepts (K): 312 (CUB attributes)
        - W_c shape: [K, d_z] = [312, 512]
    """
    def __init__(self, feature_dim, num_concepts):
        super().__init__()
        # W_c: [K, d_z] = [num_concepts, feature_dim]
        # For CUB + ResNet18: [312, 512]
        self.projection = nn.Linear(feature_dim, num_concepts, bias=False)

    def forward(self, features):
        """
        Compute concept activations: ĉ = z @ W_cᵀ

        Args:
            features (z): [batch_size, d_z] encoder outputs
                          e.g., [64, 512] for batch of 64 with ResNet18
        Returns:
            concepts (ĉ): [batch_size, K] concept activations
                          e.g., [64, 312] for batch of 64 with 312 concepts
        """
        # z @ W_cᵀ: [batch, d_z] @ [d_z, K] = [batch, K]
        return self.projection(features)


def load_encoder(checkpoint_path, arch, low_res):
    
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
    print(f"Before load - conv1 weight sum: {encoder.conv1.weight.sum().item():.4f}")
    encoder.load_state_dict(encoder_state)
    print(f"After load - conv1 weight sum: {encoder.conv1.weight.sum().item():.4f}")

    encoder.eval()

    print(f"\n{'='*60}")
    print(f"DEBUG: Encoder Statistics")
    print(f"{'='*60}")
    print(f"conv1 weight sum: {encoder.conv1.weight.sum().item():.4f}")
    print(f"conv1 weight mean: {encoder.conv1.weight.mean().item():.6f}")
    print(f"conv1 weight std: {encoder.conv1.weight.std().item():.6f}")
    # Check last layer (layer4)
    layer4_weight = list(encoder.layer4.parameters())[0]
    print(f"layer4 weight mean: {layer4_weight.mean().item():.6f}")
    print(f"layer4 weight std: {layer4_weight.std().item():.6f}")
    print(f"{'='*60}\n")
    
    print(f"Loaded encoder: {arch}")
    print(f"Feature dimension: {feat_dim}")
    print(f"Low-res mode: {low_res}\n")
    
    return encoder, feat_dim

@torch.no_grad()
def extract_all_features(encoder, clip_model, dataloader, concepts, device, dataset_name="CIFAR10"):
    """
    Extract BOTH encoder and CLIP features in a SINGLE PASS to ensure alignment.

    Dimensions (CUB + ResNet18 example, N=6000 images, K=312 concepts):
        - encoder_features (z):     [N, d_z]    = [6000, 512]
        - clip_image_features:      [N, 512]    = [6000, 512]  (CLIP embedding dim)
        - text_features (E_T):      [K, 512]    = [312, 512]
        - clip_matrix (P):          [N, K]      = [6000, 312]  (P = E_I @ E_Tᵀ)

    Returns:
        encoder_features: [N, d_z] - backbone features for training W_c
        labels: [N] - ground truth labels
        clip_image_features: [N, 512] - CLIP image embeddings
        text_features: [K, 512] - CLIP text embeddings for concepts
        clip_matrix: [N, K] - CLIP similarity matrix (supervision target)
    """
    from torchvision import transforms
    
    print(f"\n{'='*60}")
    print(f"Extracting encoder + CLIP features (single pass)...")
    print(f"{'='*60}\n")
    
    # CLIP preprocessing
    clip_resize = transforms.Compose([
        transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.Normalize(
            mean=(0.48145466, 0.4578275, 0.40821073),
            std=(0.26862954, 0.26130258, 0.27577711)
        )
    ])
    
    # Dataset-specific denormalization
    if "CIFAR" in dataset_name:
        data_mean = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1).to(device)
        data_std = torch.tensor([0.2023, 0.1994, 0.2010]).view(1, 3, 1, 1).to(device)
    else:
        data_mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(device)
        data_std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(device)
    
    # 1. Compute text features E_T(c)
    # text_tokens: [K, 77] - tokenized concept strings (77 is CLIP's max token length)
    # text_features (E_T): [K, 512] - CLIP text embeddings for K concepts
    print("Computing text embeddings for concepts...")
    text_tokens = clip.tokenize([f"{c}" for c in concepts]).to(device)  # [K, 77]
    text_features = clip_model.encode_text(text_tokens)  # [K, 512]
    text_features = F.normalize(text_features, dim=1).cpu().float()  # [K, 512] normalized
    print(f"Text features E_T(c): {text_features.shape}\n")  # [312, 512] for CUB
    
    all_encoder_features = []
    all_clip_image_features = []
    all_labels = []
    
    encoder.eval()
    clip_model.eval()
    
    # Single pass - extract BOTH features from SAME images
    for images, labels in tqdm(dataloader, desc="Extracting aligned features"):
        if isinstance(images, list):
            images = images[0]
        images = images.to(device)  # [batch, 3, H, W]

        # Encoder features: z = E(x)
        # enc_feats: [batch, d_z] e.g., [64, 512] for ResNet18
        enc_feats = encoder(images)
        all_encoder_features.append(enc_feats.cpu())

        # CLIP image features: E_I(x)
        # Denormalize and resize for CLIP
        images_clip = images * data_std + data_mean  # [batch, 3, H, W]
        images_clip = images_clip.clamp(0, 1)
        images_clip = clip_resize(images_clip)  # [batch, 3, 224, 224]

        # clip_feats: [batch, 512] - CLIP image embeddings
        clip_feats = clip_model.encode_image(images_clip)  # [batch, 512]
        clip_feats = F.normalize(clip_feats, dim=1)  # [batch, 512] normalized
        all_clip_image_features.append(clip_feats.cpu())

        all_labels.append(labels)  # [batch]
    
    # 3. Concatenate all batches
    # encoder_features (z): [N, d_z] e.g., [6000, 512]
    encoder_features = torch.cat(all_encoder_features, dim=0)
    # clip_image_features (E_I): [N, 512] e.g., [6000, 512]
    clip_image_features = torch.cat(all_clip_image_features, dim=0).float()
    # labels: [N] e.g., [6000]
    labels = torch.cat(all_labels, dim=0)

    # Compute CLIP similarity matrix P = E_I(x) @ E_T(c)ᵀ
    # P[i, k] = similarity between image i and concept k
    # [N, 512] @ [512, K] = [N, K]
    # e.g., [6000, 512] @ [512, 312] = [6000, 312]
    clip_matrix = clip_image_features @ text_features.T  # [N, K]
    
    # Debug stats
    print(f"\n{'='*60}")
    print(f"DEBUG: Aligned Feature Statistics")
    print(f"{'='*60}")
    print(f"Encoder features: {encoder_features.shape}")
    print(f"  Mean: {encoder_features.mean():.4f}, Std: {encoder_features.std():.4f}")
    print(f"CLIP image features: {clip_image_features.shape}")
    print(f"CLIP matrix P: {clip_matrix.shape}")
    print(f"  Mean: {clip_matrix.mean():.4f}, Std: {clip_matrix.std():.4f}")
    print(f"  Range: [{clip_matrix.min():.4f}, {clip_matrix.max():.4f}]")
    print(f"{'='*60}\n")
    
    return encoder_features, labels, clip_image_features, text_features, clip_matrix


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

    #  DEBUG: Check feature statistics 
    print(f"\n{'='*60}")
    print(f"DEBUG: Backbone Feature Statistics")
    print(f"{'='*60}")
    print(f"Shape: {features.shape}")
    print(f"Mean: {features.mean().item():.4f}")
    print(f"Std: {features.std().item():.4f}")
    print(f"Min: {features.min().item():.4f}")
    print(f"Max: {features.max().item():.4f}")
    print(f"Norm (per sample, mean): {torch.norm(features, dim=1).mean().item():.4f}")
    print(f"Any NaN: {torch.isnan(features).any()}")
    print(f"Any Inf: {torch.isinf(features).any()}")
    print(f"{'='*60}\n")
    
    print(f"\n✓ Extracted features: {features.shape}")
    print(f"✓ Labels: {labels.shape}\n")
    
    return features, labels


def train_projection_layer(projection, train_features, train_clip_matrix,
                           val_features, val_clip_matrix, args, device, use_wandb=True):
    """
    Train W_c to predict concept activations that match CLIP similarities.

    Dimensions (CUB + ResNet18 example):
        - train_features (z):      [N_train, d_z] = [~4800, 512]
        - train_clip_matrix (P):   [N_train, K]   = [~4800, 312]
        - val_features:            [N_val, d_z]   = [~1200, 512]
        - val_clip_matrix:         [N_val, K]     = [~1200, 312]
        - projection.weight (W_c): [K, d_z]       = [312, 512]

    Training objective:
        Minimize: -cos³(P, ĉ) where ĉ = z @ W_cᵀ
    """

    #  DEBUG: Check training inputs 
    print(f"\n{'='*60}")
    print(f"DEBUG: Training Input Statistics")
    print(f"{'='*60}")
    print(f"Train features - Mean: {train_features.mean().item():.4f}, Std: {train_features.std().item():.4f}")
    print(f"Train CLIP matrix - Mean: {train_clip_matrix.mean().item():.4f}, Std: {train_clip_matrix.std().item():.4f}")
    print(f"Val features - Mean: {val_features.mean().item():.4f}, Std: {val_features.std().item():.4f}")
    print(f"Val CLIP matrix - Mean: {val_clip_matrix.mean().item():.4f}, Std: {val_clip_matrix.std().item():.4f}")
    
    # Check projection layer initialization
    print(f"\nProjection layer init:")
    print(f"  Weight mean: {projection.projection.weight.mean().item():.6f}")
    print(f"  Weight std: {projection.projection.weight.std().item():.6f}")
    print(f"{'='*60}\n")

    print(f"\n{'='*60}")
    print(f"Training concept projection layer ...")
    print(f"{'='*60}\n")

    projection.to(device)
    train_features = train_features.to(device)
    train_clip_matrix = train_clip_matrix.to(device)
    val_features = val_features.to(device)
    val_clip_matrix = val_clip_matrix.to(device)

    # Optimizer
    optimizer = torch.optim.Adam(projection.parameters(), lr=args.learning_rate)

    # Training loop with patience-based early stopping
    train_losses = []
    best_val_loss = float('inf')
    best_step = 0
    best_weights = None
    patience_counter = 0  # Track consecutive non-improvements

    N_train = len(train_features)
    indices = list(range(N_train))
    proj_batch_size = min(args.proj_batch_size, N_train)

    print(f"Training samples: {N_train}")
    print(f"Validation samples: {len(val_features)}")
    print(f"Projection batch size: {proj_batch_size}")
    print(f"Max iterations: {args.n_iters}")
    print(f"Early stopping patience: {args.patience} validation checks")
    print(f"Validation check: every 50 iterations\n")

    for iteration in range(args.n_iters):
        # Sample random batch
        batch = torch.LongTensor(random.sample(indices, k=proj_batch_size))
        # batch_features (z): [batch_size, d_z] e.g., [256, 512]
        batch_features = train_features[batch]
        # batch_clip (P): [batch_size, K] e.g., [256, 312] - CLIP target
        batch_clip = train_clip_matrix[batch]

        # Forward pass: ĉ = z @ W_cᵀ
        # outs (ĉ): [batch_size, K] e.g., [256, 312] - predicted concept activations
        outs = projection(batch_features)

        #  DEBUG: Every 100 iterations 
        if iteration % 100 == 0:
            print(f"\n--- DEBUG Iteration {iteration} ---")
            print(f"Projection output - Mean: {outs.mean().item():.4f}, Std: {outs.std().item():.4f}")
            print(f"Projection output - Min: {outs.min().item():.4f}, Max: {outs.max().item():.4f}")
            print(f"CLIP target - Mean: {batch_clip.mean().item():.4f}, Std: {batch_clip.std().item():.4f}")
            
            # Check correlation between output and target
            correlation = torch.corrcoef(torch.stack([outs.flatten(), batch_clip.flatten()]))[0,1]
            print(f"Output-Target correlation: {correlation.item():.4f}")

        # Compute cos_cubed similarity loss
        # Loss = -cos³(P, ĉ) - maximize similarity between CLIP target and predictions
        # batch_clip (P): [batch_size, K] - what CLIP thinks
        # outs (ĉ): [batch_size, K] - what our model predicts
        loss = -cos_similarity_cubed_single(batch_clip, outs)
        loss = loss.mean()  # scalar

        # Backward pass
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        train_losses.append(loss.item())

        # Log training loss to wandb
        if use_wandb:
            wandb.log({
                "train/loss": loss.item(),
                "train/similarity": -loss.item(),
                "iteration": iteration,
            })

        # Validation check every 50 iterations
        if iteration % 50 == 0 or iteration == args.n_iters - 1:
            with torch.no_grad():
                val_output = projection(val_features)
                val_loss = -cos_similarity_cubed_single(val_clip_matrix, val_output)
                val_loss = val_loss.mean()

            # Log validation metrics to wandb
            if use_wandb:
                wandb.log({
                    "val/loss": val_loss.item(),
                    "val/similarity": -val_loss.item(),
                    "val/best_similarity": -best_val_loss.item() if best_val_loss != float('inf') else 0,
                    "iteration": iteration,
                })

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

    # Restore best weights
    projection.projection.weight.data = best_weights
    print(f"Restored best weights from step {best_step}")
    print(f"Best validation similarity: {-best_val_loss.item():.4f}")

    # Log final training summary to wandb
    if use_wandb:
        wandb.log({
            "final/best_step": best_step,
            "final/best_val_similarity": -best_val_loss.item(),
            "final/total_iterations": len(train_losses),
        })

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
        projection: Trained ConceptProjection with W_c [K, d_z]
        concepts: Full list of K concepts
        good_concepts: Indices of K' interpretable concepts (K' ≤ K)
        similarities: Similarity scores for each concept
        save_path: Path to save checkpoint
        proj_mean: [K] Mean of concept activations for normalization
        proj_std: [K] Std of concept activations for normalization

    Saved checkpoint contains:
        - W_c: [K', d_z] - filtered concept weights (only interpretable concepts)
        - concepts: List of K' concept strings
        - proj_mean: [K'] - filtered normalization mean
        - proj_std: [K'] - filtered normalization std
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

    #  Initialize Wandb 
    run_name = "-".join(["concept-layer", args.arch, args.dataset, args.comment])

    if args.offline:
        os.environ["WANDB_MODE"] = "offline"

    wandb.init(
        project=args.project,
        entity=args.entity,
        name=run_name,
        dir=args.log_dir,
        config=vars(args),
    )

    print(f"\n{'='*60}")
    print(f"CB-NCD Concept Layer Training")
    print(f"{'='*60}")
    print(f"Device: {device}")
    print(f"Dataset: {args.dataset}")
    print(f"Architecture: {args.arch}")
    print(f"Wandb run: {run_name}")
    print(f"{'='*60}\n")
    
    # Load Concepts 
    concepts = load_concepts(args.concept_set)
    
    # Load Pretrained Encoder 
    encoder, feat_dim = load_encoder(
        args.pretrained_encoder,
        args.arch,
        low_res='CIFAR' in args.dataset
    )
    encoder = encoder.to(device)
    
    # Load CLIP Model 
    print(f"\n{'='*60}")
    print(f"Loading CLIP model: {args.clip_name}")
    print(f"{'='*60}\n")
    
    clip_model, clip_preprocess = clip.load(args.clip_name, device=device)
    clip_model.eval()
    
    print(f"✓ CLIP model loaded\n")
    
    # Prepare Data 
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
    
    backbone_features, labels, clip_image_features, clip_text_features, clip_matrix = extract_all_features(
    encoder, clip_model, train_loader, concepts, device, dataset_name=args.dataset)

    #  Create Train/Val Split (80/20) 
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

    # Initialize Projection Layer 
    projection = ConceptProjection(feat_dim, len(concepts))

    # Train Projection Layer 
    projection, train_losses = train_projection_layer(
        projection, train_features, train_clip_matrix,
        val_features, val_clip_matrix, args, device
    )

    # Compute Normalization Parameters 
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

    # Filter Concepts 
    # Use full dataset for filtering
    good_concepts, similarities = filter_concepts(
        projection, backbone_features, clip_matrix, concepts, args.clip_cutoff, device
    )

    # Save Checkpoint 
    save_path = os.path.join(
        args.checkpoint_dir,
        f"concept_layer-{args.arch}-{args.dataset}-{args.comment}.pth"
    )
    save_checkpoint(projection, concepts, good_concepts, similarities, save_path,
                    proj_mean=proj_mean.cpu(), proj_std=proj_std.cpu())
    
    print(f"\n{'='*60}")
    print(f"Concept layer training complete!")
    print(f"{'='*60}\n")
    print(f"Summary:")
    print(f"  - Input concepts: {len(concepts)}")
    print(f"  - Filtered concepts: {len(good_concepts)}")
    print(f"  - Feature dimension: {feat_dim}")
    print(f"  - Training iterations: {len(train_losses)}")
    print(f"  - Final loss: {train_losses[-1]:.4f}")
    print(f"  - Checkpoint: {save_path}")
    print(f"\n{'='*60}\n")

    #  Log Final Summary to Wandb 
    # Compute similarity statistics
    sim_tensor = torch.tensor(similarities)
    wandb.log({
        "summary/input_concepts": len(concepts),
        "summary/filtered_concepts": len(good_concepts),
        "summary/retention_rate": len(good_concepts) / len(concepts),
        "summary/feature_dimension": feat_dim,
        "summary/total_iterations": len(train_losses),
        "summary/similarity_mean": sim_tensor.mean().item(),
        "summary/similarity_max": sim_tensor.max().item(),
        "summary/similarity_min": sim_tensor.min().item(),
    })

    # Log similarity histogram
    wandb.log({"similarity_distribution": wandb.Histogram(similarities)})

    # Finish wandb run
    wandb.finish()


if __name__ == "__main__":
    parser = ArgumentParser()
    
    # Paths
    parser.add_argument("--pretrained_encoder", type=str, required=True,
                        help="Path to pretrained encoder checkpoint")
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
    parser.add_argument("--batch_size", default=256, type=int,
                        help="Batch size for feature extraction (dataloader)")
    parser.add_argument("--proj_batch_size", default=50000, type=int,
                        help="Batch size for projection layer training (in-memory)")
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

    # Wandb logging
    parser.add_argument("--log_dir", default="logs", type=str, help="log directory")
    parser.add_argument("--project", default="CB-NCD", type=str, help="wandb project")
    parser.add_argument("--entity", default="ifrat-mitul-university-of-south-dakota", type=str, help="wandb entity")
    parser.add_argument("--offline", default=False, action="store_true", help="disable wandb")

    args = parser.parse_args()
    
    # Set random seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    main(args)
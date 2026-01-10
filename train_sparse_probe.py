"""
train_sparse_probe.py

Train a sparse linear probe from concept activations to cluster predictions.
This enables Label-Free CBM style "contribution" visualization.

The probe learns: concepts [K] -> cluster_logits [C]
With L1 regularization for sparsity (like GLM-SAGA in Label-Free CBM).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os
from tqdm import tqdm
from argparse import ArgumentParser

# Import from UNO
from utils.data import get_datamodule
from utils.nets import MultiHeadResNet


class SparseLinearProbe(nn.Module):
    """
    Sparse linear layer from concepts to clusters.
    Trained with L1 regularization for interpretability.
    """
    def __init__(self, num_concepts, num_clusters):
        super().__init__()
        self.linear = nn.Linear(num_concepts, num_clusters)
        # Initialize with zeros (like Label-Free CBM)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, concepts):
        return self.linear(concepts)

    def get_weights(self):
        """Return weight matrix W_g [num_clusters, num_concepts]"""
        return self.linear.weight.data

    def get_bias(self):
        """Return bias vector b_g [num_clusters]"""
        return self.linear.bias.data


@torch.no_grad()
def extract_concepts_and_predictions(model, dataloader, device, best_head=0):
    """
    Extract concept activations and cluster predictions from trained CB-NCD model.

    Returns:
        concepts: [N, K] normalized concept activations
        predictions: [N] cluster predictions (from best head)
        labels: [N] ground truth labels
    """
    print(f"\n{'='*60}")
    print(f"Extracting concepts and predictions...")
    print(f"{'='*60}\n")

    all_concepts = []
    all_predictions = []
    all_labels = []

    model.eval()

    for images, labels in tqdm(dataloader, desc="Extracting"):
        if isinstance(images, list):
            images = images[0]
        images = images.to(device)

        # Forward pass
        outputs = model(images)

        # Get normalized concept activations (after proj_mean/std normalization)
        feats = outputs['feats']
        concepts_raw = model.concept_layer(feats)
        concepts = (concepts_raw - model.proj_mean) / model.proj_std

        # Get cluster predictions from best head
        logits_unlab = outputs['logits_unlab']  # [num_heads, batch, num_clusters]
        best_logits = logits_unlab[best_head]    # [batch, num_clusters]
        preds = best_logits.argmax(dim=1)

        all_concepts.append(concepts.cpu())
        all_predictions.append(preds.cpu())
        all_labels.append(labels)

    concepts = torch.cat(all_concepts, dim=0)
    predictions = torch.cat(all_predictions, dim=0)
    labels = torch.cat(all_labels, dim=0)

    print(f"✓ Extracted {len(concepts)} samples")
    print(f"✓ Concepts shape: {concepts.shape}")
    print(f"✓ Predictions shape: {predictions.shape}")

    return concepts, predictions, labels


def train_sparse_probe(probe, concepts, targets, args, device):
    """
    Train sparse linear probe with L1 regularization.

    Uses a similar approach to GLM-SAGA but with standard SGD + L1 penalty.

    Args:
        probe: SparseLinearProbe module
        concepts: [N, K] concept activations
        targets: [N] cluster assignments (pseudo-labels from CB-NCD)
        args: Training arguments
        device: torch device

    Returns:
        probe: Trained probe
        losses: Training loss history
    """
    print(f"\n{'='*60}")
    print(f"Training sparse linear probe...")
    print(f"{'='*60}\n")

    probe = probe.to(device)
    concepts = concepts.to(device)
    targets = targets.to(device)

    # Create dataset
    dataset = torch.utils.data.TensorDataset(concepts, targets)
    dataloader = torch.utils.data.DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True
    )

    # Optimizer
    optimizer = torch.optim.Adam(probe.parameters(), lr=args.learning_rate)

    # Loss function
    criterion = nn.CrossEntropyLoss()

    losses = []
    best_acc = 0
    best_weights = None

    print(f"Training samples: {len(concepts)}")
    print(f"Batch size: {args.batch_size}")
    print(f"L1 lambda (sparsity): {args.lam}")
    print(f"Epochs: {args.epochs}\n")

    for epoch in range(args.epochs):
        epoch_loss = 0
        epoch_l1 = 0
        correct = 0
        total = 0

        for batch_concepts, batch_targets in dataloader:
            # Forward
            logits = probe(batch_concepts)

            # Cross-entropy loss
            ce_loss = criterion(logits, batch_targets)

            # L1 regularization for sparsity
            l1_loss = args.lam * torch.abs(probe.linear.weight).sum()

            # Total loss
            loss = ce_loss + l1_loss

            # Backward
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += ce_loss.item()
            epoch_l1 += l1_loss.item()

            # Accuracy
            preds = logits.argmax(dim=1)
            correct += (preds == batch_targets).sum().item()
            total += len(batch_targets)

        epoch_loss /= len(dataloader)
        epoch_l1 /= len(dataloader)
        acc = 100 * correct / total
        losses.append(epoch_loss)

        # Track best
        if acc > best_acc:
            best_acc = acc
            best_weights = probe.linear.weight.clone()
            best_bias = probe.linear.bias.clone()

        if epoch % args.print_freq == 0 or epoch == args.epochs - 1:
            # Count non-zero weights
            nnz = (torch.abs(probe.linear.weight) > 1e-4).sum().item()
            total_weights = probe.linear.weight.numel()
            sparsity = 100 * (1 - nnz / total_weights)

            print(f"Epoch {epoch:3d}: CE={epoch_loss:.4f}, L1={epoch_l1:.4f}, "
                  f"Acc={acc:.1f}%, Sparsity={sparsity:.1f}%")

    # Restore best weights
    probe.linear.weight.data = best_weights
    probe.linear.bias.data = best_bias

    # Final statistics
    nnz = (torch.abs(probe.linear.weight) > 1e-4).sum().item()
    total_weights = probe.linear.weight.numel()

    print(f"\n{'='*60}")
    print(f"Training complete!")
    print(f"Best accuracy: {best_acc:.1f}%")
    print(f"Non-zero weights: {nnz}/{total_weights} ({100*nnz/total_weights:.1f}%)")
    print(f"{'='*60}\n")

    return probe, losses


def save_probe(probe, concepts, save_path, args):
    """
    Save trained sparse probe checkpoint.
    """
    print(f"\n{'='*60}")
    print(f"Saving sparse probe...")
    print(f"{'='*60}\n")

    W_g = probe.get_weights().cpu()
    b_g = probe.get_bias().cpu()

    checkpoint = {
        'W_g': W_g,
        'b_g': b_g,
        'num_concepts': W_g.shape[1],
        'num_clusters': W_g.shape[0],
        'concepts': concepts,
        'lam': args.lam,
    }

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(checkpoint, save_path)

    # Print weight statistics per cluster
    print(f"Sparse probe weights (W_g): {W_g.shape}")
    print(f"\nTop concepts per cluster:")

    for cluster_i in range(W_g.shape[0]):
        weights = W_g[cluster_i]
        top_k = 5

        # Top positive weights
        top_vals, top_idx = torch.topk(weights, k=min(top_k, len(weights)))

        print(f"\n  Cluster {cluster_i}:")
        for val, idx in zip(top_vals, top_idx):
            if val > 1e-4:
                print(f"    + {concepts[idx]:40s} {val:.4f}")

        # Top negative weights
        bot_vals, bot_idx = torch.topk(-weights, k=min(top_k, len(weights)))
        for val, idx in zip(bot_vals, bot_idx):
            if val > 1e-4:
                print(f"    - {concepts[idx]:40s} {-val:.4f}")

    print(f"\n✓ Saved to: {save_path}")


def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print(f"\n{'='*60}")
    print(f"Sparse Linear Probe Training")
    print(f"{'='*60}")
    print(f"Device: {device}")
    print(f"Discovery checkpoint: {args.discovery_checkpoint}")
    print(f"Concept checkpoint: {args.concept_checkpoint}")
    print(f"{'='*60}\n")

    # ========== 1. Load Checkpoints ==========
    print("Loading checkpoints...")

    discovery_ckpt = torch.load(args.discovery_checkpoint, map_location=device)
    concept_ckpt = torch.load(args.concept_checkpoint, map_location=device)

    num_concepts = concept_ckpt['num_concepts']
    concepts = concept_ckpt['concepts']
    best_head = discovery_ckpt.get('best_head', 0)

    print(f"✓ Concepts: {num_concepts}")
    print(f"✓ Best head: {best_head}")

    # ========== 2. Load Model ==========
    print("\nLoading trained CB-NCD model...")

    model = MultiHeadResNet(
        arch=args.arch,
        low_res='CIFAR' in args.dataset,
        num_labeled=args.num_labeled_classes,
        num_unlabeled=args.num_unlabeled_classes,
        proj_dim=256,
        hidden_dim=2048,
        overcluster_factor=args.overcluster_factor,
        num_heads=args.num_heads,
        num_hidden_layers=1,
        num_concepts=num_concepts,
    )

    # Load weights with strict=False to handle missing proj_mean/proj_std in older checkpoints
    missing, unexpected = model.load_state_dict(discovery_ckpt['model_state_dict'], strict=False)
    if missing:
        print(f"Note: Missing keys (expected for older checkpoints): {missing}")
    if unexpected:
        print(f"Warning: Unexpected keys: {unexpected}")

    # Load normalization parameters
    if 'proj_mean' in concept_ckpt and concept_ckpt['proj_mean'] is not None:
        model.proj_mean = concept_ckpt['proj_mean'].to(device)
        model.proj_std = concept_ckpt['proj_std'].to(device)
        print("✓ Normalization parameters loaded")
    else:
        print("⚠ No normalization parameters, using identity")

    model = model.to(device)
    model.eval()

    print("✓ Model loaded")

    # ========== 3. Load Data ==========
    print("\nLoading data...")

    # Create args for datamodule
    class DataArgs:
        def __init__(self):
            self.dataset = args.dataset
            self.data_dir = args.data_dir
            self.batch_size = args.batch_size
            self.num_workers = 4
            self.num_labeled_classes = args.num_labeled_classes
            self.num_unlabeled_classes = args.num_unlabeled_classes
            self.download = False
            self.multicrop = False
            self.num_large_crops = 2
            self.num_small_crops = 0

    data_args = DataArgs()
    data_args.num_crops = data_args.num_large_crops + data_args.num_small_crops

    dm = get_datamodule(data_args, mode="discover")
    dm.setup()

    # Use unlabeled test set
    val_loaders = dm.val_dataloader()
    test_loader = val_loaders[1]  # Unlabeled test

    print(f"✓ Loaded {len(test_loader.dataset)} test samples")

    # ========== 4. Extract Concepts and Predictions ==========
    concept_acts, predictions, labels = extract_concepts_and_predictions(
        model, test_loader, device, best_head=best_head
    )

    # ========== 5. Train Sparse Probe ==========
    probe = SparseLinearProbe(num_concepts, args.num_unlabeled_classes)

    probe, losses = train_sparse_probe(
        probe, concept_acts, predictions, args, device
    )

    # ========== 6. Save Probe ==========
    save_path = os.path.join(
        args.checkpoint_dir,
        f"sparse_probe-{args.arch}-{args.dataset}-lam{args.lam}.pth"
    )
    save_probe(probe, concepts, save_path, args)

    print(f"\n{'='*60}")
    print(f"✅ Sparse probe training complete!")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    parser = ArgumentParser()

    # Checkpoints
    parser.add_argument("--discovery_checkpoint", type=str, required=True,
                        help="Path to trained CB-NCD discovery checkpoint")
    parser.add_argument("--concept_checkpoint", type=str, required=True,
                        help="Path to concept layer checkpoint")
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints",
                        help="Directory to save probe checkpoint")

    # Data
    parser.add_argument("--dataset", type=str, default="CIFAR10",
                        help="Dataset name")
    parser.add_argument("--data_dir", type=str, default="datasets",
                        help="Data directory")
    parser.add_argument("--num_labeled_classes", type=int, default=5,
                        help="Number of labeled classes")
    parser.add_argument("--num_unlabeled_classes", type=int, default=5,
                        help="Number of unlabeled classes")

    # Model
    parser.add_argument("--arch", type=str, default="resnet18",
                        help="Backbone architecture")
    
    parser.add_argument("--num_heads", type=int, default=4,
                        help="Number of clustering heads")

    parser.add_argument("--overcluster_factor", type=int, default=3,
                        help="Overclustering factor")
    # Training
    parser.add_argument("--epochs", type=int, default=100,
                        help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=256,
                        help="Batch size")
    parser.add_argument("--learning_rate", type=float, default=0.01,
                        help="Learning rate")
    parser.add_argument("--lam", type=float, default=0.001,
                        help="L1 regularization weight (higher = sparser)")
    parser.add_argument("--print_freq", type=int, default=10,
                        help="Print frequency")

    args = parser.parse_args()
    main(args)

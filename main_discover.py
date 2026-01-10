#discover.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from utils.lr_scheduler import LinearWarmupCosineAnnealingLR
from pytorch_lightning.metrics import Accuracy

from utils.data import get_datamodule
from utils.nets import MultiHeadResNet
from utils.eval import ClusterMetrics
from utils.sinkhorn_knopp import SinkhornKnopp
from utils.callbacks import DiscoverCheckpointCallback

import numpy as np
from argparse import ArgumentParser
from datetime import datetime


parser = ArgumentParser()
parser.add_argument("--dataset", default="CIFAR100", type=str, help="dataset")
parser.add_argument("--imagenet_split", default="A", type=str, help="imagenet split [A,B,C]")
parser.add_argument("--download", default=False, action="store_true", help="wether to download")
parser.add_argument("--data_dir", default="datasets", type=str, help="data directory")
parser.add_argument("--log_dir", default="logs", type=str, help="log directory")
parser.add_argument("--batch_size", default=256, type=int, help="batch size")
parser.add_argument("--num_workers", default=10, type=int, help="number of workers")
parser.add_argument("--arch", default="resnet18", type=str, help="backbone architecture")
parser.add_argument("--base_lr", default=0.4, type=float, help="learning rate")
parser.add_argument("--min_lr", default=0.001, type=float, help="min learning rate")
parser.add_argument("--momentum_opt", default=0.9, type=float, help="momentum for optimizer")
parser.add_argument("--weight_decay_opt", default=1.5e-4, type=float, help="weight decay")
parser.add_argument("--warmup_epochs", default=10, type=int, help="warmup epochs")
parser.add_argument("--proj_dim", default=256, type=int, help="projected dim")
parser.add_argument("--hidden_dim", default=2048, type=int, help="hidden dim in proj/pred head")
parser.add_argument("--overcluster_factor", default=3, type=int, help="overclustering factor")
parser.add_argument("--num_heads", default=5, type=int, help="number of heads for clustering")
parser.add_argument("--num_hidden_layers", default=1, type=int, help="number of hidden layers")
parser.add_argument("--num_iters_sk", default=3, type=int, help="number of iters for Sinkhorn")
parser.add_argument("--epsilon_sk", default=0.05, type=float, help="epsilon for the Sinkhorn")
parser.add_argument("--temperature", default=0.1, type=float, help="softmax temperature")
parser.add_argument("--comment", default=datetime.now().strftime("%b%d_%H-%M-%S"), type=str)
parser.add_argument("--project", default="UNO", type=str, help="wandb project")
parser.add_argument("--entity", default="ifrat-mitul-university-of-south-dakota", type=str, help="wandb entity")
parser.add_argument("--offline", default=False, action="store_true", help="disable wandb")
parser.add_argument("--num_labeled_classes", default=80, type=int, help="number of labeled classes")
parser.add_argument("--num_unlabeled_classes", default=20, type=int, help="number of unlab classes")
parser.add_argument("--pretrained", type=str, help="pretrained checkpoint path")
parser.add_argument("--multicrop", default=False, action="store_true", help="activates multicrop")
parser.add_argument("--num_large_crops", default=2, type=int, help="number of large crops")
parser.add_argument("--num_small_crops", default=2, type=int, help="number of small crops")

#CB-NCD arguments
parser.add_argument("--concept_checkpoint", type=str, default=None,
                    help="Path to trained concept layer checkpoint (for CB-NCD)")
parser.add_argument("--lambda_sparse", default=0.0, type=float,
                    help="Weight for concept sparsity loss (encourage few concepts per cluster)")
parser.add_argument("--lambda_intra", default=0.0, type=float,
                    help="Weight for intra-cluster concept consistency loss")


class Discoverer(pl.LightningModule):
    def __init__(self, **kwargs):
        super().__init__()
        self.save_hyperparameters({k: v for (k, v) in kwargs.items() if not callable(v)})

        #Load concept checkpoint if provided
        self.use_concepts = self.hparams.concept_checkpoint is not None
        if self.use_concepts:
            print(f"\n{'='*60}")
            print(f"Loading concept checkpoint for CB-NCD...")
            print(f"{'='*60}\n")

            concept_ckpt = torch.load(self.hparams.concept_checkpoint, map_location='cpu')
            self.num_concepts = concept_ckpt['num_concepts']
            self.concepts = concept_ckpt['concepts']
            self.concept_weights = concept_ckpt['W_c']
            # Load normalization parameters (Label-Free CBM style)
            self.proj_mean = concept_ckpt.get('proj_mean', None)
            self.proj_std = concept_ckpt.get('proj_std', None)

            print(f"✓ Loaded {self.num_concepts} concepts")
            print(f"✓ Sample concepts: {self.concepts[:5]}")
            print(f"✓ Concept weights shape: {self.concept_weights.shape}")
            if self.proj_mean is not None:
                print(f"✓ Normalization parameters loaded (Label-Free CBM style)")
            else:
                print(f"⚠ No normalization parameters found (older checkpoint)")
        else:
            print(f"\n{'='*60}")
            print(f"Running standard UNO (no concepts)")
            print(f"{'='*60}\n")
            self.num_concepts = None

        # build model
        self.model = MultiHeadResNet(
            arch=self.hparams.arch,
            low_res="CIFAR" in self.hparams.dataset,
            num_labeled=self.hparams.num_labeled_classes,
            num_unlabeled=self.hparams.num_unlabeled_classes,
            proj_dim=self.hparams.proj_dim,
            hidden_dim=self.hparams.hidden_dim,
            overcluster_factor=self.hparams.overcluster_factor,
            num_heads=self.hparams.num_heads,
            num_hidden_layers=self.hparams.num_hidden_layers,
            num_concepts=self.num_concepts,  #CB-NCD: set num_concepts
        )

        # Load pretrained encoder (and labeled head only if not using concepts)
        state_dict = torch.load(self.hparams.pretrained, map_location=self.device)
        # Filter out unlabeled heads (will be trained from scratch)
        state_dict = {k: v for k, v in state_dict.items() if ("unlab" not in k)}
        # If using concepts, also filter out head_lab since input dimension changes
        # (pretrained head_lab expects 512-dim features, but with concepts it expects num_concepts-dim)
        if self.use_concepts:
            state_dict = {k: v for k, v in state_dict.items() if ("head_lab" not in k)}
        self.model.load_state_dict(state_dict, strict=False)

        # Load trained concept layer weights and normalization
        if self.use_concepts:
            print(f"\n{'='*60}")
            print(f"Loading concept layer weights into model...")
            print(f"{'='*60}\n")

            self.model.concept_layer.weight.data = self.concept_weights.to(self.device)

            # Load normalization parameters (Label-Free CBM style)
            if self.proj_mean is not None and self.proj_std is not None:
                self.model.proj_mean = self.proj_mean.to(self.device)
                self.model.proj_std = self.proj_std.to(self.device)
                print(f"✓ Normalization parameters loaded into model")
            else:
                # Fallback: identity transform (mean=0, std=1)
                print(f"⚠ Using identity normalization (no proj_mean/proj_std in checkpoint)")

            # Optionally freeze concept layer (recommended for stability)
            # Uncomment to freeze:
            for param in self.model.concept_layer.parameters():
                param.requires_grad = False

            print(f"✓ Concept layer weights loaded")
            print(f"✓ Concept layer trainable: {self.model.concept_layer.weight.requires_grad}\n")

        # Sinkorn-Knopp
        self.sk = SinkhornKnopp(
            num_iters=self.hparams.num_iters_sk, epsilon=self.hparams.epsilon_sk
        )

        # metrics
        self.metrics = torch.nn.ModuleList(
            [
                ClusterMetrics(self.hparams.num_heads),
                ClusterMetrics(self.hparams.num_heads),
                Accuracy(),
            ]
        )
        self.metrics_inc = torch.nn.ModuleList(
            [
                ClusterMetrics(self.hparams.num_heads),
                ClusterMetrics(self.hparams.num_heads),
                Accuracy(),
            ]
        )

        # buffer for best head tracking
        self.register_buffer("loss_per_head", torch.zeros(self.hparams.num_heads))

    def configure_optimizers(self):
        optimizer = torch.optim.SGD(
            self.model.parameters(),
            lr=self.hparams.base_lr,
            momentum=self.hparams.momentum_opt,
            weight_decay=self.hparams.weight_decay_opt,
        )
        scheduler = LinearWarmupCosineAnnealingLR(
            optimizer,
            warmup_epochs=self.hparams.warmup_epochs,
            max_epochs=self.hparams.max_epochs,
            warmup_start_lr=self.hparams.min_lr,
            eta_min=self.hparams.min_lr,
        )
        return [optimizer], [scheduler]

    def cross_entropy_loss(self, preds, targets):
        preds = F.log_softmax(preds / self.hparams.temperature, dim=-1)
        return torch.mean(-torch.sum(targets * preds, dim=-1), dim=-1)

    def swapped_prediction(self, logits, targets):
        loss = 0
        for view in range(self.hparams.num_large_crops):
            for other_view in np.delete(range(self.hparams.num_crops), view):
                loss += self.cross_entropy_loss(logits[other_view], targets[view])
        return loss / (self.hparams.num_large_crops * (self.hparams.num_crops - 1))

    # Concept sparsity loss
    # def concept_sparsity_loss(self, concept_activations, cluster_assignments):
    #     """
    #     Encourage sparse concept usage per cluster.
        
    #     Args:
    #         concept_activations: [batch, num_concepts] concept values
    #         cluster_assignments: [batch, num_clusters] soft cluster assignments
        
    #     Returns:
    #         loss: Scalar sparsity loss
    #     """
    #     # Compute average concept activation per cluster
    #     # cluster_concepts: [num_clusters, num_concepts]
    #     cluster_concepts = torch.matmul(
    #         cluster_assignments.T, concept_activations
    #     ) / (cluster_assignments.sum(dim=0, keepdim=True).T + 1e-8)
        
    #     # L1 penalty on cluster-concept matrix to encourage sparsity
    #     loss = torch.abs(cluster_concepts).mean()
        
    #     return loss

    def concept_sparsity_loss(self, concept_activations, cluster_assignments, alpha=0.5):
        """
        Encourage sparse concept usage per cluster.
        
        L_sparse = ||c̄||₁ - α||c̄||₂
        
        This promotes few dominant concepts per cluster rather than 
        uniform activation across all concepts.
        
        Args:
            concept_activations: [batch, num_concepts] concept values
            cluster_assignments: [batch, num_clusters] soft cluster assignments
            alpha: Balance parameter (default 0.5)
        
        Returns:
            loss: Scalar sparsity loss
        """
        # Compute average concept activation per cluster
        # cluster_concepts: [num_clusters, num_concepts]
        cluster_concepts = torch.matmul(
            cluster_assignments.T, concept_activations
        ) / (cluster_assignments.sum(dim=0, keepdim=True).T + 1e-8)
        
        # Sparsity loss: L1 - alpha * L2 (per cluster, then average)
        l1_norms = torch.norm(cluster_concepts, p=1, dim=1)  # [num_clusters]
        l2_norms = torch.norm(cluster_concepts, p=2, dim=1)  # [num_clusters]
        
        # Higher L1/L2 ratio = more sparse (few large values)
        loss = (l1_norms - alpha * l2_norms).mean()
        
        return loss

    # NEW: Intra-cluster concept consistency loss
    def concept_consistency_loss(self, concept_activations, cluster_assignments):
        """
        Minimize concept variance within each cluster.
        
        Args:
            concept_activations: [batch, num_concepts] concept values
            cluster_assignments: [batch, num_clusters] soft cluster assignments
        
        Returns:
            loss: Scalar consistency loss
        """
        # For each cluster, compute variance of concept activations
        num_clusters = cluster_assignments.shape[1]
        loss = 0
        
        for k in range(num_clusters):
            # Get samples belonging to cluster k (weighted by assignment)
            weights = cluster_assignments[:, k:k+1]  # [batch, 1]
            
            if weights.sum() < 1e-8:
                continue
            
            # Weighted mean
            mean_concepts = (weights * concept_activations).sum(dim=0) / (weights.sum() + 1e-8)
            
            # Weighted variance
            diff = concept_activations - mean_concepts.unsqueeze(0)
            variance = (weights * diff.pow(2)).sum(dim=0) / (weights.sum() + 1e-8)
            
            loss += variance.mean()
        
        return loss / num_clusters

    def forward(self, x):
        return self.model(x)

    def on_epoch_start(self):
        self.loss_per_head = torch.zeros_like(self.loss_per_head)

    def unpack_batch(self, batch):
        if self.hparams.dataset == "ImageNet":
            views_lab, labels_lab, views_unlab, labels_unlab = batch
            views = [torch.cat([vl, vu]) for vl, vu in zip(views_lab, views_unlab)]
            labels = torch.cat([labels_lab, labels_unlab])
        else:
            views, labels = batch
        mask_lab = labels < self.hparams.num_labeled_classes
        return views, labels, mask_lab

    def training_step(self, batch, _):
        views, labels, mask_lab = self.unpack_batch(batch)
        nlc = self.hparams.num_labeled_classes

        # normalize prototypes
        self.model.normalize_prototypes()

        # forward
        outputs = self.model(views)

        # gather outputs
        outputs["logits_lab"] = (
            outputs["logits_lab"].unsqueeze(1).expand(-1, self.hparams.num_heads, -1, -1)
        )
        logits = torch.cat([outputs["logits_lab"], outputs["logits_unlab"]], dim=-1)
        logits_over = torch.cat([outputs["logits_lab"], outputs["logits_unlab_over"]], dim=-1)

        # create targets
        targets_lab = (
            F.one_hot(labels[mask_lab], num_classes=self.hparams.num_labeled_classes)
            .float()
            .to(self.device)
        )
        targets = torch.zeros_like(logits)
        targets_over = torch.zeros_like(logits_over)

        # generate pseudo-labels with sinkhorn-knopp and fill unlab targets
        for v in range(self.hparams.num_large_crops):
            for h in range(self.hparams.num_heads):
                targets[v, h, mask_lab, :nlc] = targets_lab.type_as(targets)
                targets_over[v, h, mask_lab, :nlc] = targets_lab.type_as(targets)
                targets[v, h, ~mask_lab, nlc:] = self.sk(
                    outputs["logits_unlab"][v, h, ~mask_lab]
                ).type_as(targets)
                targets_over[v, h, ~mask_lab, nlc:] = self.sk(
                    outputs["logits_unlab_over"][v, h, ~mask_lab]
                ).type_as(targets)

        # compute swapped prediction loss
        loss_cluster = self.swapped_prediction(logits, targets)
        loss_overcluster = self.swapped_prediction(logits_over, targets_over)

        # update best head tracker
        self.loss_per_head += loss_cluster.clone().detach()

        # total loss
        loss_cluster = loss_cluster.mean()
        loss_overcluster = loss_overcluster.mean()
        loss = (loss_cluster + loss_overcluster) / 2

        # ⭐ NEW: Add concept-based regularization losses (if using concepts)
        if self.use_concepts and (self.hparams.lambda_sparse > 0 or self.hparams.lambda_intra > 0):
            # Get concept activations for first view, unlabeled samples
            with torch.no_grad():
                # Extract features
                feats = self.model.encoder(views[0][~mask_lab])
                # Get concept activations
                # concepts = self.model.concept_layer(F.normalize(feats))

                # Get concept activations - MUST match forward_heads() exactly!
                concepts_raw = self.model.concept_layer(feats) 
                
                # Apply output normalization (Label-Free CBM style)
                concepts = (concepts_raw - self.model.proj_mean) / self.model.proj_std  
            
            
            # Get cluster assignments for unlabeled samples (averaged over heads)
            cluster_probs = F.softmax(
                outputs["logits_unlab"][0, :, ~mask_lab, :] / self.hparams.temperature,
                dim=-1
            ).mean(dim=0)  # Average over heads: [num_unlab, num_clusters]
            
            # Compute regularization losses
            if self.hparams.lambda_sparse > 0:
                loss_sparse = self.concept_sparsity_loss(concepts, cluster_probs)
                loss = loss + self.hparams.lambda_sparse * loss_sparse
            else:
                loss_sparse = torch.tensor(0.0).to(self.device)
            
            if self.hparams.lambda_intra > 0:
                loss_intra = self.concept_consistency_loss(concepts, cluster_probs)
                loss = loss + self.hparams.lambda_intra * loss_intra
            else:
                loss_intra = torch.tensor(0.0).to(self.device)
            
            # Log concept losses
            self.log("loss_sparse", loss_sparse.detach(), on_step=False, on_epoch=True, sync_dist=True)
            self.log("loss_intra", loss_intra.detach(), on_step=False, on_epoch=True, sync_dist=True)

        # log
        results = {
            "loss": loss.detach(),
            "loss_cluster": loss_cluster.mean(),
            "loss_overcluster": loss_overcluster.mean(),
            "lr": self.trainer.optimizers[0].param_groups[0]["lr"],
        }

        self.log_dict(results, on_step=False, on_epoch=True, sync_dist=True)
        return loss

    def validation_step(self, batch, batch_idx, dl_idx):
        images, labels = batch
        tag = self.trainer.datamodule.dataloader_mapping[dl_idx]

        # forward
        outputs = self(images)

        if "unlab" in tag:  # use clustering head
            preds = outputs["logits_unlab"]
            preds_inc = torch.cat(
                [
                    outputs["logits_lab"].unsqueeze(0).expand(self.hparams.num_heads, -1, -1),
                    outputs["logits_unlab"],
                ],
                dim=-1,
            )
        else:  # use supervised classifier
            preds = outputs["logits_lab"]
            best_head = torch.argmin(self.loss_per_head)
            preds_inc = torch.cat(
                [outputs["logits_lab"], outputs["logits_unlab"][best_head]], dim=-1
            )
        preds = preds.max(dim=-1)[1]
        preds_inc = preds_inc.max(dim=-1)[1]

        self.metrics[dl_idx].update(preds, labels)
        self.metrics_inc[dl_idx].update(preds_inc, labels)

    def validation_epoch_end(self, _):
        results = [m.compute() for m in self.metrics]
        results_inc = [m.compute() for m in self.metrics_inc]
        # log metrics
        for dl_idx, (result, result_inc) in enumerate(zip(results, results_inc)):
            prefix = self.trainer.datamodule.dataloader_mapping[dl_idx]
            prefix_inc = "incremental/" + prefix
            if "unlab" in prefix:
                for (metric, values), (_, values_inc) in zip(result.items(), result_inc.items()):
                    name = "/".join([prefix, metric])
                    name_inc = "/".join([prefix_inc, metric])
                    avg = torch.stack(values).mean()
                    avg_inc = torch.stack(values_inc).mean()
                    best = values[torch.argmin(self.loss_per_head)]
                    best_inc = values_inc[torch.argmin(self.loss_per_head)]
                    self.log(name + "/avg", avg, sync_dist=True)
                    self.log(name + "/best", best, sync_dist=True)
                    self.log(name_inc + "/avg", avg_inc, sync_dist=True)
                    self.log(name_inc + "/best", best_inc, sync_dist=True)
            else:
                self.log(prefix + "/acc", result)
                self.log(prefix_inc + "/acc", result_inc)


def main(args):
    dm = get_datamodule(args, "discover")

    # ⭐ NEW: Add "CB-NCD" to run name if using concepts
    mode = "CB-NCD" if args.concept_checkpoint else "UNO"
    run_name = "-".join([mode, "discover", args.arch, args.dataset, args.comment])
    
    wandb_logger = pl.loggers.WandbLogger(
        save_dir=args.log_dir,
        name=run_name,
        project=args.project,
        entity=args.entity,
        offline=args.offline,
    )

    model = Discoverer(**args.__dict__)

    # Add checkpoint callback to save discovery model
    checkpoint_callback = DiscoverCheckpointCallback(checkpoint_dir="checkpoints")

    trainer = pl.Trainer.from_argparse_args(
        args,
        logger=wandb_logger,
        callbacks=[checkpoint_callback]
    )
    trainer.fit(model, dm)


if __name__ == "__main__":
    parser = pl.Trainer.add_argparse_args(parser)
    args = parser.parse_args()
    args.num_classes = args.num_labeled_classes + args.num_unlabeled_classes

    if not args.multicrop:
        args.num_small_crops = 0
    args.num_crops = args.num_large_crops + args.num_small_crops

    main(args)
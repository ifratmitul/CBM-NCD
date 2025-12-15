# Explainable Novel Class Discovery

Setup First
bashcd /data/CB-NCD
source /opt/conda/etc/profile.d/conda.sh
conda activate CB-NCD
mkdir -p datasets checkpoints logs/wandb data/concept_sets

## STAGE 1: Pretraining
bashpython main_pretrain.py \
    --dataset CIFAR10 \
    --num_labeled_classes 5 \
    --num_unlabeled_classes 5 \
    --gpus 1 \
    --precision 16 \
    --max_epochs 100 \
    --batch_size 256 \
    --arch resnet18 \
    --base_lr 0.1 \
    --min_lr 0.001 \
    --momentum_opt 0.9 \
    --weight_decay_opt 1.0e-4 \
    --warmup_epochs 10 \
    --temperature 0.1 \
    --comment "cifar10_5_5" \
    --data_dir datasets \
    --checkpoint_dir checkpoints \
    --log_dir logs \
    --project CB-NCD \
    --entity ifrat-ikhtear-university-of-south-dakota \
    --download

## STAGE 2: Train Concept Layer
bashpython train_concept_layer.py \
    --pretrained_encoder "checkpoints/encoder-resnet18-CIFAR10.pth" \
    --concept_set "concept-data/concept_sets/cifar10_filtered.txt" \
    --dataset CIFAR10 \
    --num_labeled_classes 5 \
    --num_unlabeled_classes 5 \
    --arch resnet18 \
    --n_iters 1000 \
    --batch_size 256 \
    --clip_cutoff 0.25 \
    --comment "cifar10_5_5" \
    --data_dir datasets \
    --checkpoint_dir checkpoints \
    --num_workers 8

## STAGE 3: Discovery (CB-NCD)
bashpython main_discover.py \
    --dataset CIFAR10 \
    --pretrained "checkpoints/pretrain-resnet18-CIFAR10-cifar10_5_5-epoch=99.ckpt" \
    --concept_checkpoint "checkpoints/concept_layer-resnet18-CIFAR10-cifar10_5_5.pth" \
    --num_labeled_classes 5 \
    --num_unlabeled_classes 5 \
    --lambda_sparse 0.1 \
    --lambda_intra 0.1 \
    --gpus 1 \
    --precision 16 \
    --max_epochs 200 \
    --batch_size 512 \
    --arch resnet18 \
    --base_lr 0.4 \
    --min_lr 0.001 \
    --momentum_opt 0.9 \
    --weight_decay_opt 1.5e-4 \
    --warmup_epochs 10 \
    --proj_dim 256 \
    --hidden_dim 2048 \
    --overcluster_factor 3 \
    --num_heads 5 \
    --num_hidden_layers 1 \
    --num_iters_sk 3 \
    --epsilon_sk 0.05 \
    --temperature 0.1 \
    --comment "cifar10_5_5_cbncd" \
    --data_dir datasets \
    --log_dir logs \
    --project CB-NCD \
    --entity ifrat-ikhtear-university-of-south-dakota \
    --num_workers 10
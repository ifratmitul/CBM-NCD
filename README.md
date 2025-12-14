# Explainable Novel Class Discovery

# Stage 1: Pretrain (200 epochs)
python pretrain.py \
    --dataset CIFAR10 \
    --num_labeled_classes 5 \
    --num_unlabeled_classes 5 \
    --gpus 1 \
    --max_epochs 200 \
    --comment "cifar10_5_5" \
    --data_dir datasets \
    --checkpoint_dir checkpoints \
    --download

#  Saves automatically:
#   - checkpoints/pretrain-resnet18-CIFAR10-cifar10_5_5-epoch=199.ckpt
#   - checkpoints/encoder-resnet18-CIFAR10.pth

# Stage 2b: Train Concepts
python train_concept_layer.py \
    --pretrained_encoder checkpoints/encoder-resnet18-CIFAR10.pth \
    --concept_set data/concept_sets/cifar10_filtered.txt \
    --dataset CIFAR10 \
    --num_labeled_classes 5 \
    --num_unlabeled_classes 5 \
    --n_iters 2000 \
    --batch_size 512 \
    --clip_cutoff 0.25 \
    --comment "cifar10_5_5" \
    --data_dir datasets \
    --checkpoint_dir checkpoints

# Stage 3: Discovery
python discover.py \
    --dataset CIFAR10 \
    --pretrained checkpoints/pretrain-resnet18-CIFAR10-cifar10_5_5-epoch=199.ckpt \
    --concept_checkpoint checkpoints/concept_layer-resnet18-CIFAR10-cifar10_5_5.pth \
    --num_labeled_classes 5 \
    --num_unlabeled_classes 5 \
    --lambda_sparse 0.1 \
    --lambda_intra 0.1 \
    --gpus 1 \
    --max_epochs 200 \
    --comment "cifar10_5_5" \
    --data_dir datasets \
    --checkpoint_dir checkpoints
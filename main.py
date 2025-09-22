from pathlib import Path
from os import environ

import torch
from torch import nn
from torch.utils.data import DataLoader, DistributedSampler
from torch.optim import SGD
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.nn.parallel import DistributedDataParallel
import torch.distributed as dist
import matplotlib.pyplot as plt
from accelerate import Accelerator, DataLoaderConfiguration
from tqdm import tqdm

from model import ResNet
from dataset import ImageNetTrain, ImageNetVal

dist.init_process_group(backend="nccl")
rank = int(environ["RANK"])
world_size = int(environ["WORLD_SIZE"])
local_rank = int(environ["LOCAL_RANK"])

torch.cuda.set_device(local_rank)
device = torch.device(f"cuda:{local_rank}")

BATCH_PER_PROCESS = 256 // world_size
CLASSES = 1000

model = ResNet("resnet152", classes=CLASSES).to(device)
model = DistributedDataParallel(model, device_ids=[local_rank])

optimizer = SGD(
    model.parameters(),
    lr=0.1,
    momentum=0.9,
    weight_decay=0.0001
)
scheduler = ReduceLROnPlateau(
    optimizer,
    factor=0.1,
    patience=10
)

train_dataset = ImageNetTrain(
    Path("ILSVRC2012/task12/train/img"),
    classes=CLASSES
)
train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True)
train_dataloader = DataLoader(
    train_dataset,
    batch_size=BATCH_PER_PROCESS,
    sampler=train_sampler,
    shuffle=False,
    num_workers=12,
    pin_memory=True
)

# val_dataset = ImageNetVal(
#     Path("ILSVRC2012/common/val/img"),
#     Path("ILSVRC2012/common/val/bbox"),
#     classes=train_dataset.classes
# )
# val_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True)
# val_dataloader = DataLoader(
#     val_dataset,
#     batch_size=BATCH_PER_PROCESS,
#     sampler=val_sampler,
#     shuffle=False,
#     num_workers=4,
#     pin_memory=True
# )

criterion = nn.CrossEntropyLoss()

def top_k_error(output: torch.Tensor, target: torch.Tensor, k: int) -> float:
    topk = torch.topk(output, k=k, dim=1).indices
    target = target.view(-1, 1).expand_as(topk)
    correct = (topk == target).any(dim=1).float()
    return 1 - correct.mean()

epoch_train_metrics = []
epoch_val_metrics = []

from time import time

for i in range(1000):
    train_sampler.set_epoch(i)

    train_metrics = []
    model.train()
    last = time()
    for inputs, targets in (pbar := tqdm(train_dataloader, disable=(rank != 0), smoothing=0)):
        collate = time()
        optimizer.zero_grad()

        inputs, targets = inputs.to(device, non_blocking=True), targets.to(device, non_blocking=True)

        predictions = model(inputs)
        inference = time()

        loss = criterion(predictions, targets)
        loss.backward()
        optimizer.step()
        backprop = time()

        loss = loss.detach()
        with torch.no_grad():
            err1 = top_k_error(predictions, targets, k=1)
            err5 = top_k_error(predictions, targets, k=5)

        train_metrics.append(torch.tensor(
            [loss.item(), err1.item(), err5.item()],
            device=device
        ))

        postprocess = time()

        if rank == 0:
            pbar.set_description(
                f"Collation : {collate-last:.3f}s, "
                f"Forward Pass : {inference-collate:.3f}s, "
                f"Back Prop : {backprop-inference:.3f}s, "
                f"Postprocess : {time()-backprop:.3f}s, "
                f"Loss : {loss.item():.4f}"
            )

        last = time()

    val_metrics = []
    model.eval()
    print("before")
    with torch.no_grad():
        last = time()
        for inputs, targets in (pbar := tqdm(val_dataloader, disable=(rank != 0), smoothing=0)):
            collate = time()
            inputs, targets = inputs.to(device, non_blocking=True), targets.to(device, non_blocking=True)
            predictions = model(inputs)
            inference = time()

            loss = criterion(predictions, targets)

            loss = loss.detach()
            err1 = top_k_error(predictions, targets, k=1)
            err5 = top_k_error(predictions, targets, k=5)

            val_metrics.append(torch.tensor(
                [loss.item(), err1.item(), err5.item()],
                device=predictions.device
            ))

            postprocess = time()

            if rank == 0:
                pbar.set_description(
                    f"Collation : {collate-last:.3f}s, "
                    f"Inference : {inference-collate:.3f}s, "
                    f"Postprocess : {time()-inference:.3f}s, "
                    f"Loss : {loss.item():.4f}"
                )

            last = time()

    print("here")

    train_metrics = torch.stack(train_metrics).mean(dim=0)
    dist.all_reduce(train_metrics, op=dist.ReduceOp.SUM)
    train_metrics /= world_size

    val_metrics = torch.stack(val_metrics).mean(dim=0)
    dist.all_reduce(val_metrics, op=dist.ReduceOp.SUM)
    val_metrics /= world_size


    epoch_train_metrics.append(train_metrics)
    epoch_val_metrics.append(val_metrics)

    scheduler.step(val_metrics[1])

    if rank == 0:
        print("="*64)
        print(f"EPOCH {i+1}")
        print(f"TRAIN - Loss:{train_metrics[0]:.3f} Top-1 Error:{train_metrics[1]*100:.2f} Top-5 Error:{train_metrics[2]*100:.2f}")
        print(f"VAL   - Loss:{val_metrics[0]:.3f} Top-1 Error:{val_metrics[1]*100:.2f} Top-5 Error:{val_metrics[2]*100:.2f}")
        print("="*64)

        train_array = torch.stack(epoch_train_metrics).numpy()
        val_array = torch.stack(epoch_val_metrics).numpy()

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        axes[0].plot(train_array[:, 0], label='Train Loss')
        axes[0].plot(val_array[:, 0], label='Val Loss')
        axes[0].set_title('Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].legend()
        axes[0].grid(True)

        axes[1].plot(train_array[:, 1], label='Train')
        axes[1].plot(val_array[:, 1], label='Val')
        axes[1].set_title('Top-1 Error Rate')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Error Rate')
        axes[1].legend()
        axes[1].grid(True)

        axes[2].plot(train_array[:, 2], label='Train')
        axes[2].plot(val_array[:, 2], label='Val')
        axes[2].set_title('Top-5 Error Rate')
        axes[2].set_xlabel('Epoch')
        axes[2].set_ylabel('Error Rate')
        axes[2].legend()
        axes[2].grid(True)

        plt.tight_layout()
        plt.savefig('results.png')
        plt.close()

dist.destroy_process_group()

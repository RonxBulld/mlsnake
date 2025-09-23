from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.optim as optim


# Ensure local src package is importable when running the script directly
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sota_data_pipeline.producer import BatchedProducer, RandomBatchFiller  # noqa: E402
from sota_data_pipeline.prefetcher import CUDAPrefetcher  # noqa: E402


def maybe_init_dist(backend: Optional[str]) -> tuple[bool, int, int, int]:
    """Initialize torch.distributed if environment indicates a distributed launch.

    Returns (is_dist, rank, world_size, local_rank).
    """
    try:
        import torch.distributed as dist
        # torchrun sets these environment variables
        if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
            if not dist.is_initialized():
                if backend is None:
                    backend = "nccl" if torch.cuda.is_available() else "gloo"
                dist.init_process_group(backend=backend)
            rank = dist.get_rank()
            world_size = dist.get_world_size()
            local_rank = int(os.environ.get("LOCAL_RANK", 0))
            return True, rank, world_size, local_rank
    except Exception:
        pass
    return False, 0, 1, 0


class SimpleConvNet(nn.Module):
    def __init__(self, in_ch: int, num_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_ch, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = x.flatten(1)
        return self.classifier(x)


def build_model(in_ch: int, num_classes: int, channels_last: bool, device: torch.device) -> nn.Module:
    model = SimpleConvNet(in_ch, num_classes)
    if channels_last:
        model = model.to(memory_format=torch.channels_last)
    model = model.to(device)
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="SOTA Data Pipeline Training Demo")
    # Data params
    parser.add_argument("--num-batches", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--height", type=int, default=224)
    parser.add_argument("--width", type=int, default=224)
    parser.add_argument("--in-channels", type=int, default=3)
    parser.add_argument("--num-classes", type=int, default=1000)
    parser.add_argument("--pool-size", type=int, default=8, help="Pinned host buffer pool size")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--prefetch-factor", type=int, default=4)
    parser.add_argument("--persistent-workers", action="store_true")
    parser.add_argument("--producer-pinned", action="store_true", help="Producer allocates pinned buffers itself")
    # Train params
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--channels-last", action="store_true")
    parser.add_argument("--amp", choices=["off", "fp16", "bf16"], default="bf16")
    # Runtime
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--prefetch", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dist-backend", type=str, default=None, help="Override distributed backend")

    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")

    is_dist, rank, world_size, local_rank = maybe_init_dist(args.dist_backend)

    if args.device == "cuda" and torch.cuda.is_available():
        if is_dist:
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
        else:
            device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    # Dataset and DataLoader
    batch_shape = (args.batch_size, args.in_channels, args.height, args.width)
    filler = RandomBatchFiller(num_classes=args.num_classes)
    dataset = BatchedProducer(
        num_batches=args.num_batches,
        batch_shape=batch_shape,
        make_batch_fn=filler,
        pool_size=args.pool_size,
        dtype=torch.float32,
        shard_by_rank=True,
    )

    from torch.utils.data import DataLoader

    pin_memory = False if args.producer_pinned else (device.type == "cuda")
    persistent_workers = args.persistent_workers and args.num_workers > 0
    prefetch_factor = args.prefetch_factor if args.num_workers > 0 else None

    loader = DataLoader(
        dataset,
        batch_size=None,  # producer yields full batches
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
        prefetch_factor=prefetch_factor,
    )

    # Prefetcher setup
    use_prefetch = args.prefetch and device.type == "cuda"
    iterator = CUDAPrefetcher(loader, device) if use_prefetch else iter(loader)

    # Model, optimizer, loss
    model = build_model(args.in_channels, args.num_classes, args.channels_last, device)

    if is_dist:
        if device.type == "cuda":
            model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[device.index])
        else:
            model = torch.nn.parallel.DistributedDataParallel(model)

    if args.compile:
        try:
            model = torch.compile(model)  # type: ignore[attr-defined]
        except Exception:
            pass

    criterion = nn.CrossEntropyLoss().to(device)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr)

    if args.amp == "fp16":
        amp_enabled = device.type == "cuda"
        amp_dtype = torch.float16
    elif args.amp == "bf16":
        amp_enabled = device.type == "cuda"
        amp_dtype = torch.bfloat16
    else:
        amp_enabled = False
        amp_dtype = torch.float32

    if device.type == "cuda" and args.channels_last:
        torch.backends.cudnn.benchmark = True

    def to_channels_last(x: torch.Tensor) -> torch.Tensor:
        return x.contiguous(memory_format=torch.channels_last) if args.channels_last else x

    for epoch in range(args.epochs):
        model.train()
        if is_dist:
            torch.distributed.barrier()
        start_epoch_time = time.time()

        # When not using CUDA prefetch, `iterator` is a plain iterator; rebuild each epoch
        if not use_prefetch:
            iterator = iter(loader)

        num_steps = 0
        data_time_acc = 0.0
        step_time_acc = 0.0

        while True:
            step_start = time.time()
            try:
                batch = next(iterator)
            except StopIteration:
                break
            data_time = time.time() - step_start

            x, y = batch
            if device.type == "cuda":
                x = to_channels_last(x)

            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                logits = model(x)
                loss = criterion(logits, y.to(device, non_blocking=True))

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            step_time = time.time() - step_start
            data_time_acc += data_time
            step_time_acc += step_time
            num_steps += 1

            if (not is_dist) or (torch.distributed.get_rank() == 0):
                if num_steps % 50 == 0:
                    ips = (num_steps * args.batch_size) / max(1e-6, time.time() - start_epoch_time)
                    print(f"epoch {epoch} step {num_steps}: loss={loss.item():.4f} data={data_time*1000:.1f}ms step={step_time*1000:.1f}ms ips={ips:.1f}")

        if (not is_dist) or (torch.distributed.get_rank() == 0):
            avg_data_ms = (data_time_acc / max(1, num_steps)) * 1000
            avg_step_ms = (step_time_acc / max(1, num_steps)) * 1000
            print(f"Epoch {epoch} done: steps={num_steps}, avg_data={avg_data_ms:.1f}ms, avg_step={avg_step_ms:.1f}ms")

    if is_dist:
        try:
            torch.distributed.destroy_process_group()
        except Exception:
            pass


if __name__ == "__main__":
    main()


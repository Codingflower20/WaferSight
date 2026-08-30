"""
Perceptual fine-tuning script.

Warm-restarts from model_best.pt and runs a short (50-75 epoch) fine-tune
with the perceptual-heavy loss to fix the "watercolor" smoothing visible
in the current outputs.

Usage:
    python finetune.py \
        --lr_dir sample_data/train/NoisyLR \
        --gt_dir sample_data/train/GT \
        --resume ./weights/model_best.pt \
        --out_dir ./weights_ft \
        --epochs 75 --batch_size 32 --lr 3e-5

Runtime on H200 with base_channels=96: roughly 1-1.5 min/epoch, so 75 epochs
is under 2 hours. Compared to the 8+ hours a full 500-epoch retrain would
take, this is the correct time allocation given your deadline.
"""
import argparse
import csv
import os
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split

from src.losses.finetune import FinetuneLoss
from src.models.gridguard import GridGuardNet
from src.utils.dataset import KLADataset


def set_seed(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision('high')
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


def _unwrap(model):
    return getattr(model, '_orig_mod', model)


def finetune(args):
    set_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(args.out_dir, exist_ok=True)

    # Mixed dataset: 50% real pairs, 50% synthetic from GT. This teaches the
    # model to invert the degradation model, not memorize the training LRs.
    full_dataset = KLADataset(
        args.lr_dir, args.gt_dir,
        training=True,
        mode="mixed",
        p_synth=0.5,
    )
    val_size = max(1, int(len(full_dataset) * 0.1))
    train_size = len(full_dataset) - val_size
    train_dataset, val_dataset = random_split(
        full_dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42),
    )

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        pin_memory=True, num_workers=4, persistent_workers=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        pin_memory=True, num_workers=4, persistent_workers=True,
    )

    model = GridGuardNet(in_c=1, out_c=1).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable params: {n_params:,}  (budget: 740,000)")
    assert n_params < 740_000

    # Warm restart from previous best weights.
    state = torch.load(args.resume, map_location=device, weights_only=True)
    state = {k.replace('_orig_mod.', ''): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    print(f"Loaded weights from {args.resume}")

    if args.compile and device.type == 'cuda':
        model = torch.compile(model, mode='reduce-overhead')

    # Very small LR to avoid destroying the calibration learned in main training.
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.02,
    )

    criterion = FinetuneLoss().to(device)

    csv_path = os.path.join(args.out_dir, 'finetune_log.csv')
    log_file = open(csv_path, 'w', newline='')
    writer = csv.writer(log_file)
    writer.writerow(['Epoch', 'Train_Loss', 'Val_Loss', 'LR'])

    best_val = float('inf')

    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        for noisy, clean, _ in train_loader:
            noisy = noisy.to(device, non_blocking=True)
            clean = clean.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            if device.type == 'cuda':
                with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                    output = model(noisy)
                loss = criterion(output.float(), clean.float())
            else:
                output = model(noisy)
                loss = criterion(output, clean)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
            optimizer.step()
            total += loss.item()
        avg_train = total / len(train_loader)

        model.eval()
        vtotal = 0.0
        with torch.no_grad():
            for noisy, clean, _ in val_loader:
                noisy = noisy.to(device, non_blocking=True)
                clean = clean.to(device, non_blocking=True)
                if device.type == 'cuda':
                    with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                        output = model(noisy)
                    vloss = criterion(output.float(), clean.float())
                else:
                    output = model(noisy)
                    vloss = criterion(output, clean)
                vtotal += vloss.item()
        avg_val = vtotal / len(val_loader)

        scheduler.step()
        cur_lr = scheduler.get_last_lr()[0]
        print(f"FT Epoch {epoch+1:03d}/{args.epochs} | Train {avg_train:.5f} | Val {avg_val:.5f} | LR {cur_lr:.2e}")
        writer.writerow([epoch + 1, avg_train, avg_val, cur_lr])
        log_file.flush()

        if avg_val < best_val:
            best_val = avg_val
            torch.save(_unwrap(model).state_dict(),
                       os.path.join(args.out_dir, 'model_best.pt'))

    torch.save(_unwrap(model).state_dict(), os.path.join(args.out_dir, 'model_final.pt'))
    log_file.close()
    print("Fine-tune complete.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--lr_dir', type=str, default='sample_data/train/NoisyLR')
    parser.add_argument('--gt_dir', type=str, default='sample_data/train/GT')
    parser.add_argument('--out_dir', type=str, default='./weights_ft')
    parser.add_argument('--resume', type=str, required=True)
    parser.add_argument('--epochs', type=int, default=75)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=3e-5)
    parser.add_argument('--no_compile', action='store_true')
    args = parser.parse_args()
    args.compile = not args.no_compile
    finetune(args)
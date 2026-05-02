import torch
import torch.nn as nn
from torch.utils.data import DataLoader, ConcatDataset
from torch.utils.data.dataloader import default_collate
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
import os
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from tqdm import tqdm
import logging

from config import Config
from dataset.video_dataset import VideoDataset
from models.deepfake_model import DeepfakeModel
from utils.preprocessing import train_transforms, val_transforms


def collate_fn(batch):
    batch = [b for b in batch if b[0] is not None]
    if not batch:
        return None, None
    return default_collate(batch)


def setup_logging():
    os.makedirs(Config.LOGS_PATH, exist_ok=True)
    logging.basicConfig(
        filename=os.path.join(Config.LOGS_PATH, 'training_resumed.log'),
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )


def rebuild_optimizer(model, epoch):
    if epoch < Config.UNFREEZE_LAYER4_EP:
        param_groups = [
            {'params': (list(model.temporal_attn.parameters()) +
                        list(model.channel_attn.parameters())  +
                        list(model.lstm.parameters())          +
                        list(model.pool_attn.parameters())     +
                        list(model.classifier.parameters())),
             'lr': Config.LR_HEAD}
        ]
    elif epoch < Config.UNFREEZE_ALL_EP:
        param_groups = model.get_param_groups(
            lr_head=Config.LR_HEAD,
            lr_layer4=Config.LR_LAYER4,
            lr_backbone=0.0
        )
        param_groups = [g for g in param_groups if g['lr'] > 0]
    else:
        param_groups = model.get_param_groups(
            lr_head=Config.LR_HEAD,
            lr_layer4=Config.LR_LAYER4,
            lr_backbone=Config.LR_BACKBONE
        )
    return AdamW(param_groups, weight_decay=Config.WEIGHT_DECAY)


def train_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    all_preds, all_labels, all_probs = [], [], []

    for batch in tqdm(dataloader, desc="Training"):
        if batch is None or batch[0] is None:
            continue

        sequences, labels = batch
        sequences = sequences.to(device)
        labels    = labels.float().to(device)

        original_labels = labels.cpu().numpy().astype(int)
        smoothed        = labels * 0.9 + 0.05

        optimizer.zero_grad()
        outputs = model(sequences).squeeze()
        loss    = criterion(outputs, smoothed)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        probs = torch.sigmoid(outputs).detach().cpu().numpy()
        preds = (probs > 0.5).astype(int)

        all_probs.extend(probs.tolist())
        all_preds.extend(preds.tolist())
        all_labels.extend(original_labels.tolist())
        total_loss += loss.item()

    acc = accuracy_score(all_labels, all_preds)
    f1  = f1_score(all_labels, all_preds, zero_division=0)
    auc = roc_auc_score(all_labels, all_probs)
    return total_loss / len(dataloader), acc, f1, auc


def validate_epoch(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0
    all_preds, all_labels, all_probs = [], [], []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Validating"):
            if batch is None or batch[0] is None:
                continue

            sequences, labels = batch
            sequences = sequences.to(device)
            labels    = labels.float().to(device)

            outputs = model(sequences).squeeze()
            loss    = criterion(outputs, labels)

            probs = torch.sigmoid(outputs).cpu().numpy()
            preds = (probs > 0.5).astype(int)

            all_probs.extend(probs.tolist())
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.cpu().numpy().astype(int).tolist())
            total_loss += loss.item()

    acc = accuracy_score(all_labels, all_preds)
    f1  = f1_score(all_labels, all_preds, zero_division=0)
    auc = roc_auc_score(all_labels, all_probs)
    return total_loss / len(dataloader), acc, f1, auc


def restore_model_phase(model, epoch):
    """
    Re-apply the exact same freeze/unfreeze state that was active
    at the given epoch during the original training run.
    This must match the phase logic in train.py exactly.
    """
    if epoch < Config.UNFREEZE_LAYER4_EP:
        model.freeze_cnn()
        print(f"  Phase 1 restored: CNN fully frozen")
    elif epoch < Config.UNFREEZE_ALL_EP:
        model.partial_fine_tune()
        print(f"  Phase 2 restored: layer4 unfrozen")
    else:
        model.unfreeze_cnn()
        print(f"  Phase 3 restored: full model unfrozen")


def main():
    Config.set_seed()
    setup_logging()
    os.makedirs(Config.MODEL_SAVE_PATH, exist_ok=True)

    checkpoint_path = os.path.join(Config.MODEL_SAVE_PATH, 'checkpoint.pth')
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"No checkpoint found at {checkpoint_path}")

    # ── Load checkpoint ───────────────────────────────────────────── #
    print(f"Loading checkpoint from {checkpoint_path} ...")
    checkpoint  = torch.load(checkpoint_path, map_location=Config.DEVICE)

    start_epoch = checkpoint['epoch'] + 1   # epoch 18 saved → resume from 19
    best_auc    = checkpoint['best_auc']

    print(f"  Resuming from epoch {start_epoch + 1}")  # human-readable (1-indexed)
    print(f"  Best AUC so far   : {best_auc:.6f}")

    # ── Datasets (identical to original train.py) ─────────────────── #
    celebdf_train = VideoDataset(
        os.path.join(Config.CELEBDF_PATH, 'train'),
        split='train',
        transform=train_transforms
    )
    ff_train = VideoDataset(
        os.path.join(Config.FACEFORENSICS_PATH, 'train'),
        split='train',
        transform=train_transforms
    )
    train_dataset = ConcatDataset([celebdf_train, ff_train])

    val_dataset = VideoDataset(
        os.path.join(Config.CELEBDF_PATH, 'val'),
        split='val',
        transform=val_transforms
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=Config.BATCH_SIZE,
        shuffle=True,
        num_workers=Config.NUM_WORKERS,
        pin_memory=Config.PIN_MEMORY,
        collate_fn=collate_fn
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=Config.BATCH_SIZE,
        shuffle=False,
        num_workers=Config.NUM_WORKERS,
        pin_memory=Config.PIN_MEMORY,
        collate_fn=collate_fn
    )

    # ── Model ─────────────────────────────────────────────────────── #
    model = DeepfakeModel().to(Config.DEVICE)

    # Restore the exact freeze state that was active at the saved epoch
    restore_model_phase(model, start_epoch)

    # Load weights AFTER restoring freeze state so requires_grad flags
    # are correct before the optimizer is built
    model.load_state_dict(checkpoint['model_state_dict'])
    print("  Model weights restored.")

    # ── Loss ──────────────────────────────────────────────────────── #
    pos_weight = torch.tensor([Config.POS_WEIGHT]).to(Config.DEVICE)
    criterion  = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    # ── Optimizer — rebuild for the correct phase, then restore state ─ #
    optimizer = rebuild_optimizer(model, start_epoch)
    try:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        print("  Optimizer state restored.")
    except Exception as e:
        # If param groups changed between runs this will fail — safe to ignore,
        # the optimizer simply starts fresh with the correct LRs
        print(f"  Optimizer state could not be restored ({e}) — starting fresh.")

    # ── Scheduler — rebuild then restore state ────────────────────── #
    scheduler = ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3, verbose=True
    )
    try:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        print("  Scheduler state restored.")
    except Exception as e:
        print(f"  Scheduler state could not be restored ({e}) — starting fresh.")

    # ── Resume training loop ──────────────────────────────────────── #
    for epoch in range(start_epoch, Config.EPOCHS):
        print(f"\nEpoch {epoch+1}/{Config.EPOCHS}")

        # Phase transitions — only fire if we cross a boundary mid-resume
        if epoch == Config.UNFREEZE_LAYER4_EP and start_epoch <= Config.UNFREEZE_LAYER4_EP:
            model.partial_fine_tune()
            optimizer = rebuild_optimizer(model, epoch)
            scheduler = ReduceLROnPlateau(
                optimizer, mode='min', factor=0.5, patience=3, verbose=True
            )
            print("Phase 2: layer4 unfrozen  lr=5e-5")

        elif epoch == Config.UNFREEZE_ALL_EP and start_epoch <= Config.UNFREEZE_ALL_EP:
            model.unfreeze_cnn()
            optimizer = rebuild_optimizer(model, epoch)
            scheduler = ReduceLROnPlateau(
                optimizer, mode='min', factor=0.5, patience=3, verbose=True
            )
            print("Phase 3: full model unfrozen — differential LRs")

        # ── Train + validate ─────────────────────────────────────── #
        t_loss, t_acc, t_f1, t_auc = train_epoch(
            model, train_loader, criterion, optimizer, Config.DEVICE
        )
        v_loss, v_acc, v_f1, v_auc = validate_epoch(
            model, val_loader, criterion, Config.DEVICE
        )

        scheduler.step(v_loss)

        msg = (f"Epoch {epoch+1}: "
               f"Train Loss={t_loss:.4f} Acc={t_acc:.4f} F1={t_f1:.4f} AUC={t_auc:.4f} | "
               f"Val   Loss={v_loss:.4f} Acc={v_acc:.4f} F1={v_f1:.4f} AUC={v_auc:.4f}")
        print(msg)
        logging.info(msg)

        # rolling checkpoint
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'best_auc': best_auc
        }, checkpoint_path)

        # best model
        if v_auc > best_auc:
            best_auc = v_auc
            torch.save(
                model.state_dict(),
                os.path.join(Config.MODEL_SAVE_PATH, 'best_model.pth')
            )
            print(f"  Best model saved — Val AUC: {best_auc:.6f}")

    print("\nResumed training complete.")


if __name__ == '__main__':
    main()
import torch
import os
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix
from tqdm import tqdm

from config import Config
from dataset.video_dataset import VideoDataset
from models.deepfake_model import DeepfakeModel          # flat import — matches your file layout
from utils.preprocessing import val_transforms           # flat import — matches your file layout


def collate_fn(batch):
    batch = [b for b in batch if b is not None and b[0] is not None]
    if not batch:
        return None, None
    return torch.utils.data.dataloader.default_collate(batch)


def evaluate(model, dataloader, device):
    model.eval()
    all_preds, all_labels, all_probs = [], [], []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            if batch is None or batch[0] is None:
                continue

            sequences, labels = batch
            sequences = sequences.to(device)
            labels    = labels.float().to(device)

            # original pass
            out1 = model(sequences)

            # horizontal flip TTA — dims=[-1] flips width on (B,T,C,H,W)
            out2 = model(torch.flip(sequences, dims=[-1]))

            outputs = ((out1 + out2) / 2).squeeze()
            probs   = torch.sigmoid(outputs).cpu().numpy()
            preds   = (probs > 0.5).astype(int)

            all_probs.extend(probs.tolist())
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.cpu().numpy().astype(int).tolist())

    acc = accuracy_score(all_labels, all_preds)
    f1  = f1_score(all_labels, all_preds, zero_division=0)
    auc = roc_auc_score(all_labels, all_probs)
    cm  = confusion_matrix(all_labels, all_preds)
    return acc, f1, auc, cm


def print_results(name, acc, f1, auc, cm):
    print(f"\n{'='*40}")
    print(f"  {name}")
    print(f"{'='*40}")
    print(f"  Accuracy : {acc*100:.2f}%")
    print(f"  F1       : {f1:.4f}")
    print(f"  AUC      : {auc:.4f}")
    if cm is not None:
        tn, fp, fn, tp = cm.ravel()
        print(f"  TP={tp}  TN={tn}  FP={fp}  FN={fn}")
        print(f"  Sensitivity (recall) : {tp/(tp+fn+1e-8):.4f}")
        print(f"  Specificity          : {tn/(tn+fp+1e-8):.4f}")


def load_model(device):
    """
    Tries best_model.pth first (saved as raw state dict).
    Falls back to checkpoint.pth (saved as wrapped dict).
    The two files have different formats because train.py saves them differently:
      best_model.pth  -> torch.save(model.state_dict(), path)        <- raw state dict
      checkpoint.pth  -> torch.save({'model_state_dict': ...}, path) <- wrapped dict
    """
    model = DeepfakeModel().to(device)

    best_path       = os.path.join(Config.MODEL_SAVE_PATH, 'best_model.pth')
    checkpoint_path = os.path.join(Config.MODEL_SAVE_PATH, 'checkpoint.pth')

    if os.path.exists(best_path):
        state_dict = torch.load(best_path, map_location=device)
        model.load_state_dict(state_dict)
        print(f"Loaded: best_model.pth")

    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        epoch = checkpoint.get('epoch', -1)
        print(f"Loaded: checkpoint.pth  (epoch {epoch + 1})")

    else:
        raise FileNotFoundError(
            f"No model found. Expected one of:\n  {best_path}\n  {checkpoint_path}"
        )

    model.eval()
    return model


def main():
    Config.set_seed()
    device = Config.DEVICE

    model = load_model(device)

    # ── CelebDF in-domain ─────────────────────────────────────────── #
    celebdf_loader = DataLoader(
        VideoDataset(
            os.path.join(Config.CELEBDF_PATH, 'test'),
            split='test',
            transform=val_transforms
        ),
        batch_size=Config.BATCH_SIZE,
        shuffle=False,
        num_workers=Config.NUM_WORKERS,
        collate_fn=collate_fn
    )

    # ── FaceForensics++ cross-domain ──────────────────────────────── #
    ff_loader = DataLoader(
        VideoDataset(
            os.path.join(Config.FACEFORENSICS_PATH, 'test'),
            split='test',
            transform=val_transforms
        ),
        batch_size=Config.BATCH_SIZE,
        shuffle=False,
        num_workers=Config.NUM_WORKERS,
        collate_fn=collate_fn
    )

    print("Evaluating on CelebDF (in-domain)...")
    c_acc, c_f1, c_auc, c_cm = evaluate(model, celebdf_loader, device)
    print_results("CelebDF — In-Domain", c_acc, c_f1, c_auc, c_cm)

    print("\nEvaluating on FaceForensics++ (cross-domain)...")
    f_acc, f_f1, f_auc, f_cm = evaluate(model, ff_loader, device)
    print_results("FaceForensics++ — Cross-Domain", f_acc, f_f1, f_auc, f_cm)

    print("\n" + "="*40)
    print("  SUMMARY vs ExplaNET paper targets")
    print("="*40)
    print(f"  CelebDF  Acc : {c_acc*100:.2f}%  (target >= 96.05%)")
    print(f"  FF++     Acc : {f_acc*100:.2f}%  (target >= 81.26%)")
    print(f"  CelebDF  AUC : {c_auc:.4f}  (target >= 0.95)")
    print(f"  FF++     AUC : {f_auc:.4f}")


if __name__ == '__main__':
    main()
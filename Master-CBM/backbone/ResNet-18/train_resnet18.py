#!/usr/bin/env python3
"""
train_resnet18.py - RM-CBM 用バックボーン: ResNet-18 による軟口蓋癌分類 (固定分割, 2026-12-20)

Baseline_SP/ResNet/ResNet-18/train_resnet18.py のコピー。変えたのは次の 3 つ:
    1. 層化 5-fold をやめ、filename_mapping.csv の dataset 列 (train 320 枚 / val 80 枚) をそのまま使う
    2. 学習の本体を run_training() にまとめ、optuna_resnet18.py も同じ関数を呼ぶ (探索の値が本番でそのまま再現できる)
    3. GPU は --gpu を付けたときだけ CUDA_VISIBLE_DEVICES を書き換える (付けなければ環境変数のまま)
モデル、データ拡張 (色相なし、上下・左右反転あり)、損失、スケジュール、早期終了は元と同じ。

注意: val 80 枚は早期終了と探索の両方に使うので、val の値は高めに出る。独立したテストの値ではない。

Usage:
    CUDA_DEVICE_ORDER=PCI_BUS_ID python train_resnet18.py --gpu 2 [--lr ...] [--unfreeze_blocks ...] [--visual_lr ...] [--weight_decay ...]
"""

import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import csv
import math
import json
import time
import random
import argparse
from datetime import datetime, timezone, timedelta

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Dataset
from PIL import Image
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

JST   = timezone(timedelta(hours=9))
SEP70 = "=" * 70
SEP60 = "-" * 60

# ──────────────────────────── Dataset ─────────────────────────────────────────

class SoftPalateCancerDataset(Dataset):
    def __init__(self, data_root, split='train', transform=None):
        self.transform = transform
        self.img_dir   = os.path.join(data_root, 'data')
        self.samples   = []

        mapping_path = os.path.join(data_root, 'filename_mapping.csv')
        with open(mapping_path, encoding='utf-8-sig', newline='') as f:
            for row in csv.DictReader(f):
                if split == 'all' or row['dataset'] == split:
                    cancer = 1 if '癌あり' in row['original_path'] else 0
                    self.samples.append({'filename': row['new_filename'], 'cancer': cancer})

        self.cancer_count     = sum(s['cancer'] for s in self.samples)
        self.non_cancer_count = len(self.samples) - self.cancer_count

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s        = self.samples[idx]
        image    = Image.open(os.path.join(self.img_dir, s['filename'])).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image, torch.tensor(s['cancer'], dtype=torch.long)


def get_transform(is_training=True):
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])
    if is_training:
        return transforms.Compose([
            transforms.RandomResizedCrop(
                size=(224, 224), scale=(0.75, 1.0), ratio=(0.75, 1.33),
                interpolation=transforms.InterpolationMode.BICUBIC,
            ),
            # [Baseline/ResNet/B-ResNet-18] 色相をなくした (hue 0.1 → 0, 2026-10-11)。理由は冒頭の説明を参照
            transforms.ColorJitter(brightness=0.2, contrast=0.2,
                                   saturation=0.2, hue=0.0),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            normalize,
        ])
    else:
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            normalize,
        ])

# ──────────────────────────── Model ───────────────────────────────────────────

class ResNet18Classifier(nn.Module):
    """ResNet18 (ImageNet事前学習) → 癌 2クラス分類

    backbone: conv1〜layer4〜avgpool (出力 512次元)
    head: Linear(512, 2)

    凍結設定:
        0: 全凍結 / 1: layer4のみ / 2: layer3+4 / 3: layer2+3+4 / 4: 全解凍
    """

    # backbone内の残差ブロックグループのインデックス
    # 0:conv1, 1:bn1, 2:relu, 3:maxpool, 4:layer1, 5:layer2, 6:layer3, 7:layer4, 8:avgpool
    _BLOCK_INDICES = [4, 5, 6, 7]

    def __init__(self):
        super().__init__()
        resnet = tv_models.resnet18(weights=tv_models.ResNet18_Weights.IMAGENET1K_V1)
        self.backbone = nn.Sequential(*list(resnet.children())[:-1])  # avgpoolまで
        self.head     = nn.Linear(512, 2)
        for p in self.backbone.parameters():
            p.requires_grad = False

    def unfreeze_last(self, n: int):
        if n <= 0:
            return
        targets = set(self._BLOCK_INDICES[-n:])
        for idx, child in enumerate(self.backbone.children()):
            if idx in targets:
                for p in child.parameters():
                    p.requires_grad = True

    def n_trainable_blocks(self) -> int:
        count = 0
        for idx, child in enumerate(self.backbone.children()):
            if idx in self._BLOCK_INDICES:
                if any(p.requires_grad for p in child.parameters()):
                    count += 1
        return count

    def forward(self, x):
        feat   = self.backbone(x).flatten(1)  # [B, 512]
        logits = self.head(feat)              # [B, 2]
        return logits

# ──────────────────────────── Train / Eval ────────────────────────────────────

def train_one_epoch(model, dataloader, optimizer, device, class_weights=None):
    model.train()
    total_loss = 0.0
    all_probs, all_labels = [], []

    for images, labels in dataloader:
        images = images.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()
        logits = model(images)
        loss   = F.cross_entropy(logits, labels, weight=class_weights)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        probs = torch.softmax(logits, dim=1)[:, 1]
        all_probs.extend(probs.detach().cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    all_probs  = np.array(all_probs)
    all_labels = np.array(all_labels)
    all_preds  = (all_probs >= 0.5).astype(int)
    acc  = (all_preds == all_labels).mean()
    bmac = balanced_accuracy_score(all_labels, all_preds)
    return total_loss / len(dataloader), acc, bmac


@torch.no_grad()
def evaluate(model, dataloader, device, threshold=0.5, class_weights=None):
    model.eval()
    total_loss = 0.0
    all_probs, all_labels = [], []

    for images, labels in dataloader:
        images = images.to(device)
        labels = labels.to(device)
        logits = model(images)
        loss   = F.cross_entropy(logits, labels, weight=class_weights)
        total_loss += loss.item()
        probs = torch.softmax(logits, dim=1)[:, 1]
        all_probs.extend(probs.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    all_probs  = np.array(all_probs)
    all_labels = np.array(all_labels)
    all_preds  = (all_probs >= threshold).astype(int)

    acc  = (all_preds == all_labels).mean()
    bmac = balanced_accuracy_score(all_labels, all_preds)

    tp = int(((all_preds == 1) & (all_labels == 1)).sum())
    tn = int(((all_preds == 0) & (all_labels == 0)).sum())
    fp = int(((all_preds == 1) & (all_labels == 0)).sum())
    fn = int(((all_preds == 0) & (all_labels == 1)).sum())

    sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    npv  = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    f1   = 2 * prec * sens / (prec + sens) if (prec + sens) > 0 else 0.0
    try:
        auc = roc_auc_score(all_labels, all_probs)
    except ValueError:
        auc = 0.0

    return {
        'loss': total_loss / len(dataloader),
        'accuracy': acc, 'bmac': bmac,
        'sensitivity': sens, 'specificity': spec,
        'precision': prec, 'npv': npv, 'f1': f1, 'auc': auc,
        'tp': tp, 'tn': tn, 'fp': fp, 'fn': fn,
        'all_preds': all_preds, 'all_labels': all_labels,
    }

# ──────────────────────────── Logger ──────────────────────────────────────────

class Logger:
    def __init__(self, log_path):
        self.log_path = log_path

    def log(self, msg):
        print(msg)
        with open(self.log_path, 'a', encoding='utf-8') as f:
            f.write(msg + "\n")

    def log_header(self, args, train_dataset, val_dataset, model, timestamp, device):
        total_params     = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        n_unfrozen       = model.n_trainable_blocks()
        block_names      = ['layer1', 'layer2', 'layer3', 'layer4']

        if n_unfrozen == 0:
            freeze_str = '全凍結 (fully frozen)'
        else:
            active     = ', '.join(block_names[-n_unfrozen:])
            freeze_str = f'後尾 {n_unfrozen} ブロック解凍 ({active}), visual_lr={args.visual_lr}'

        lines = [
            SEP70,
            f"                       学習 開始",
            SEP70,
            f"開始時刻：{datetime.now(JST).strftime('%Y-%m-%d %H:%M:%S')}",
            f"Run ID：{timestamp}",
            f"ログファイル：{self.log_path}",
            SEP60,
            "【環境】",
            f"乱数シード (seed)：{args.seed}",
            f"決定論モード (deterministic)：True",
            f"PyTorch バージョン：{torch.__version__}",
            f"CUDA 利用可能：{torch.cuda.is_available()}",
        ]
        if torch.cuda.is_available():
            lines += [
                f"CUDA バージョン：{torch.version.cuda}",
                f"GPU デバイス：{torch.cuda.get_device_name(0)}",
            ]
        lines += [
            f"使用デバイス：{device}",
            "",
            "【データセット】",
            f"データルート    : {args.data_root}",
            "分割            : filename_mapping.csv の dataset 列 (固定の train/val)",
            f"訓練データ数    : {len(train_dataset)} 枚 (癌あり={train_dataset.cancer_count}, 癌なし={train_dataset.non_cancer_count})",
            f"検証データ数    : {len(val_dataset)} 枚 (癌あり={val_dataset.cancer_count}, 癌なし={val_dataset.non_cancer_count})",
            "",
            "【モデル構造】",
            f"モデル               : ResNet18 (IMAGENET1K_V1 事前学習)",
            f"  凍結状態           : {freeze_str}",
            f"分類器               : Linear(512, 2)",
            f"総パラメータ数       : {total_params:,}",
            f"学習可能パラメータ   : {trainable_params:,} (約 {trainable_params / total_params * 100:.1f}%)",
            f"スケジューラ         : LambdaLR cosine (lr_min_ratio={args.lr_min_ratio})",
            "",
            "【ハイパーパラメータ】",
            f"エポック数       : {args.epochs}",
            f"バッチサイズ     : {args.batch_size}",
            f"初期学習率 (lr)   : {args.lr}",
            f"解凍ブロック数 (unfreeze_blocks): {args.unfreeze_blocks}",
            f"画像エンコーダ lr (visual_lr)   : {args.visual_lr}",
            f"Weight Decay      : {args.weight_decay}",
            f"早期終了 patience: {args.patience}",
            f"閾値 (threshold) : {args.threshold}",
            "",
            "【損失関数】",
            "CrossEntropy (クラス重み付き)",
            "",
            "【全引数】",
        ]
        for k, v in vars(args).items():
            lines.append(f"  {k:<22} = {v}")
        lines.append(SEP70)
        lines.append("")

        with open(self.log_path, 'w', encoding='utf-8') as f:
            f.write("\n".join(lines) + "\n")
        for line in lines:
            print(line)

# ──────────────────────────── Curves ──────────────────────────────────────────

def save_curves(history, timestamp, output_dir):
    epochs = list(range(1, len(history['train_loss']) + 1))

    def _save(data_dict, ylabel, title, fname):
        fig, ax = plt.subplots(figsize=(8, 5))
        color_map = {'Train': 'tab:blue', 'Val': 'tab:orange'}
        for label, vals in data_dict.items():
            color = next((c for k, c in color_map.items() if k in label), None)
            ax.plot(epochs[:len(vals)], vals,
                    color=color, marker='o', markersize=3, label=label)
        ax.set(xlabel='Epoch', ylabel=ylabel, title=title)
        ax.legend(); ax.grid(True, alpha=0.3)
        fig.tight_layout()
        path = os.path.join(output_dir, f'{timestamp}_{fname}.png')
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()
        return path

    paths = {}
    paths['loss_curve'] = _save({'Train': history['train_loss'], 'Val': history['val_loss']},
                                'Loss', 'Loss Curve', 'loss_curve')
    paths['auc_curve']  = _save({'Val': history['val_auc']},
                                'AUC', 'AUC Curve (Val)', 'auc_curve')
    paths['bmac_curve'] = _save({'Train': history['train_bmac'], 'Val': history['val_bmac']},
                                'Balanced Accuracy', 'BMAC Curve', 'bmac_curve')
    paths['lr_curve']   = _save({'LR': history['lr']},
                                'Learning Rate', 'LR Curve', 'lr_curve')
    return paths

# ──────────────────────────── Utilities ───────────────────────────────────────

def fix_seeds(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    torch.use_deterministic_algorithms(True)


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2 ** 32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def reset_peak_memory(device):
    """次のtrain/eval呼び出し分のVRAMピーク計測をリセットする(CUDAのみ対応)。"""
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)


def peak_memory_gb(device):
    """直近のreset_peak_memory以降のVRAM最大使用量をGB換算で返す(CUDA以外はNone)。"""
    if device.type == 'cuda':
        return torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    return None


def build_optimizer(model, args):
    if args.unfreeze_blocks > 0 and args.visual_lr > 0:
        model.unfreeze_last(args.unfreeze_blocks)
        param_groups = [
            {
                'params': [p for p in model.backbone.parameters() if p.requires_grad],
                'lr':     args.visual_lr,
                'name':   'backbone',
            },
            {
                'params': list(model.head.parameters()),
                'lr':     args.lr,
                'name':   'head',
            },
        ]
    else:
        param_groups = [p for p in model.parameters() if p.requires_grad]
    return torch.optim.AdamW(param_groups, lr=args.lr, weight_decay=args.weight_decay)

# ──────────────────────────── Main ────────────────────────────────────────────

METRIC_KEYS = ['accuracy', 'bmac', 'sensitivity', 'specificity', 'precision', 'npv', 'f1', 'auc']


def run_training(args, device, on_epoch=None):
    """固定分割で 1 回学習する。本番 (main) と探索 (optuna_resnet18.py) の両方がこれを呼ぶ。

    検証損失が最良のエポックの指標を返す。on_epoch(info) は各エポックの後に呼ばれる (ログ・重みの保存用)。
    """
    fix_seeds(args.seed)
    train_dataset = SoftPalateCancerDataset(args.data_root, split='train', transform=get_transform(True))
    val_dataset   = SoftPalateCancerDataset(args.data_root, split='val',   transform=get_transform(False))

    g = torch.Generator()
    g.manual_seed(args.seed)
    pin = device.type == 'cuda'
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=pin,
                              worker_init_fn=seed_worker, generator=g)
    val_loader   = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False,
                              num_workers=args.num_workers, pin_memory=pin)

    model = ResNet18Classifier().to(device)
    n_pos, n_neg  = train_dataset.cancer_count, train_dataset.non_cancer_count
    n_total       = n_pos + n_neg
    class_weights = torch.tensor([n_total / (2.0 * n_neg), n_total / (2.0 * n_pos)],
                                 dtype=torch.float32, device=device)
    optimizer = build_optimizer(model, args)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda e: args.lr_min_ratio + (1.0 - args.lr_min_ratio) * (1.0 + math.cos(math.pi * e / args.epochs)) / 2.0)

    if on_epoch:
        on_epoch({'epoch': 0, 'model': model, 'train_dataset': train_dataset, 'val_dataset': val_dataset,
                  'class_weights': class_weights})

    history  = {k: [] for k in ('train_loss', 'val_loss', 'train_acc', 'val_acc', 'train_bmac', 'val_bmac',
                                'val_auc', 'val_f1', 'lr')}
    best     = None
    patience = 0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        reset_peak_memory(device)
        lr = optimizer.param_groups[-1]['lr']          # このエポックで使った head の学習率
        train_loss, train_acc, train_bmac = train_one_epoch(model, train_loader, optimizer, device,
                                                            class_weights=class_weights)
        # 発散したら評価の前に止める (NaN の確率では AUC が計算できない)
        if not math.isfinite(train_loss):
            raise FloatingPointError(f'epoch {epoch} で訓練損失が NaN/Inf')
        m = evaluate(model, val_loader, device, args.threshold, class_weights=class_weights)
        if not math.isfinite(m['loss']):
            raise FloatingPointError(f'epoch {epoch} で検証損失が NaN/Inf')
        scheduler.step()

        for k, v in (('train_loss', train_loss), ('val_loss', m['loss']), ('train_acc', train_acc),
                     ('val_acc', m['accuracy']), ('train_bmac', train_bmac), ('val_bmac', m['bmac']),
                     ('val_auc', m['auc']), ('val_f1', m['f1']), ('lr', lr)):
            history[k].append(float(v))

        improved = best is None or m['loss'] < best['val_loss']
        if improved:
            best = {'best_epoch': epoch, 'val_loss': float(m['loss']),
                    **{k: float(m[k]) for k in METRIC_KEYS}, **{k: int(m[k]) for k in ('tp', 'tn', 'fp', 'fn')}}
            patience = 0
        else:
            patience += 1
        if on_epoch:
            on_epoch({'epoch': epoch, 'model': model, 'metrics': m, 'train_loss': train_loss, 'train_acc': train_acc,
                      'train_bmac': train_bmac, 'lr': lr, 'improved': improved, 'patience': patience,
                      'elapsed': time.time() - t0, 'peak_vram_gb': peak_memory_gb(device)})
        if patience >= args.patience:
            break
    return best, history


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(
        description='ResNet18 Backbone Training (fixed train/val split) for Soft Palate Cancer Classification',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument('--data_root', type=str,
                        default=os.path.abspath(os.path.join(here, '..', '..', '..', 'dataset', 'ccbm_20251109_annotated')))
    parser.add_argument('--output_dir',       type=str,   default=here)
    parser.add_argument('--epochs',           type=int,   default=100)
    parser.add_argument('--batch_size',       type=int,   default=8)
    # 既定値はモデル C (layer4 のみ学習、train_resnet18_result_20261220_162922) の設定。SAE で使っている重みと同じ値 (2026-12-23 変更)
    # 変更前 (Baseline_SP から引き継いだ値): lr 0.001348345813541596, unfreeze_blocks 4, visual_lr 0.00013482231558593726, weight_decay 0.002293762838364218
    parser.add_argument('--lr',               type=float, default=0.0004945655366477235)
    parser.add_argument('--unfreeze_blocks',  type=int,   default=1, choices=range(5))
    parser.add_argument('--visual_lr',        type=float, default=6.672990999473442e-05)
    parser.add_argument('--lr_min_ratio',     type=float, default=0.01)
    parser.add_argument('--weight_decay',     type=float, default=0.013509231862741633)
    parser.add_argument('--patience',         type=int,   default=10)
    parser.add_argument('--threshold',        type=float, default=0.5)
    parser.add_argument('--seed',             type=int,   default=42)
    parser.add_argument('--gpu',              type=str,   default=None, help='使う GPU の番号')
    parser.add_argument('--device',           type=str,   default='cuda')
    parser.add_argument('--num_workers',      type=int,   default=4)
    args = parser.parse_args()

    if args.gpu is not None:
        os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    device = torch.device(args.device)

    timestamp  = datetime.now(JST).strftime('%Y%m%d_%H%M%S')
    result_dir = os.path.join(args.output_dir, f'train_resnet18_result_{timestamp}')
    os.makedirs(result_dir, exist_ok=True)
    logger    = Logger(os.path.join(result_dir, 'train_log.txt'))
    best_path = os.path.join(result_dir, 'best_model.pth')

    def on_epoch(e):
        if e['epoch'] == 0:
            logger.log_header(args, e['train_dataset'], e['val_dataset'], e['model'], timestamp, device)
            w = e['class_weights']
            logger.log(f"クラス重み: Non-Cancer={w[0]:.4f}, Cancer={w[1]:.4f}")
            return
        m = e['metrics']
        logger.log(f"\n{'=' * 20} Epoch {e['epoch']} 評価結果 {'=' * 20}")
        logger.log(f"訓練損失 (Train Loss): {e['train_loss']:.4f}")
        logger.log(f"検証損失 (Val Loss)  : {m['loss']:.4f}")
        logger.log(SEP60)
        logger.log(f"  正解率 (Accuracy)           : Train {e['train_acc']:.4f} | Val {m['accuracy']:.4f}")
        logger.log(f"  Balanced Accuracy (BMAC)    : Train {e['train_bmac']:.4f} | Val {m['bmac']:.4f}")
        logger.log(f"  感度 (Sensitivity)          : {m['sensitivity']:.4f}  (Val)")
        logger.log(f"  特異度 (Specificity)        : {m['specificity']:.4f}  (Val)")
        logger.log(f"  適合率 (Precision)          : {m['precision']:.4f}  (Val)")
        logger.log(f"  AUCスコア (AUC)             : {m['auc']:.4f}  (Val)")
        logger.log(f"  F1値 (F1-Score)             : {m['f1']:.4f}  (Val)")
        vram = f", 最大VRAM使用量: {e['peak_vram_gb']:.2f} GB" if e['peak_vram_gb'] is not None else ''
        logger.log(f"(エポック所要時間: {e['elapsed']:.1f} 秒, LR: {e['lr']:.2e}{vram})")
        if e['improved']:
            torch.save(e['model'].state_dict(), best_path)
            logger.log(f">>> ベストモデル更新: val_loss={m['loss']:.4f} -> {best_path}")
        elif e['patience'] >= args.patience:
            logger.log(f"\n!! 早期終了: {e['patience']} エポック連続で検証損失が改善しなかったため停止 !!")

    best, history = run_training(args, device, on_epoch)

    logger.log(f"\n{SEP70}\nベストサマリー (epoch {best['best_epoch']}, val)\n{SEP70}")
    logger.log(f"{'val_loss':<12}: {best['val_loss']:.4f}")
    for k in METRIC_KEYS:
        logger.log(f"{k:<12}: {best[k]:.4f}")
    logger.log(f"TP={best['tp']}, TN={best['tn']}, FP={best['fp']}, FN={best['fn']}")
    logger.log(SEP70)

    save_curves(history, timestamp, result_dir)
    with open(os.path.join(result_dir, f'{timestamp}_history.json'), 'w') as f:
        json.dump(history, f, indent=2)
    with open(os.path.join(result_dir, 'summary.json'), 'w') as f:
        json.dump({'best': best, 'args': vars(args)}, f, indent=2)
    print(f"\n完了しました。結果ディレクトリ: {result_dir}")


if __name__ == '__main__':
    main()

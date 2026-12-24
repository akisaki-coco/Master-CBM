#!/usr/bin/env python3
"""
mcbm_sae.py - モデル C (ResNet-18, layer4 のみ解凍) の GAP 後の特徴に M-CBM の SAE を学習する (2026-12-20)

SAE の形・損失・学習の回し方は M-CBM 公式 (M-CBM-main/mcbm/scripts/train_sae.py と sparse_autoencoder 1.10.0) と同じ。
  h = ReLU(W_E (a - b_D) + b_E),  a^ = W_D h + b_D  (W_D の各列は長さ 1。勾配の平行成分を除き、更新後に正規化)
  損失 = 次元の平均の二乗誤差 + λ Σ|h|   (論文の式 1 は二乗誤差の和だが、公式コードは平均。λ の値は公式コードの尺度)
  Adam, バッチ 32, 最大 1000 エポック, 検証の全損失で早期終了 (patience 50), seed 42, 特徴の正規化なし
  枝刈り: 学習画像 10 枚未満でしか反応しないニューロンを除く。閾値は固定 (2026-12-21 変更。公式は 25 枚から始め、recovered CE の低下が
          許容値以内の最大の閾値まで上げる。今回は検証が 32 枚で recovered CE が揺れるため、引き上げをやめた)
探索: 隠れニューロン数 m ごとに 学習率 × λ の総当たり
分割: train 320 枚を公式 CUB と同じ方法 (val_split 0.1, 層化, seed 42) で学習 288 / 検証 32 に分ける。評価 80 枚は記録だけで、選択に使わない
      (320 枚はモデル C の学習に使った画像。80 枚はモデル C の早期終了と探索に使った画像)
選び方 (独自。論文は指標を見て手で選んでいる): m ごとに、学習画像の L0 ≤ min(20, m/2) の中で検証の再構成誤差が最小の設定
      20 は論文の ISIC2018 の L0 17.14 を目安にした値 (--l0_max)

出力 results/<日時>/
  runs.csv (全設定)  selected.csv (m ごとに選んだ設定)  neurons.csv (選んだ設定のニューロンごと)  features.npz  args.json  log.txt
  sae_m<m>.pt (選んだ SAE)  fig_summary.png  fig_grid.png (λ と学習率: 再構成誤差・L0・recovered CE・recovered acc/BMAC)  fig_density.png (反応頻度の分布, 論文 図 5)
  fig_pruning.png (枝刈り, 論文 図 6)  top_images/m<m>.png (よく反応する画像 5 枚, 論文 図 15〜17)

Usage (CUDA が利用可能なら自動で GPU を使用。--gpu で GPU 番号を指定可能):
    CUDA_DEVICE_ORDER=PCI_BUS_ID python mcbm_sae.py --gpu 0
"""

import os
os.environ.setdefault('OMP_NUM_THREADS', '1')      # 並列で回すので 1 プロセス 1 スレッド (torch の import より前)
import sys
import copy
import json
import math
import time
import random
import argparse
import multiprocessing as mp
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.model_selection import train_test_split

HERE = os.path.dirname(os.path.abspath(__file__))
BACKBONE = os.path.abspath(os.path.join(HERE, '..', '..', 'backbone', 'ResNet-18'))

M_LIST  = [4, 8, 16, 32, 64, 128, 256, 512, 1024]
LR_LIST = [1e-4, 3e-4, 1e-3, 3e-3]                                  # 公式: CUB・ISIC 1e-4, ImageNet 1e-3
L1_LIST = [1e-4, 3e-4, 5e-4, 1e-3, 2e-3, 3e-3, 5e-3, 7e-3, 1e-2]    # 公式: ISIC 5e-4, ImageNet 1e-3, CUB 2e-3 (1e-4〜5e-4 の間を補完)
BATCH, EPOCHS, PATIENCE = 32, 1000, 50
MIN_ACTIVE = 10      # 公式は 25 (ISIC2018 は学習約 1 万枚)。今回は 288 枚なので 10 に変更 (2026-12-21)


# ──────────────────────────── SAE (sparse_autoencoder 1.10.0 と同じ) ────────────

class SAE(torch.nn.Module):
    def __init__(self, n, m, device='cpu'):
        super().__init__()
        w_enc = torch.empty(m, n)
        b_enc = torch.zeros(m)
        torch.nn.init.kaiming_uniform_(w_enc, nonlinearity='relu')
        torch.nn.init.uniform_(b_enc, -1 / math.sqrt(n), 1 / math.sqrt(n))
        w_dec = torch.empty(n, m)
        torch.nn.init.normal_(w_dec)
        self.tied_bias = torch.nn.Parameter(torch.zeros(n, device=device))
        self.W_enc = torch.nn.Parameter(w_enc.to(device))
        self.b_enc = torch.nn.Parameter(b_enc.to(device))
        self.W_dec = torch.nn.Parameter(w_dec.to(device))
        self.normalize()
        self.W_dec.register_hook(self._remove_parallel)

    def _remove_parallel(self, grad):
        w = self.W_dec / self.W_dec.norm(dim=0, keepdim=True)
        return grad - (grad * w).sum(0) * w

    @torch.no_grad()
    def normalize(self):
        self.W_dec.copy_(F.normalize(self.W_dec, dim=0))

    def encode(self, x):
        return F.relu(F.linear(x - self.tied_bias, self.W_enc, self.b_enc))

    def decode(self, h):
        return F.linear(h, self.W_dec) + self.tied_bias

    def forward(self, x):
        h = self.encode(x)
        return h, self.decode(h)


def loss_of(sae, x, l1):
    h, xh = sae(x)
    return ((x - xh) ** 2).mean(-1).mean() + l1 * h.abs().sum(-1).mean()


def train_sae(x_tr, x_va, m, l1, lr, seed):
    dev = x_tr.device
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    sae = SAE(x_tr.shape[1], m, device=dev)
    opt = torch.optim.Adam(sae.parameters(), lr=lr)
    best, best_state, best_epoch, wait = float('inf'), None, 0, 0
    for epoch in range(1, EPOCHS + 1):
        torch.empty((), dtype=torch.int64).random_(generator=gen)      # 公式と同じ乱数の消費 (並びをそろえる)
        for idx in torch.randperm(len(x_tr), generator=gen).to(dev).split(BATCH):
            opt.zero_grad()
            loss_of(sae, x_tr[idx], l1).backward()
            opt.step()
            sae.normalize()
        with torch.no_grad():
            val = float(loss_of(sae, x_va, l1))
        if val < best:
            best, best_state, best_epoch, wait = val, {k: v.detach().clone() for k, v in sae.state_dict().items()}, epoch, 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    if best_state is None:
        raise FloatingPointError('検証損失が一度も有限にならなかった')
    sae.load_state_dict(best_state)
    return sae, best, best_epoch, epoch


# ──────────────────────────── 指標 (論文 付録 B) ──────────────────────────────────

def _bmac(pred, y):
    pos, neg = (y == 1), (y == 0)
    sens = float((pred[pos] == 1).float().mean()) if pos.any() else 0.0
    spec = float((pred[neg] == 0).float().mean()) if neg.any() else 0.0
    return 0.5 * (sens + spec) if (pos.any() and neg.any()) else (sens if pos.any() else spec)


@torch.no_grad()
def recovered(sae, d, split, keep):
    """recovered CE = (L(0) - L(a^)) / (L(0) - L(a)) と recovered accuracy (通常 / 均衡正解率 BMAC)。keep 以外のニューロンは 0 にする。"""
    x, y = d['x_' + split], d['y_' + split]
    res = []
    for z in (x, sae.decode(sae.encode(x) * keep), torch.zeros_like(x)):
        logit = F.linear(z, d['W'], d['b'])
        pred = logit.argmax(1)
        res.append((float(F.cross_entropy(logit, y)), float((pred == y).float().mean()), _bmac(pred, y)))
    (lo, ao, bo), (lr, ar, br), (lz, az, bz) = res
    return (lz - lr) / (lz - lo + 1e-8), (ar - az) / (ao - az + 1e-8), (br - bz) / (bo - bz + 1e-8)


def prune(sae, d, counts):
    """閾値は MIN_ACTIVE で固定 (公式のような引き上げはしない)。curve は図 6 用に全閾値の値を残す。"""
    t0 = MIN_ACTIVE - 1
    ths = sorted({t0} | {int(c) for c in counts.unique() if t0 <= int(c) < int(counts.max())})
    curve = []
    for t in ths:
        keep = (counts > t).float()
        if keep.sum() == 0:
            continue
        ce, acc, bmac = recovered(sae, d, 'val', keep)
        curve.append((t, int(keep.sum()), ce, acc, bmac))
    return t0, curve


def evaluate(sae, d):
    m = len(sae.b_enc)
    r, ones = {}, torch.ones(m, device=sae.b_enc.device)
    with torch.no_grad():
        for s in ('train', 'val', 'test'):
            x = d['x_' + s]
            h, xh = sae(x)
            r[f'recon_{s}'] = float(((x - xh) ** 2).mean())
            r[f'l0_{s}'] = float((h > 0).float().sum(1).mean())
            r[f'rec_ce_{s}'], r[f'rec_acc_{s}'], r[f'rec_bmac_{s}'] = recovered(sae, d, s, ones)
        h_tr = sae.encode(d['x_train'])
    counts = (h_tr > 0).sum(0)
    thr, curve = prune(sae, d, counts)
    keep = counts > thr
    r.update(n_dead=int((counts == 0).sum()), n_pruned=int(((counts > 0) & ~keep).sum()), n_kept=int(keep.sum()), prune_threshold=thr)
    for s in ('train', 'val', 'test'):
        r[f'rec_ce_{s}_kept'], r[f'rec_acc_{s}_kept'], r[f'rec_bmac_{s}_kept'] = recovered(sae, d, s, keep.float())
    return r, counts, keep, curve


# ──────────────────────────── 並列実行 ────────────────────────────────────────

_D = None


def _init(path, dev_str='cpu'):
    global _D
    torch.set_num_threads(1)
    _D = load_data(path, torch.device(dev_str))


def load_data(path, device='cpu'):
    z = np.load(path, allow_pickle=True)
    d = {k: torch.from_numpy(z[k]).to(device) for k in ('x_train', 'x_val', 'x_test', 'y_train', 'y_val', 'y_test', 'W', 'b')}
    for k in ('y_train', 'y_val', 'y_test'):
        d[k] = d[k].long()
    d['files_train'], d['labels_train'] = z['files_train'], z['y_train']
    return d


def run_one(cfg):
    m, lr, l1, seed, keep_model = cfg
    t = time.time()
    sae, best, best_epoch, last = train_sae(_D['x_train'], _D['x_val'], m, l1, lr, seed)
    r, counts, keep, curve = evaluate(sae, _D)
    row = dict(m=m, lr=lr, l1=l1, seed=seed, best_epoch=best_epoch, last_epoch=last, hit_max_epoch=int(last == EPOCHS),
               val_total_loss=best, **r, sec=time.time() - t)
    if not keep_model:
        return row
    return row, {k: v.detach().cpu().numpy() for k, v in sae.state_dict().items()}, counts.cpu().numpy(), keep.cpu().numpy(), curve


# ──────────────────────────── 特徴の取り出し ─────────────────────────────────────

def extract(args, path, device):
    sys.path.insert(0, BACKBONE)
    import train_resnet18 as base
    model = base.ResNet18Classifier()
    model.load_state_dict(torch.load(args.checkpoint, map_location='cpu', weights_only=True))
    model = model.to(device).eval()
    pin = device.type == 'cuda'
    out = {}
    for split in ('train', 'val'):
        ds = base.SoftPalateCancerDataset(args.data_root, split=split, transform=base.get_transform(False))
        loader = torch.utils.data.DataLoader(ds, batch_size=32, pin_memory=pin)
        with torch.no_grad():
            x = torch.cat([model.backbone(im.to(device, non_blocking=pin)).flatten(1).cpu() for im, _ in loader])
        out[split] = x.numpy(), np.array([int(s['cancer']) for s in ds.samples]), np.array([os.path.join(ds.img_dir, s['filename']) for s in ds.samples])
    x, y, f = out['train']
    tr, va = train_test_split(range(len(x)), test_size=int(round(len(x) * 0.1)), random_state=args.seed, stratify=y)
    head = [l for l in model.modules() if isinstance(l, torch.nn.Linear)][-1]
    np.savez(path, x_train=x[tr], y_train=y[tr], files_train=f[tr], x_val=x[va], y_val=y[va], files_val=f[va],
             x_test=out['val'][0], y_test=out['val'][1], files_test=out['val'][2],
             W=head.weight.detach().cpu().numpy(), b=head.bias.detach().cpu().numpy())
    del model
    if device.type == 'cuda':
        torch.cuda.empty_cache()


# ──────────────────────────── 選択と図 ────────────────────────────────────────

def select(runs, l0_max):
    rows = []
    for m, g in runs.groupby('m'):
        w = g[(g.l0_train <= min(l0_max, m / 2)) & (g.n_kept > 0)]
        rows.append((w if len(w) else g).sort_values('recon_val').iloc[0].to_dict() | {'in_l0_range': int(len(w) > 0)})
    return pd.DataFrame(rows).astype({'m': int, 'seed': int})


def figures(out, runs, sel, detail, d, args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 9})
    blue, orange, gray = '#257de0', '#f47230', '#8a8a8a'
    ms, pos = sel.m.tolist(), np.arange(len(sel))
    mean_only = float(((d['x_val'] - d['x_train'].mean(0)) ** 2).mean())

    fig, ax = plt.subplots(2, 2, figsize=(11, 7.5))
    a = ax[0, 0]
    a.plot(pos, sel.recon_train, 'o-', c=blue, label='SAE train (288)')
    a.plot(pos, sel.recon_val, 's-', c=orange, label='SAE val (32)')
    a.axhline(mean_only, ls='--', c=gray, lw=1, label='mean feature only (val)')
    a.set(title='L2 reconstruction loss', ylim=(0, None)); a.legend(frameon=False)
    a = ax[0, 1]
    a.plot(pos, sel.l0_train, 'o-', c=blue)
    a.set(title='Average L0 (train)', ylim=(0, None))
    a = ax[1, 0]
    a.plot(pos, sel.rec_ce_val, 's-', c=orange, label='recovered CE (val 32)')
    a.plot(pos, sel.rec_acc_val, '^--', c='#6a4ce2', label='recovered accuracy (val 32)')
    a.plot(pos, sel.rec_bmac_val, 'd:', c='#008a17', label='recovered BMAC (val 32)')
    a.axhline(1, ls='--', c=gray, lw=1); a.set(title='Recovered CE / accuracy / BMAC'); a.legend(frameon=False)
    a = ax[1, 1]
    share, bottom = sel[['n_kept', 'n_pruned', 'n_dead']].div(sel.m, axis=0) * 100, np.zeros(len(sel))
    for c, col, lab in zip(('#008a17', '#f2a600', '#c9c9c9'), share, ('kept', 'pruned (rarely active)', 'dead')):
        a.bar(pos, share[col], bottom=bottom, color=c, edgecolor='w', width=.75, label=lab); bottom += share[col].values
    for i, r in enumerate(sel.itertuples()):
        a.text(i, 102, str(int(r.n_kept)), ha='center')
    a.set(ylim=(0, 125)); a.set_title('Neurons [%] (number above bar = kept)'); a.legend(frameon=False, ncol=3, loc='upper center', fontsize=8)
    for a in ax.flat:
        a.set_xticks(pos, ms); a.set_xlabel('number of hidden neurons m'); a.grid(axis='y', alpha=.2)
    fig.tight_layout(); fig.savefig(os.path.join(out, 'fig_summary.png'), dpi=150); plt.close(fig)

    lrs = sorted(runs.lr.unique())
    palette = ['#9cc5f5', '#5a9fea', '#1f69c0', '#0d3566']
    colors = palette[-len(lrs):] if len(lrs) <= len(palette) else plt.cm.Blues(np.linspace(0.35, 0.95, len(lrs)))
    grid_rows = [
        ('recon_val',    'reconstruction loss (val)', lambda m: mean_only,              (0, mean_only * 1.35)),
        ('l0_train',     'L0 (train)',                lambda m: min(args.l0_max, m / 2), (0, None)),
        ('rec_ce_val',   'recovered CE (val)',        lambda m: 1.0,                    (-0.05, 1.2)),
        ('rec_acc_val',  'recovered acc (val)',       lambda m: 1.0,                    (-0.05, 1.2)),
        ('rec_bmac_val', 'recovered BMAC (val)',      lambda m: 1.0,                    (-0.05, 1.2)),
    ]
    fig, ax = plt.subplots(len(grid_rows), len(ms), figsize=(2.3 * len(ms) + 1, 11.5), sharex=True, squeeze=False)
    for j, m in enumerate(ms):
        s = sel.iloc[j]
        for lr, c in zip(lrs, colors):
            g = runs[(runs.m == m) & (runs.lr == lr)].sort_values('l1')
            for r_idx, (col, _, _, _) in enumerate(grid_rows):
                ax[r_idx, j].plot(g.l1, g[col], '.-', c=c, label=f'lr {lr:.0e}' if r_idx == 0 and j == 0 else None)
        for r_idx, (col, _, ref_fn, ylim) in enumerate(grid_rows):
            ax[r_idx, j].plot(s.l1, s[col], '*', c=orange, ms=13)
            ax[r_idx, j].axhline(ref_fn(m), ls='--', c=gray, lw=1)
            ax[r_idx, j].set_ylim(*ylim)
            ax[r_idx, j].grid(axis='y', alpha=.2)
        ax[0, j].set_title(f'm = {m}')
        ax[-1, j].set(xscale='log', xlabel='lambda')
    for r_idx, (_, ylabel, _, _) in enumerate(grid_rows):
        ax[r_idx, 0].set_ylabel(ylabel)
    ax[0, 0].legend(frameon=False, fontsize=7)
    fig.suptitle('star = selected (min recon within L0 limit), dashed = mean feature / L0 limit / 1.0 (100% recovered)', fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(out, 'fig_grid.png'), dpi=150); plt.close(fig)

    ncol = min(3, len(ms)); nrow = math.ceil(len(ms) / ncol)
    fd, axd = plt.subplots(nrow, ncol, figsize=(11, 2.7 * nrow), squeeze=False)
    fp, axp = plt.subplots(nrow, ncol, figsize=(11, 2.7 * nrow), squeeze=False)
    n_tr = len(d['x_train'])
    for a, b, m in zip(axd.flat, axp.flat, ms):
        _, counts, keep, curve = detail[m]
        groups = [counts[keep], counts[(counts > 0) & ~keep]]
        a.hist([np.log10(g / n_tr) for g in groups], bins=np.linspace(-2.6, 0, 27), stacked=True, color=['#008a17', '#f2a600'], label=['kept', 'pruned'])
        a.set_title(f'm = {m}  (dead {int((counts == 0).sum())})'); a.set(xlabel='log10(feature density)', ylabel='neurons', xlim=(-2.6, 0.05))
        t, k, ce, _, _ = zip(*curve) if curve else ((), (), (), (), ())
        b.plot(t, ce, '-', c=blue); b.axhline(1, ls='--', c=gray, lw=1)
        s = sel[sel.m == m].iloc[0]
        b.plot(s.prune_threshold, s.rec_ce_val_kept, '*', c=orange, ms=13)
        b.set_title(f'm = {m}  (kept {int(s.n_kept)})'); b.set(xlabel='pruning threshold [images]', ylabel='recovered CE (val)')
    axd.flat[0].legend(frameon=False)
    for f, axs, name in ((fd, axd, 'fig_density.png'), (fp, axp, 'fig_pruning.png')):
        for a in list(axs.flat)[len(ms):]:
            a.axis('off')
        f.tight_layout(); f.savefig(os.path.join(out, name), dpi=150); plt.close(f)

    from PIL import Image
    os.makedirs(os.path.join(out, 'top_images'), exist_ok=True)
    rng = np.random.default_rng(args.seed)
    for m in ms:
        state, counts, keep, _ = detail[m]
        ids = np.flatnonzero(keep)
        if not len(ids):
            continue
        ids = np.sort(rng.choice(ids, min(10, len(ids)), replace=False))
        sae = SAE(d['x_train'].shape[1], m); sae.load_state_dict({k: torch.from_numpy(v) for k, v in state.items()})
        with torch.no_grad():
            h = sae.encode(d['x_train']).numpy()
        fig, ax = plt.subplots(len(ids), 5, figsize=(9, 1.95 * len(ids)), squeeze=False)
        for i, j in enumerate(ids):
            for a, q in zip(ax[i], np.argsort(-h[:, j])[:5]):
                a.imshow(Image.open(d['files_train'][q]).convert('RGB').resize((224, 224)))
                a.set_title(f"{'cancer' if d['labels_train'][q] else 'normal'}  {h[q, j]:.2f}", fontsize=8); a.set_xticks([]); a.set_yticks([])
            ax[i, 0].set_ylabel(f'#{j}\n{counts[j]}/{n_tr} images', fontsize=8)
        fig.tight_layout(); fig.savefig(os.path.join(out, 'top_images', f'm{m}.png'), dpi=110); plt.close(fig)


# ──────────────────────────── Main ────────────────────────────────────────────

def _log_row(i, total, r, say):
    say(f"[{i}/{total}] m={r['m']} lr={r['lr']:.0e} λ={r['l1']:.0e} | epoch {r['best_epoch']}/{r['last_epoch']} | 再構成 学習 {r['recon_train']:.3f} "
        f"検証 {r['recon_val']:.3f} | L0 {r['l0_train']:.1f} | recCE {r['rec_ce_val']:.3f} recBMAC {r['rec_bmac_val']:.3f} | 残 {r['n_kept']} 除 {r['n_pruned']} 死 {r['n_dead']}")


def main():
    nums = lambda typ: (lambda s: [typ(v) for v in s.split(',')])
    p = argparse.ArgumentParser(description='M-CBM の SAE をモデル C に学習', formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--checkpoint', default=os.path.join(BACKBONE, 'train_resnet18_result_20261220_162922', 'best_model.pth'), help='モデル C')
    p.add_argument('--data_root', default=os.path.abspath(os.path.join(HERE, '..', '..', '..', 'dataset', 'ccbm_20251109_annotated')))
    p.add_argument('--m', type=nums(int), default=M_LIST)
    p.add_argument('--lr', type=nums(float), default=LR_LIST)
    p.add_argument('--l1', type=nums(float), default=L1_LIST)
    p.add_argument('--l0_max', type=float, default=20)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--gpu', type=str, default=None, help='使う GPU の番号 (CUDA_VISIBLE_DEVICES)')
    p.add_argument('--device', type=str, default=None, help='実行デバイス (未指定時は cuda が使えれば cuda、なければ cpu)')
    p.add_argument('--workers', type=int, default=None, help='並列プロセス数 (未指定時は cuda で 4、cpu で最大 8)')
    p.add_argument('--out', default=None)
    args = p.parse_args()

    if args.gpu is not None:
        os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    if args.device is None:
        args.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA が利用できません (--device cpu を指定するか GPU 環境で実行してください)')
    if args.workers is None:
        args.workers = 4 if device.type == 'cuda' else max(1, min(8, os.cpu_count() or 1))

    out = args.out or os.path.join(HERE, 'results', datetime.now().strftime('%Y%m%d_%H%M%S'))
    os.makedirs(out, exist_ok=False)
    with open(os.path.join(out, 'args.json'), 'w', encoding='utf-8') as f:
        json.dump({**vars(args), 'batch': BATCH, 'epochs': EPOCHS, 'patience': PATIENCE, 'min_active': MIN_ACTIVE}, f, indent=2, ensure_ascii=False)
    log = open(os.path.join(out, 'log.txt'), 'w', encoding='utf-8')

    def say(s):
        print(s, flush=True); log.write(s + '\n'); log.flush()

    gpu_info = f' ({torch.cuda.get_device_name(device)})' if device.type == 'cuda' else ''
    say(f'使用デバイス: {device}{gpu_info}')
    feat = os.path.join(out, 'features.npz')
    extract(args, feat, device)
    d = load_data(feat)
    say(f"SAE 学習 {len(d['x_train'])} / 検証 {len(d['x_val'])} / 評価 {len(d['x_test'])} 枚, {d['x_train'].shape[1]} 次元")
    grid = [(m, lr, l1, args.seed, False) for m in sorted(args.m, reverse=True) for lr in args.lr for l1 in args.l1]   # 重いものから
    say(f'{len(grid)} 設定 (m {args.m} × 学習率 {args.lr} × λ {args.l1}), workers {args.workers}')

    rows = []
    if args.workers <= 1:
        _init(feat, str(device))
        for i, cfg in enumerate(grid, 1):
            r = run_one(cfg)
            rows.append(r)
            _log_row(i, len(grid), r, say)
        runs = pd.DataFrame(rows).sort_values(['m', 'lr', 'l1']).reset_index(drop=True)
        runs.to_csv(os.path.join(out, 'runs.csv'), index=False)
        sel = select(runs, args.l0_max)
        sel.to_csv(os.path.join(out, 'selected.csv'), index=False)
        again = [run_one((int(s.m), s.lr, s.l1, args.seed, True)) for s in sel.itertuples()]
    else:
        with mp.get_context('spawn').Pool(args.workers, _init, (feat, str(device))) as pool:
            for i, r in enumerate(pool.imap_unordered(run_one, grid), 1):
                rows.append(r)
                _log_row(i, len(grid), r, say)
            runs = pd.DataFrame(rows).sort_values(['m', 'lr', 'l1']).reset_index(drop=True)
            runs.to_csv(os.path.join(out, 'runs.csv'), index=False)
            sel = select(runs, args.l0_max)
            sel.to_csv(os.path.join(out, 'selected.csv'), index=False)
            again = pool.map(run_one, [(int(s.m), s.lr, s.l1, args.seed, True) for s in sel.itertuples()], chunksize=1)   # 選んだ設定の重みを残す

    detail, neurons = {}, []
    for (r, state, counts, keep, curve), s in zip(again, sel.itertuples()):
        if abs(r['recon_val'] - s.recon_val) > 1e-5:
            say(f"注意: m={s.m} の学習し直しが一致しない ({s.recon_val:.6f} → {r['recon_val']:.6f})")
        detail[s.m] = state, counts, keep, curve
        torch.save({'state_dict': {k: torch.from_numpy(v) for k, v in state.items()}, 'm': s.m, 'lr': s.lr, 'l1': s.l1,
                    'kept_indices': np.flatnonzero(keep).tolist()}, os.path.join(out, f'sae_m{s.m}.pt'))
        neurons += [dict(m=s.m, neuron=j, n_active_train=int(c), density=c / len(d['x_train']), kept=int(k)) for j, (c, k) in enumerate(zip(counts, keep))]
    pd.DataFrame(neurons).to_csv(os.path.join(out, 'neurons.csv'), index=False)
    figures(out, runs, sel, detail, d, args)
    cols = ['m', 'lr', 'l1', 'best_epoch', 'recon_train', 'recon_val', 'l0_train',
            'rec_ce_val', 'rec_acc_val', 'rec_bmac_val', 'n_kept', 'n_pruned', 'n_dead',
            'rec_ce_val_kept', 'rec_acc_val_kept', 'rec_bmac_val_kept']
    say('\nm ごとに選んだ設定\n' + sel[cols].to_string(index=False, float_format=lambda v: f'{v:.4g}'))
    say(f'\n出力先: {out}')


if __name__ == '__main__':
    main()

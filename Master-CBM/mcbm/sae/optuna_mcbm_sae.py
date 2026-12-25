#!/usr/bin/env python3
"""
optuna_mcbm_sae.py - M-CBM 6指標を3段階で統合する多目的 Optuna 探索スクリプト

独自スコアの合成や任意のマジックナンバー（重み・経験的閾値）を使わず、以下の3段階で 6 指標すべてを役割分担して評価する:
  Stage 1 (ベースライン実行可能制約 / constraints_func):
    - ① L2再構成誤差 < 平均特徴のみを出力した場合の誤差 (mean_only_mse)
    - ④ 枝刈り後 復元CE > 0 (ゼロ特徴より交差エントロピーが改善)
    - ⑤ 枝刈り後 復元BMAC > 0 (ゼロ特徴より均衡正解率が改善)
    - 有効概念数 n_kept >= 2 (単一ニューロンへの縮退を防止)
  Stage 2 (2目的パレート最適化 + Kneedle 飽和点抽出 + ①・⑤照合):
    - 目的関数: ② 平均 l0_train を最小化 × ④ 枝刈り後 rec_ce_val_kept を最大化
      (③ の低頻度ノイズが多い設定は枝刈り後に ④ が低下するため自然に淘汰される)
    - パレート最適フロントの両端を結ぶ弦からの正規化距離 (y_norm - x_norm) が最大の点を
      Kneedle 法のエルボー点 (飽和点) として特定し、上位 K 件 (--top_k) を最終候補にする
    - fig_pareto.png の右パネルで ① recon_val と ⑤ rec_bmac_val_kept / rec_acc_val_kept を併記照合
  Stage 3 (視覚・定性検証 / ③・⑥):
    - 絞り込んだ上位 K 候補のみを再学習・保存し、fig_density.png (③)・fig_pruning.png・
      top_images/trial<id>_m<m>.png (⑥) を出力して人間が最終決定する

出力 <out>/ (既定: results_optuna/<日時>):
  study.db (Optuna SQLite, 再開可能)  features.npz  args.json  log.txt
  trials.csv (全完了試行)  pareto.csv (パレート最適解)  selected_candidates.csv (上位 K 候補)
  neurons.csv (上位 K 候補のニューロンごと)  sae_trial<id>_m<m>.pt
  fig_pareto.png  fig_density.png  fig_pruning.png  top_images/trial<id>_m<m>.png

Usage:
    CUDA_DEVICE_ORDER=PCI_BUS_ID python optuna_mcbm_sae.py --gpu 0 --n_trials 100
    # 7,161枚データセット等で動的枝刈り (公式準拠: recCE低下1%以内) を使う例:
    CUDA_DEVICE_ORDER=PCI_BUS_ID python optuna_mcbm_sae.py --gpu 0 --n_trials 100 --prune_ce_drop 0.01 \
        --data_root /path/to/dataset --checkpoint /path/to/best_model.pth
"""

import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
import sys
import json
import math
import time
import argparse
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import optuna
from optuna.trial import TrialState

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import mcbm_sae as base  # noqa: E402


# ──────────────────────────── 枝刈りと評価 ──────────────────────────────────────

def prune_adaptive(sae, d, counts, min_active, prune_ce_drop):
    """min_active 以上の閾値で枝刈り曲線を計算する。
    prune_ce_drop > 0 の場合は M-CBM 公式と同様に、検証 recCE の低下が許容値以内の最大閾値を選ぶ。
    """
    t0 = max(0, int(min_active) - 1)
    if counts.numel() == 0 or int(counts.max()) == 0:
        return t0, []
    ths = sorted({t0} | {int(c) for c in counts.unique() if t0 <= int(c) < int(counts.max())})
    curve = []
    for t in ths:
        keep = (counts > t).float()
        if keep.sum() == 0:
            continue
        ce, acc, bmac = base.recovered(sae, d, 'val', keep)
        curve.append((int(t), int(keep.sum()), float(ce), float(acc), float(bmac)))
    if not curve or prune_ce_drop <= 0.0:
        return t0, curve

    base_ce, _, _ = base.recovered(sae, d, 'val', torch.ones(len(counts), device=sae.b_enc.device))
    chosen = t0
    for t, _, ce, _, _ in curve:
        if (base_ce - ce) <= prune_ce_drop:
            chosen = t
    return chosen, curve


def evaluate_sae(sae, d, min_active, prune_ce_drop):
    m = len(sae.b_enc)
    r, ones = {}, torch.ones(m, device=sae.b_enc.device)
    with torch.no_grad():
        for s in ('train', 'val', 'test'):
            x = d['x_' + s]
            h, xh = sae(x)
            r[f'recon_{s}'] = float(((x - xh) ** 2).mean())
            r[f'l0_{s}'] = float((h > 0).float().sum(1).mean())
            ce, acc, bmac = base.recovered(sae, d, s, ones)
            r[f'rec_ce_{s}'] = float(ce)
            r[f'rec_acc_{s}'] = float(acc)
            r[f'rec_bmac_{s}'] = float(bmac)
        h_tr = sae.encode(d['x_train'])
    counts = (h_tr > 0).sum(0)
    thr, curve = prune_adaptive(sae, d, counts, min_active, prune_ce_drop)
    keep = counts > thr
    r['n_dead'] = int((counts == 0).sum())
    r['n_pruned'] = int(((counts > 0) & ~keep).sum())
    r['n_kept'] = int(keep.sum())
    r['prune_threshold'] = int(thr)
    for s in ('train', 'val', 'test'):
        ce, acc, bmac = base.recovered(sae, d, s, keep.float())
        r[f'rec_ce_{s}_kept'] = float(ce)
        r[f'rec_acc_{s}_kept'] = float(acc)
        r[f'rec_bmac_{s}_kept'] = float(bmac)
    return r, counts, keep, curve


def _constraints(trial):
    return trial.user_attrs['constraints']


def _build_sampler(seed):
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    try:
        return optuna.samplers.TPESampler(seed=seed, constraints_func=_constraints)
    except TypeError:
        return optuna.samplers.NSGAIISampler(seed=seed, constraints_func=_constraints)


# ──────────────────────────── パレート抽出・Kneedle ──────────────────────────────

def extract_pareto_and_knees(trials_df, top_k):
    """実行可能試行から (l0_train 最小化, rec_ce_val_kept 最大化) の2次元パレート解と
    Kneedle 法の弦距離 (y_norm - x_norm) による上位 K 候補を抽出する。
    """
    feas = trials_df[trials_df['feasible'] == 1].copy()
    used_fallback = False
    if len(feas) == 0:
        feas = trials_df.copy()
        used_fallback = True

    pareto_rows = []
    for _, r in feas.iterrows():
        dom = feas[
            (feas['l0_train'] <= r['l0_train'])
            & (feas['rec_ce_val_kept'] >= r['rec_ce_val_kept'])
            & ((feas['l0_train'] < r['l0_train']) | (feas['rec_ce_val_kept'] > r['rec_ce_val_kept']))
        ]
        if len(dom) == 0:
            pareto_rows.append(r)

    pareto = pd.DataFrame(pareto_rows).sort_values(['l0_train', 'rec_ce_val_kept'], ascending=[True, False]).reset_index(drop=True)
    if len(pareto) >= 3:
        x_min, x_max = float(pareto['l0_train'].min()), float(pareto['l0_train'].max())
        y_min, y_max = float(pareto['rec_ce_val_kept'].min()), float(pareto['rec_ce_val_kept'].max())
        if x_max > x_min and y_max > y_min:
            x_norm = (pareto['l0_train'] - x_min) / (x_max - x_min)
            y_norm = (pareto['rec_ce_val_kept'] - y_min) / (y_max - y_min)
            pareto['knee_distance'] = (y_norm - x_norm).astype(float)
        else:
            pareto['knee_distance'] = 0.0
    else:
        pareto['knee_distance'] = 0.0

    ranked = pareto.sort_values(['knee_distance', 'rec_ce_val_kept'], ascending=[False, False]).reset_index(drop=True)
    k = min(max(1, int(top_k)), len(ranked))
    top_trials = ranked.iloc[:k]['trial'].tolist()
    knee_trial = int(ranked.iloc[0]['trial']) if len(ranked) else -1

    pareto['is_selected'] = pareto['trial'].isin(top_trials).astype(int)
    pareto['is_knee'] = (pareto['trial'] == knee_trial).astype(int)
    selected = pareto[pareto['is_selected'] == 1].sort_values('l0_train').reset_index(drop=True)
    return pareto, selected, used_fallback


# ──────────────────────────── 可視化 ───────────────────────────────────────────

def plot_pareto(out, trials_df, pareto, selected, mean_only_mse):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 9})

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.2))

    # Left: All trials + Pareto frontier + Kneedle chord + Top-K stars
    infeas = trials_df[trials_df['feasible'] == 0]
    feas = trials_df[trials_df['feasible'] == 1]
    if len(infeas):
        ax1.scatter(infeas['l0_train'], infeas['rec_ce_val_kept'], c='#c7c7c7', marker='x', s=28, alpha=0.7, label='infeasible (Stage 1)')
    if len(feas):
        sc = ax1.scatter(feas['l0_train'], feas['rec_ce_val_kept'], c=feas['recon_val'], cmap='viridis_r',
                         s=36, alpha=0.85, edgecolors='none', label='feasible trials')
        cb = fig.colorbar(sc, ax=ax1, pad=0.02)
        cb.set_label('recon_val (L2 MSE)')

    if len(pareto):
        ax1.plot(pareto['l0_train'], pareto['rec_ce_val_kept'], '-o', c='#1f69c0', lw=1.6, ms=4.5, label='Pareto frontier', zorder=4)
        if len(pareto) >= 2:
            ax1.plot([pareto['l0_train'].iloc[0], pareto['l0_train'].iloc[-1]],
                     [pareto['rec_ce_val_kept'].iloc[0], pareto['rec_ce_val_kept'].iloc[-1]],
                     '--', c='#8a8a8a', lw=1.1, label='Kneedle baseline chord', zorder=3)

    for _, s in selected.iterrows():
        color = '#e63946' if int(s['is_knee']) == 1 else '#f47230'
        size = 220 if int(s['is_knee']) == 1 else 150
        ax1.scatter([s['l0_train']], [s['rec_ce_val_kept']], marker='*', s=size, c=color,
                    edgecolors='black', linewidths=0.6, zorder=6)
        tag = f"#{int(s['trial'])} m={int(s['m'])}" + (' (knee)' if int(s['is_knee']) == 1 else '')
        ax1.annotate(tag, (s['l0_train'], s['rec_ce_val_kept']), xytext=(6, -12 if int(s['is_knee']) == 0 else 8),
                     textcoords='offset points', fontsize=8, fontweight='bold' if int(s['is_knee']) == 1 else 'normal',
                     color=color)

    ax1.axhline(1.0, ls=':', c='#8a8a8a', lw=1.0)
    ax1.axhline(0.0, ls=':', c='#b0b0b0', lw=0.8)
    ax1.set(xlabel='Average L0 (train)', ylabel='Recovered CE (val, pruned)',
            title='Stage 2: Multi-objective Pareto Frontier (② vs ④)')
    ax1.grid(alpha=0.2)
    ax1.legend(frameon=False, fontsize=8, loc='lower right')

    # Right: Cross-check metrics ① (recon_val) & ⑤ (rec_bmac_val_kept / rec_acc_val_kept) on Pareto frontier
    if len(pareto):
        x = pareto['l0_train'].values
        l1_line = ax2.plot(x, pareto['recon_val'].values, 'o-', c='#257de0', lw=1.6, ms=4.5, label='① recon_val (left axis)')
        l2_line = ax2.axhline(mean_only_mse, ls='--', c='#257de0', lw=1.0, alpha=0.6, label=f'mean-only MSE ({mean_only_mse:.3f})')
        ax2.set_xlabel('Average L0 (train)')
        ax2.set_ylabel('① L2 reconstruction loss (val)', color='#257de0')
        ax2.tick_params(axis='y', labelcolor='#257de0')
        ax2.set_ylim(0, max(mean_only_mse * 1.15, float(pareto['recon_val'].max()) * 1.15))
        ax2.grid(axis='x', alpha=0.2)

        ax2r = ax2.twinx()
        ax2r.spines['top'].set_visible(False)
        l3_line = ax2r.plot(x, pareto['rec_bmac_val_kept'].values, 's--', c='#008a17', lw=1.4, ms=4, label='⑤ rec_bmac_val_kept (right)')
        l4_line = ax2r.plot(x, pareto['rec_acc_val_kept'].values, '^:', c='#6a4ce2', lw=1.2, ms=4, label='⑤ rec_acc_val_kept (right)')
        ax2r.axhline(1.0, ls=':', c='#008a17', lw=0.9, alpha=0.5)
        ax2r.ticklabel_format(useOffset=False, style='plain', axis='y')
        v_all = np.concatenate([pareto['rec_bmac_val_kept'].values, pareto['rec_acc_val_kept'].values])
        ax2r.set_ylim(min(0.0, float(v_all.min()) - 0.1), max(1.25, float(v_all.max()) + 0.1))
        ax2r.set_ylabel('⑤ Recovered BMAC / Acc (val, pruned)', color='#008a17')
        ax2r.tick_params(axis='y', labelcolor='#008a17')

        for _, s in selected.iterrows():
            ax2.axvline(s['l0_train'], ls='-.', c='#f47230' if int(s['is_knee']) == 0 else '#e63946', lw=0.9, alpha=0.7)

        lines = l1_line + [l2_line] + l3_line + l4_line
        labels = [ln.get_label() for ln in lines]
        ax2.legend(lines, labels, frameon=False, fontsize=7.5, loc='best')

    ax2.set_title('Pareto Cross-check: ① L2 loss & ⑤ BMAC / Acc')
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'fig_pareto.png'), dpi=150)
    plt.close(fig)


def plot_candidates_stage3(out, selected, details, d_cpu, seed):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image
    plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 9})

    k = len(selected)
    if k == 0:
        return
    ncol = min(3, k)
    nrow = math.ceil(k / ncol)
    n_tr = len(d_cpu['x_train'])
    fd, axd = plt.subplots(nrow, ncol, figsize=(4.0 * ncol, 3.0 * nrow), squeeze=False)
    fp, axp = plt.subplots(nrow, ncol, figsize=(4.0 * ncol, 3.0 * nrow), squeeze=False)

    for a, b, (_, s) in zip(axd.flat, axp.flat, selected.iterrows()):
        tid = int(s['trial'])
        m = int(s['m'])
        _, counts, keep, curve = details[tid]
        groups = [counts[keep], counts[(counts > 0) & ~keep]]
        log_groups = [np.log10(g / n_tr) for g in groups]
        a.hist(log_groups, bins=np.linspace(-3.0, 0.0, 31), stacked=True, color=['#008a17', '#f2a600'], label=['kept', 'pruned'])
        knee_tag = ' [knee]' if int(s['is_knee']) == 1 else ''
        a.set_title(f'Trial #{tid}{knee_tag} | m={m} (dead {int((counts == 0).sum())})')
        a.set(xlabel='log10(feature density)', ylabel='neurons', xlim=(-3.0, 0.05))
        t, _, ce, _, _ = zip(*curve) if curve else ((), (), (), (), ())
        if t:
            b.plot(t, ce, '-', c='#257de0')
        b.axhline(1.0, ls='--', c='#8a8a8a', lw=1.0)
        b.plot(s['prune_threshold'], s['rec_ce_val_kept'], '*', c='#f47230', ms=13)
        b.set_title(f'Trial #{tid}{knee_tag} | kept {int(s["n_kept"])} / thr {int(s["prune_threshold"])}')
        b.set(xlabel='pruning threshold [images]', ylabel='recovered CE (val)')

    axd.flat[0].legend(frameon=False)
    for f, axs, name in ((fd, axd, 'fig_density.png'), (fp, axp, 'fig_pruning.png')):
        for a in list(axs.flat)[k:]:
            a.axis('off')
        f.tight_layout()
        f.savefig(os.path.join(out, name), dpi=150)
        plt.close(f)

    os.makedirs(os.path.join(out, 'top_images'), exist_ok=True)
    rng = np.random.default_rng(seed)
    for _, s in selected.iterrows():
        tid = int(s['trial'])
        m = int(s['m'])
        state, counts, keep, _ = details[tid]
        ids = np.flatnonzero(keep)
        if not len(ids):
            continue
        ids = np.sort(rng.choice(ids, min(10, len(ids)), replace=False))
        sae = base.SAE(d_cpu['x_train'].shape[1], m)
        sae.load_state_dict({key: torch.from_numpy(val) for key, val in state.items()})
        with torch.no_grad():
            h = sae.encode(d_cpu['x_train']).numpy()
        fig, ax = plt.subplots(len(ids), 5, figsize=(9, 1.95 * len(ids)), squeeze=False)
        for i, j in enumerate(ids):
            for a, q in zip(ax[i], np.argsort(-h[:, j])[:5]):
                a.imshow(Image.open(d_cpu['files_train'][q]).convert('RGB').resize((224, 224)))
                a.set_title(f"{'cancer' if d_cpu['labels_train'][q] else 'normal'}  {h[q, j]:.2f}", fontsize=8)
                a.set_xticks([])
                a.set_yticks([])
            ax[i, 0].set_ylabel(f'#{j}\n{counts[j]}/{n_tr} images', fontsize=8)
        fig.suptitle(f"Trial #{tid} | m={m} lr={s['lr']:.2e} lambda={s['l1']:.2e} | L0={s['l0_train']:.1f} recCE={s['rec_ce_val_kept']:.3f}", fontsize=10)
        fig.tight_layout()
        fig.savefig(os.path.join(out, 'top_images', f'trial{tid}_m{m}.png'), dpi=110)
        plt.close(fig)


# ──────────────────────────── Main ────────────────────────────────────────────

def main():
    nums = lambda typ: (lambda s: [typ(v) for v in s.split(',')])
    p = argparse.ArgumentParser(description='M-CBM SAE 多目的 Optuna 探索 (6指標・3段階統合)', formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--checkpoint', default=os.path.join(base.BACKBONE, 'train_resnet18_result_20261220_162922', 'best_model.pth'), help='バックボーン重み')
    p.add_argument('--data_root', default=os.path.abspath(os.path.join(HERE, '..', '..', '..', 'dataset', 'ccbm_20251109_annotated')))
    p.add_argument('--features', default=None, help='既存の features.npz (指定時は特徴抽出をスキップ)')
    p.add_argument('--n_trials', type=int, default=100, help='目標の総完了試行数 (再開時は不足分のみ実行)')
    p.add_argument('--m', type=nums(int), default=None, help='探索する隠れ次元リスト (未指定時は訓練枚数から自動設定)')
    p.add_argument('--lr_min', type=float, default=1e-4)
    p.add_argument('--lr_max', type=float, default=3e-3)
    p.add_argument('--l1_min', type=float, default=1e-4)
    p.add_argument('--l1_max', type=float, default=1e-2)
    p.add_argument('--min_active', type=int, default=None, help='枝刈り最小発火枚数 (未指定時は訓練1000枚未満で10、以上で25)')
    p.add_argument('--prune_ce_drop', type=float, default=0.0, help='0より大なら公式準拠の動的枝刈り (例: 0.01)')
    p.add_argument('--top_k', type=int, default=3, help='Stage 3 で保存・可視化する上位パレート候補数')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--gpu', type=str, default=None, help='使う GPU の番号 (CUDA_VISIBLE_DEVICES)')
    p.add_argument('--device', type=str, default=None, help='実行デバイス (未指定時は cuda が使えれば cuda、なければ cpu)')
    p.add_argument('--out', default=None)
    args = p.parse_args()

    if args.gpu is not None:
        os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    if args.device is None:
        args.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA が利用できません (--device cpu を指定するか GPU 環境で実行してください)')

    out = args.out or os.path.join(HERE, 'results_optuna', datetime.now().strftime('%Y%m%d_%H%M%S'))
    os.makedirs(out, exist_ok=True)
    log = open(os.path.join(out, 'log.txt'), 'a', encoding='utf-8')

    def say(s):
        print(s, flush=True)
        log.write(s + '\n')
        log.flush()

    gpu_info = f' ({torch.cuda.get_device_name(device)})' if device.type == 'cuda' else ''
    say(f'=== Optuna 多目的探索開始 | デバイス: {device}{gpu_info} ===')

    feat_path = args.features or os.path.join(out, 'features.npz')
    if os.path.isfile(feat_path):
        say(f'特徴量キャッシュを再利用: {feat_path}')
    else:
        say(f'特徴量を抽出して保存: {feat_path}')
        base.extract(args, feat_path, device)

    d_cpu = base.load_data(feat_path, device='cpu')
    d_dev = base.load_data(feat_path, device=device)
    n_train = len(d_cpu['x_train'])
    n_dim = int(d_cpu['x_train'].shape[1])

    if args.m is None:
        args.m = [32, 64, 128, 256, 384, 512, 768, 1024] if n_train < 1000 else [128, 256, 384, 512, 768, 1024, 1536, 2048]
    if args.min_active is None:
        args.min_active = 10 if n_train < 1000 else 25

    mean_only_mse = float(((d_cpu['x_val'] - d_cpu['x_train'].mean(0)) ** 2).mean())
    say(f"データ: 訓練 {n_train} / 検証 {len(d_cpu['x_val'])} / 評価 {len(d_cpu['x_test'])} 枚, {n_dim} 次元")
    say(f'平均特徴のみ L2 誤差 (val ベースライン): {mean_only_mse:.4f}')
    say(f'探索空間: m={args.m}, lr=[{args.lr_min:.1e}, {args.lr_max:.1e}], λ=[{args.l1_min:.1e}, {args.l1_max:.1e}]')
    say(f'枝刈り: min_active={args.min_active}, prune_ce_drop={args.prune_ce_drop}')

    with open(os.path.join(out, 'args.json'), 'w', encoding='utf-8') as f:
        json.dump({**vars(args), 'batch': base.BATCH, 'epochs': base.EPOCHS, 'patience': base.PATIENCE,
                   'mean_only_mse': float(mean_only_mse)}, f, indent=2, ensure_ascii=False)

    storage_url = f"sqlite:///{os.path.join(out, 'study.db')}"
    study = optuna.create_study(
        study_name='mcbm_sae_mo',
        storage=storage_url,
        load_if_exists=True,
        directions=['minimize', 'maximize'],
        sampler=_build_sampler(args.seed),
    )

    def objective(trial):
        t0 = time.time()
        m = int(trial.suggest_categorical('m', args.m))
        lr = float(trial.suggest_float('lr', args.lr_min, args.lr_max, log=True))
        l1 = float(trial.suggest_float('l1', args.l1_min, args.l1_max, log=True))
        sae, best_loss, best_epoch, last_epoch = base.train_sae(d_dev['x_train'], d_dev['x_val'], m, l1, lr, args.seed)
        r, _, _, _ = evaluate_sae(sae, d_dev, args.min_active, args.prune_ce_drop)

        c1 = float(r['recon_val'] - mean_only_mse + 1e-6)
        c2 = float(1e-6 - r['rec_ce_val_kept'])
        c3 = float(1e-6 - r['rec_bmac_val_kept'])
        c4 = float(2 - r['n_kept'])
        constraints = [c1, c2, c3, c4]
        feas = int(all(c <= 0.0 for c in constraints))

        trial.set_user_attr('constraints', [float(c) for c in constraints])
        trial.set_user_attr('feasible', int(feas))
        trial.set_user_attr('best_epoch', int(best_epoch))
        trial.set_user_attr('last_epoch', int(last_epoch))
        trial.set_user_attr('hit_max_epoch', int(last_epoch == base.EPOCHS))
        trial.set_user_attr('val_total_loss', float(best_loss))
        trial.set_user_attr('sec', float(time.time() - t0))
        for k, v in r.items():
            trial.set_user_attr(k, int(v) if isinstance(v, (int, np.integer)) else float(v))

        tag = 'OK' if feas else 'NG'
        say(f"[Trial {trial.number}] ({tag}) m={m} lr={lr:.2e} λ={l1:.2e} | ep {best_epoch}/{last_epoch} | "
            f"recon {r['recon_val']:.3f} | L0 {r['l0_train']:.1f} | recCE_k {r['rec_ce_val_kept']:.3f} "
            f"recBMAC_k {r['rec_bmac_val_kept']:.3f} | 残 {r['n_kept']} 除 {r['n_pruned']} 死 {r['n_dead']}")
        return float(r['l0_train']), float(r['rec_ce_val_kept'])

    done = len([t for t in study.trials if t.state == TrialState.COMPLETE])
    remaining = max(0, int(args.n_trials) - done)
    say(f'完了済み試行: {done} / 目標: {args.n_trials} -> 追加実行: {remaining}')
    if remaining > 0:
        study.optimize(objective, n_trials=remaining)

    rows = []
    for t in study.trials:
        if t.state != TrialState.COMPLETE:
            continue
        row = {
            'trial': int(t.number),
            'm': int(t.params['m']),
            'lr': float(t.params['lr']),
            'l1': float(t.params['l1']),
            'seed': int(args.seed),
        }
        for k, v in t.user_attrs.items():
            if k != 'constraints':
                row[k] = v
        rows.append(row)

    if not rows:
        raise RuntimeError('完了した試行がありません')

    trials_df = pd.DataFrame(rows).sort_values('trial').reset_index(drop=True)
    trials_df.to_csv(os.path.join(out, 'trials.csv'), index=False)

    pareto, selected, used_fallback = extract_pareto_and_knees(trials_df, args.top_k)
    if used_fallback:
        say('警告: Stage 1 実行可能制約を満たす試行が0件だったため、全完了試行からパレート解を抽出しました')
    pareto.to_csv(os.path.join(out, 'pareto.csv'), index=False)
    selected.to_csv(os.path.join(out, 'selected_candidates.csv'), index=False)

    plot_pareto(out, trials_df, pareto, selected, mean_only_mse)

    # Stage 3: 上位 K 候補を再学習して重み・ヒストグラム・Top画像を保存
    details, neurons = {}, []
    for _, s in selected.iterrows():
        tid, m, lr, l1 = int(s['trial']), int(s['m']), float(s['lr']), float(s['l1'])
        sae, _, _, _ = base.train_sae(d_dev['x_train'], d_dev['x_val'], m, l1, lr, args.seed)
        r, counts, keep, curve = evaluate_sae(sae, d_dev, args.min_active, args.prune_ce_drop)
        if abs(r['recon_val'] - float(s['recon_val'])) > 1e-5:
            say(f"注意: Trial #{tid} (m={m}) の再学習が一致しない ({s['recon_val']:.6f} -> {r['recon_val']:.6f})")
        state_np = {k: v.detach().cpu().numpy() for k, v in sae.state_dict().items()}
        counts_np, keep_np = counts.cpu().numpy(), keep.cpu().numpy()
        details[tid] = (state_np, counts_np, keep_np, curve)
        torch.save({
            'state_dict': {k: torch.from_numpy(v) for k, v in state_np.items()},
            'trial': tid, 'm': m, 'lr': lr, 'l1': l1,
            'kept_indices': np.flatnonzero(keep_np).tolist(),
        }, os.path.join(out, f'sae_trial{tid}_m{m}.pt'))
        neurons += [
            dict(trial=tid, m=m, neuron=j, n_active_train=int(c), density=float(c) / n_train, kept=int(k))
            for j, (c, k) in enumerate(zip(counts_np, keep_np))
        ]

    pd.DataFrame(neurons).to_csv(os.path.join(out, 'neurons.csv'), index=False)
    plot_candidates_stage3(out, selected, details, d_cpu, args.seed)

    cols = ['trial', 'is_knee', 'm', 'lr', 'l1', 'recon_val', 'l0_train', 'rec_ce_val_kept',
            'rec_bmac_val_kept', 'n_kept', 'n_pruned', 'n_dead', 'knee_distance']
    say(f'\n実行可能試行数: {int(trials_df["feasible"].sum())}/{len(trials_df)} | パレート解数: {len(pareto)}')
    say('Stage 3 目視確認候補 (Top-K Kneedle)\n' + selected[cols].to_string(index=False, float_format=lambda v: f'{v:.4g}'))
    say(f'\n出力先: {out}')
    log.close()


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Replot saved observations for DQN, DDQN and GAT-DDQN only.

Run from any directory: python runs/plot_three_algorithm_comparison.py
No training, uncertainty ribbons, pale background traces or invented data.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, ScalarFormatter
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
STYLES = {
    'DQN': dict(color='#1f77b4', marker='o', linestyle='-'),
    'DDQN': dict(color='#2ca02c', marker='s', linestyle='--'),
    'GAT-DDQN': dict(color='#d62728', marker='^', linestyle='-.'),
}
PREFIXES = {'DQN': 'dqn', 'DDQN': 'ddqn', 'GAT-DDQN': 'gat_ddqn'}
TRAIN_FILES = {
    'DQN': 'DQN_20261130_002434.csv',
    'DDQN': 'DDQN_20261130_021438.csv',
    'GAT-DDQN': 'GAT+DDQN_20261130_042549.csv',
}
# title, ordinate, filename; source units are retained (congestion is already %).
TRAIN_METRICS = {
    'Avg_Delivery_Time': ('训练阶段：平均交付时间', '平均交付时间（时间步）', 'avg_delivery_time'),
    'Max_Queue_Length': ('训练阶段：最长队列长度', '最长队列长度（数据包）', 'max_queue_length'),
    'Avg_Queue_Length': ('训练阶段：平均队列长度', '平均队列长度（数据包）', 'avg_queue_length'),
    'Node_Congestion_Rate': ('训练阶段：节点拥塞率', '节点拥塞率（%）', 'node_congestion'),
    'Rejection_Rate': ('训练阶段：拒绝率', '拒绝率', 'rejection_rate'),
    'Total_Reward': ('训练阶段：回合累计奖励', '回合累计奖励', 'total_reward'),
    'Avg_Reward': ('训练阶段：平均转发奖励', '平均转发奖励', 'avg_reward'),
    'Delivery_Rate': ('训练阶段：交付率', '交付率', 'delivery_rate'),
    'Reward_Diff': ('训练阶段：固定状态模型输出变化', '模型输出相对变化', 'output_change'),
}
TEST_METRICS = {
    'avg_deliv': ('测试阶段：平均交付时间', '平均交付时间（时间步）', 'avg_delivery_time'),
    'maxNumPkts': ('测试阶段：最长队列长度', '最长队列长度（数据包）', 'max_queue_length'),
    'avg_q_len': ('测试阶段：平均队列长度', '平均队列长度（数据包）', 'avg_queue_length'),
    'decision_time': ('测试阶段：平均决策时间', '平均决策时间（毫秒）', 'decision_time'),
    # These two are produced only if genuine raw arrays are supplied.
    'avg_perc_at_capacity': ('测试阶段：节点拥塞率', '节点拥塞率（%）', 'node_congestion'),
    'rejection_rate': ('测试阶段：拒绝率', '拒绝率', 'rejection_rate'),
}


def configure_style():
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Microsoft YaHei', 'SimHei', 'DejaVu Sans'],
        'axes.unicode_minus': False, 'font.size': 11,
        'axes.labelsize': 12, 'xtick.labelsize': 10, 'ytick.labelsize': 10,
        'pdf.fonttype': 42, 'svg.fonttype': 'none',
        'axes.spines.top': False, 'axes.spines.right': False,
        'savefig.dpi': 300,
    })


def validated_frame(path):
    frame = pd.read_csv(path)
    if frame.empty or not frame['Episode'].is_monotonic_increasing or frame['Episode'].duplicated().any():
        raise ValueError(f'Empty data or invalid episode ordering: {path}')
    frame = frame.apply(pd.to_numeric, errors='raise')
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError(f'Non-finite source observations: {path}')
    return frame


def draw(series, title, ylabel, xlabel, stem, output, *, note, delta=False, scale='linear'):
    """Every plot has one axis and exactly three opaque method traces."""
    fig = plt.figure(figsize=(7.4, 4.9))
    ax = fig.add_axes((0.16, 0.17, 0.80, 0.62))
    handles = []
    for name, (x, y) in series.items():
        if scale == 'log' and np.any(np.asarray(y) <= 0):
            raise ValueError('Log scale requires strictly positive observations; use linear.')
        line, = ax.plot(x, y, label=name, **STYLES[name], linewidth=1.9,
                       markersize=5, markevery=max(1, len(x) // 12), alpha=1.0)
        handles.append(line)
    ax.set(xlabel=xlabel, ylabel=ylabel, yscale=scale)
    if xlabel.startswith('网络负载'):
        ax.set_xticks(next(iter(series.values()))[0])
    else:
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    if scale == 'linear':
        formatter = ScalarFormatter(useOffset=False)
        formatter.set_powerlimits((-4, 6))
        ax.yaxis.set_major_formatter(formatter)
    ax.grid(axis='y', color='#d9d9d9', linewidth=0.6)
    ax.set_axisbelow(True)
    ax.margins(x=0.035, y=0.10)
    fig.suptitle(title + ('（对数纵轴）' if scale == 'log' else ''), y=0.97, fontsize=14)
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.56, 0.91),
               ncol=3, frameon=False, fontsize=11)
    fig.text(0.16, 0.025, note, fontsize=9, va='bottom')
    # Source-data export contains the exact ordinate used in each trace.
    rows = [dict(algorithm=name, x=float(xi), y=float(yi))
            for name, (x, y) in series.items() for xi, yi in zip(x, y)]
    pd.DataFrame(rows).to_csv(output / f'{stem}.csv', index=False, encoding='utf-8-sig')
    assert len(ax.lines) == 3 and not ax.collections
    fig.savefig(output / f'{stem}.png', dpi=300, facecolor='white')
    fig.savefig(output / f'{stem}.pdf', facecolor='white')
    fig.savefig(output / f'{stem}.svg', facecolor='white')
    geometry = {'axes_count': 1, 'alignment': 'not applicable: single panel',
                'scale': scale, 'delta_vs_DQN': delta, 'y_limits': list(ax.get_ylim()),
                'algorithms': list(series), 'uncertainty': 'omitted at user request'}
    plt.close(fig)
    return geometry


def differences(series):
    """Subtract the DQN ordinate at identical x; no offset or scaling by method."""
    ref_x, ref_y = series['DQN']
    result = {}
    for name, (x, y) in series.items():
        if not np.array_equal(x, ref_x):
            raise ValueError('Difference plot requires identical episode/load coordinates.')
        result[name] = (x, np.asarray(y) - ref_y)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'runs/three_algorithm_comparison')
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'plots/comparison')
    parser.add_argument('--timestamp', default='20261130_002434')
    parser.add_argument('--loads', nargs='+', type=int, default=[500, 1000, 1500, 2000, 2500])
    parser.add_argument('--trials', type=int, default=3)
    parser.add_argument('--smooth-window', type=int, default=1,
                        help='Centered rolling mean for training only; 1 retains raw observations.')
    parser.add_argument('--detail-scale', choices=['linear', 'log'], default='linear',
                        help='Optional log ordinate on absolute congestion/maximum-queue plots only.')
    args = parser.parse_args()
    if args.trials < 1 or args.smooth_window < 1 or np.any(np.diff(args.loads) <= 0):
        parser.error('Positive trials/window and strictly increasing loads required.')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    configure_style()
    manifest = {'figures': {}, 'inputs': {}, 'missing_test_metrics': [],
                'loads': args.loads, 'trials_per_load': args.trials,
                'training_smooth_window': args.smooth_window,
                'exclusions': 'PPO excluded at user request; all rows retained in the three selected CSVs.',
                'contract': 'Descriptive comparison of saved runs; no significance or superiority claim.',
                'training_files': TRAIN_FILES}

    def record(path):
        manifest['inputs'][str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)] = {
            'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}

    frames = {}
    for name, filename in TRAIN_FILES.items():
        path = ROOT / filename
        frames[name] = validated_frame(path)
        record(path)
    for metric, (title, ylabel, suffix) in TRAIN_METRICS.items():
        series = {name: (df['Episode'].to_numpy(),
                        df[metric].rolling(args.smooth_window, center=True, min_periods=1).mean().to_numpy())
                  for name, df in frames.items()}
        note = ('逐回合原始记录；未平滑。' if args.smooth_window == 1 else
                f'居中移动平均，窗口 {args.smooth_window} 回合；端点使用可用样本。') + '无误差带。'
        detail = metric in ('Node_Congestion_Rate', 'Max_Queue_Length')
        stem = f'train_{suffix}'
        manifest['figures'][stem] = draw(series, title, ylabel, '训练轮次（Episode）', stem,
            output, note=note, scale=args.detail_scale if detail else 'linear')
        if detail:
            stem += '_difference_vs_dqn'
            unit = '百分点' if metric == 'Node_Congestion_Rate' else '数据包'
            manifest['figures'][stem] = draw(differences(series), title + '：相对 DQN 的差值',
                f'本算法 − DQN（{unit}）', '训练轮次（Episode）', stem, output,
                note='同一回合本算法减 DQN；负值表示更低。' +
                     ('未平滑。' if args.smooth_window == 1 else f'{args.smooth_window} 回合移动平均。'), delta=True)

    for metric, (title, ylabel, suffix) in TEST_METRICS.items():
        paths = {name: args.data_dir.resolve() / f'{prefix}_test_{metric}_{args.timestamp}.npy'
                 for name, prefix in PREFIXES.items()}
        if not all(path.exists() for path in paths.values()):
            manifest['missing_test_metrics'].append(metric)
            continue
        series = {}
        for name, path in paths.items():
            raw = np.load(path, allow_pickle=False)
            if raw.ndim != 1 or raw.size != len(args.loads) * args.trials or not np.isfinite(raw).all():
                raise ValueError(f'Invalid test array shape/values: {path}')
            record(path)
            series[name] = (np.asarray(args.loads), raw.reshape(len(args.loads), args.trials).mean(axis=1))
        stem = f'test_{suffix}'
        detail = metric in ('maxNumPkts', 'avg_perc_at_capacity')
        note = f'每档负载 {args.trials} 次测试的算术平均；无平滑、无误差带。'
        manifest['figures'][stem] = draw(series, title, ylabel, '网络负载（数据包）', stem,
            output, note=note, scale=args.detail_scale if detail else 'linear')
        if detail:
            stem += '_difference_vs_dqn'
            unit = '百分点' if metric == 'avg_perc_at_capacity' else '数据包'
            manifest['figures'][stem] = draw(differences(series), title + '：相对 DQN 的差值',
                f'本算法 − DQN（{unit}）', '网络负载（数据包）', stem, output,
                note=f'负值表示低于 DQN；各负载 {args.trials} 次测试的均值之差。', delta=True)

    (output / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    (output / 'README.txt').write_text(
        'DQN / DDQN / GAT-DDQN 三算法对比\n'
        '所有图片均为不透明折线，不含 PPO、淡色原始曲线或误差带。\n'
        'PNG 为 300 dpi，PDF/SVG 保留矢量文字；每张图片旁 CSV 保存实际绘制数值。\n'
        'train_* 为训练回合，test_* 为不同网络负载的测试，两者不能互相替代。\n'
        '最长队列测试图：各次测试的最大队列长度再按负载取算术平均。\n'
        'difference_vs_dqn：同一横坐标下本算法减 DQN；负值为更低，未人为拉开或归一化。\n'
        '训练回合并非独立随机种子重复实验；差值只作描述，不能证明统计显著性。\n'
        '默认线性纵轴自动覆盖完整数据范围；不强制从零起。坐标单位保持源数据定义。\n'
        '可用 --detail-scale log 输出对数版；建议另指定 --output，保留线性版。\n'
        '对数轴主要展开低值，并不能保证相近曲线分离；相对差值图更便于读出小差距。\n'
        '未保存的测试指标：' + ', '.join(manifest['missing_test_metrics']) + '\n'
        '缺少原始测试数据时不从 PNG 反推，也不以训练值冒充测试值。\n'
        '复现命令（项目目录）：python runs/plot_three_algorithm_comparison.py\n', encoding='utf-8')
    print(f'Generated {len(manifest["figures"])} PNG/PDF figure pairs in {output}')
    print('Unavailable raw test metrics:', ', '.join(manifest['missing_test_metrics']))


if __name__ == '__main__':
    main()

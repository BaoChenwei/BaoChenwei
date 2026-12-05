"""Summarize the retained DQN / DDQN / GAT-DDQN results only."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
NAMES = ['DQN', 'DDQN', 'GAT-DDQN']
METRICS = ['Avg_Delivery_Time', 'Congestion_Percent', 'Avg_Queue_Length',
           'Rejections_Per_Packet', 'Throughput_Packets_Per_Step', 'Delivery_Rate']


def main():
    tests = pd.concat([pd.read_csv(p) for p in HERE.glob('*_seed*/test.csv')], ignore_index=True)
    train = pd.concat([pd.read_csv(p) for p in HERE.glob('*_seed*/train.csv')], ignore_index=True)
    assert set(tests.Algorithm) == set(NAMES) and set(train.Variant) == set(NAMES)
    assert len(tests) == 81 and len(train) == 135
    tests.to_csv(HERE/'all_test_trials.csv', index=False, encoding='utf-8-sig')
    train.to_csv(HERE/'all_training_episodes.csv', index=False, encoding='utf-8-sig')
    means = tests.groupby(['Algorithm', 'Seed', 'Network_Load'])[METRICS].mean().reset_index()
    means.to_csv(HERE/'per_seed_load_means.csv', index=False, encoding='utf-8-sig')
    means.groupby(['Algorithm', 'Network_Load'])[METRICS].agg(['mean', 'std']).to_csv(HERE/'summary_by_load.csv', encoding='utf-8-sig')
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    colors = ['blue', 'green', 'red']
    labels = ['端到端时延（时间步）', '节点拥塞率（%）', '平均队列长度（包）',
              '拒绝次数 / 初始包数', '吞吐量（包 / 时间步）', '交付率']
    for metric, ylabel in zip(METRICS, labels):
        fig, ax = plt.subplots(figsize=(12, 7))
        for name, color in zip(NAMES, colors):
            data = means[means.Algorithm == name].groupby('Network_Load')[metric].agg(['mean', 'std'])
            x, y, sd = data.index.to_numpy(), data['mean'].to_numpy(), data['std'].to_numpy()
            ax.plot(x, y, marker='o', color=color, label=name)
            ax.fill_between(x, y-sd, y+sd, color=color, alpha=.12)
        ax.set(xlabel='初始数据包数量', ylabel=ylabel, title=f'三种方法对比：{ylabel}')
        ax.grid(alpha=.3); ax.legend(); fig.tight_layout()
        fig.savefig(HERE/f'comparison_{metric}.png', dpi=300); plt.close(fig)
    fig, ax = plt.subplots(figsize=(12, 7))
    for name, color in zip(NAMES, colors):
        data = train[train.Variant == name].groupby('Episode').total_reward.agg(['mean', 'std'])
        ax.plot(data.index, data['mean'], color=color, marker='o', label=name)
        ax.fill_between(data.index, data['mean']-data['std'], data['mean']+data['std'], color=color, alpha=.12)
    ax.set(xlabel='Episode', ylabel='回合累计环境奖励', title='三种方法：回合累计奖励')
    ax.grid(alpha=.3); ax.legend(); fig.tight_layout()
    fig.savefig(HERE/'comparison_train_reward.png', dpi=300); plt.close(fig)
    lines = ['# 保留的三种方法', '', '15轮×40步，12节点，3个训练种子11/29/47，每档负载3次相同场景测试。GAT-DDQN固定一跳、无自环、无额外分支，保留动态队列、链路时延与历史图回放。', '',
             '数据和权重来自此前实验选中的方法，未改动数值。清理后正式网络加载这三个种子的保留权重，Q值与清理前逐项相同，见selection_equivalence.json。图片阴影为训练种子之间的样本标准差。']
    for load in [24, 60, 96]:
        lines += ['', f'## {load}包负载', '', '|方法|时延↓|拥塞率↓|队列↓|拒绝次数/包↓|吞吐量↑|交付率↑|', '|---|---|---|---|---|---|---|']
        for name in NAMES:
            row = means[(means.Algorithm == name) & (means.Network_Load == load)][METRICS].mean()
            lines.append(f'|{name}|{row.iloc[0]:.3f}|{row.iloc[1]:.2f}%|{row.iloc[2]:.3f}|{row.iloc[3]:.3f}|{row.iloc[4]:.3f}|{row.iloc[5]*100:.2f}%|')
    lines += ['', '时延仅统计已交付包；吞吐量单位为包/步。固定40步窗口内全部交付时吞吐量达到负载/40的上限。拒绝次数/包可包含重复尝试，能大于1。12节点权重不适用于66/144节点。']
    (HERE/'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
    print('Retained three-method report and seven figures generated.')


if __name__ == '__main__':
    main()

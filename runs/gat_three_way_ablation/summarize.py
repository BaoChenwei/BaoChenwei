"""Summarize all paired seeds and export opaque line plots, without ribbons."""
import json
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
STYLES={
    'two_no_self':dict(label='两层无自环',color='#1f77b4',marker='o',linestyle='-'),
    'two_self_residual':dict(label='两层自环＋残差',color='#d62728',marker='^',linestyle='--'),
    'one_no_self':dict(label='单层无自环',color='#2ca02c',marker='s',linestyle='-.'),
}
METRICS={
    'Delivery_Rate':('交付率','交付率'),
    'Avg_Delivery_Time':('平均交付时间','已交付包平均时间（仿真步）'),
    'Throughput_Packets_Per_Step':('吞吐量','交付包数 / 仿真步'),
    'Avg_Queue_Length':('平均队列长度','平均队列长度（包）'),
    'Max_Queue_Length':('最长队列长度','每次测试最长队列的均值（包）'),
    'Node_Congestion_Percent':('节点拥塞率','节点拥塞率（%）'),
    'Rejections_Per_Packet':('拒绝转发频率','拒绝转发次数 / 生成包数'),
}


def plot_curves(frame,x,metric,title,ylabel,filename,note):
    fig=plt.figure(figsize=(7.4,4.9))
    ax=fig.add_axes((0.17,0.18,0.79,0.61))
    for name,style in STYLES.items():
        values=frame[frame.variant==name].sort_values(x)
        ax.plot(values[x],values[metric],**style,linewidth=1.9,markersize=5,alpha=1.)
    ax.set_xlabel('网络负载（初始数据包）' if x=='Network_Load' else '训练回合')
    ax.set_ylabel(ylabel)
    if x=='Network_Load':ax.set_xticks(sorted(frame[x].unique()))
    ax.grid(axis='y',color='#d9d9d9',linewidth=.6)
    ax.set_axisbelow(True);ax.margins(x=.03,y=.1)
    fig.suptitle(title,y=.97,fontsize=14)
    fig.legend(*ax.get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.56,.91),ncol=3,frameon=False,fontsize=10)
    fig.text(.17,.035,note,fontsize=8)
    fig.savefig(HERE/f'{filename}.png',dpi=300,facecolor='white')
    fig.savefig(HERE/f'{filename}.pdf',facecolor='white')
    fig.savefig(HERE/f'{filename}.svg',facecolor='white')
    plt.close(fig)


def main():
    manifest=json.loads((HERE/'manifest.json').read_text(encoding='utf-8'))
    train=[];test=[];details=[]
    for seed in manifest['seeds']:
        hashes=[]
        for variant in STYLES:
            folder=HERE/f'{variant}_seed{seed}'
            train.append(pd.read_csv(folder/'training.csv'))
            test.append(pd.read_csv(folder/'testing.csv'))
            detail=json.loads((folder/'summary.json').read_text(encoding='utf-8'))
            hashes.append(detail['scenario_initial_packet_hashes'])
            details.append({k:v for k,v in detail.items() if k!='scenario_initial_packet_hashes'})
        assert all(h==hashes[0] for h in hashes),'Initial traffic scenarios do not match'
    train=pd.concat(train,ignore_index=True);test=pd.concat(test,ignore_index=True)
    assert len(train)==len(STYLES)*len(manifest['seeds'])*manifest['episodes']
    assert len(test)==len(STYLES)*len(manifest['seeds'])*manifest['trials']*6
    assert not test[list(METRICS)].isna().any().any(),'Missing metrics require explicit handling before aggregation'
    train.to_csv(HERE/'all_training_episodes.csv',index=False,encoding='utf-8-sig')
    test.to_csv(HERE/'all_test_trials.csv',index=False,encoding='utf-8-sig')
    cols=list(METRICS)
    seed_means=test.groupby(['variant','seed','Network_Load'])[cols].mean().reset_index()
    seed_means.to_csv(HERE/'per_seed_load_means.csv',index=False,encoding='utf-8-sig')
    load_means=seed_means.groupby(['variant','Network_Load'])[cols].mean().reset_index()
    load_means.to_csv(HERE/'summary_by_load.csv',index=False,encoding='utf-8-sig')
    seed_means.groupby(['variant','Network_Load'])[cols].std().to_csv(HERE/'seed_standard_deviations.csv',encoding='utf-8-sig')
    overall=seed_means.groupby(['variant','seed'])[cols].mean().reset_index()
    overall.to_csv(HERE/'per_seed_overall.csv',index=False,encoding='utf-8-sig')
    overall.groupby('variant')[cols].agg(['mean','std']).to_csv(HERE/'summary_overall.csv',encoding='utf-8-sig')
    baseline=overall[overall.variant=='two_no_self'].set_index('seed')
    paired=[]
    for variant in STYLES:
        selected=overall[overall.variant==variant].set_index('seed')
        for seed in manifest['seeds']:
            paired.append(dict(variant=variant,seed=seed,**{m:selected.loc[seed,m]-baseline.loc[seed,m] for m in cols}))
    pd.DataFrame(paired).to_csv(HERE/'paired_differences_vs_two_no_self.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(details).to_csv(HERE/'runtime_and_parameters.csv',index=False,encoding='utf-8-sig')
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],
        'font.size':11,'axes.labelsize':11,'axes.unicode_minus':False,'axes.spines.top':False,
        'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
    note='66 节点；每档 3 次测试先取均值，再对 3 个训练种子取均值。无误差带。'
    for metric,(title,ylabel) in METRICS.items():
        plot_curves(load_means,'Network_Load',metric,'GAT 结构消融：'+title,ylabel,'comparison_'+metric,note)
    training=train.groupby(['variant','episode'])[['total_reward','epsilon']].mean().reset_index()
    plot_curves(training,'episode','total_reward','GAT 结构消融：训练奖励','回合累计奖励','comparison_train_reward',
        '15 回合 × 40 步；3 个训练种子的均值；未平滑，无误差带。')
    means=overall.groupby('variant')[cols].mean()
    lines=['# 三结构 GAT-DDQN 消融筛选','',
      '66 节点，15 回合 × 40 步，种子 11/29/47；每个负载 3 次测试。',
      '训练负载为 3000；测试初始负载为 500、1000、1500、2000、2500、3000。',
      '原环境最多追加 500 个包；初始业务和按时间步的拓扑随机流配对，补充包的时机与可用源节点受策略影响。',
      '探索率 0.7 × 0.97^(回合−1)，下限 0.05；第 15 回合约 0.457。测试 epsilon=0.0001。',
      '目标网络每累计 100 个训练步同步一次。计时与奖励沿用原模拟器。',
      '保留历史计时实现；平均交付时间只覆盖已交付包，必须结合交付率解释。',
      '这是短预算筛选，不代表充分收敛的性能或统计显著性。',
      '两层自环＋残差同时改变两个因素，不能分离自环与残差的独立贡献。',
      '紧凑一跳计算已通过完整矩阵输出、梯度等价验证；没有缩减观测范围。',
      '单层没有第二层参数；两层的两组参数量相同。所有图片均为实色折线，无误差带。','',
      '| 结构 | 平均交付率 | 已交付包时延（步） | 平均队列（包） |',
      '|---|---:|---:|---:|']
    for variant in STYLES:
        r=means.loc[variant]
        lines.append(f'| {STYLES[variant]["label"]} | {r.Delivery_Rate:.2%} | {r.Avg_Delivery_Time:.3f} | {r.Avg_Queue_Length:.3f} |')
    lines += ['','表中按每种子、每档负载等权平均，均值和种子间标准差另存 CSV；无缺失试验被静默排除。',
              '三组初始数据包场景的哈希逐一匹配。权重、目标网络、优化器状态及源代码快照均已保存。']
    (HERE/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    print(means.round(4).to_string())


if __name__=='__main__':main()

# 一跳＋自环＋全连接分支：15轮×40步

新增 `gat_onehop_self_direct`，同时启用一跳观测、GAT注意力自环、当前节点全连接分支。当前及一跳邻居的发送/接收队列进入同一个两层GAT，实际链路时延作为边特征；当前节点one-hot及自身两类队列还单独经过全连接网络，两路Q值相加。

```text
当前节点与一跳邻居队列、链路时延 → 两层GAT（自环） → Q_graph ─┐
                                                            ├→ Q_final
当前节点one-hot＋当前发送/接收队列 → 全连接网络 → Q_local ─────┘
```

自环只在注意力计算中加入，身份消息时延为0，不改变历史路由拓扑和合法动作，不产生实际自转发；也不增加可学习参数。没有单独的节点处理时延字段。观测在每次动作前采集，下一状态以动作节点为中心重新采集同半径邻域，两份快照分别冻结到历史回放。

本次全部8组均从头训练15轮×40步，3个训练种子11、29、47，以保证训练预算相同：

|标识|观测半径|自环|全连接分支|
|---|---|---|---|
|dqn|原当前节点输入|无|原DQN网络|
|ddqn|原当前节点输入|无|原DDQN网络|
|gat_onehop|1|关|无|
|gat_onehop_self|1|开|无|
|gat_twohop|2|关|无|
|gat_twohop_self|2|开|无|
|gat_twohop_direct|2|关|有|
|gat_onehop_self_direct|1|开|有|

主对照为新组对 `gat_onehop_self`，只增加全连接分支；对 `gat_twohop_direct` 同时改变半径和自环，不能把差异仅归因于其中一项。GAT共同图参数初始化一致；有分支两组的分支初始化相同，残差输出层从零开始。DQN/DDQN仍是原局部输入，只作为参考。

环境保持前次12节点四邻居环图，动态删除0～2条边并改变时延。训练初始96包，测试负载24/60/96，每档3个相同固定场景、40步；无追加注入，无提前停止。前8轮输入场景与此前8轮实验相同，另追加7轮。测试场景也与前次相同。奖励、包计时、优化器、回放和目标网络更新间隔均保持原设定，没有按测试集挑选权重或调参。

默认3个独立CPU进程并行，每进程torch线程数1，模型、随机数状态和输出各自独立。共享受测代码与固定输入只读，目录分别保存。`--workers 1`可改顺序执行。主配置Setting.json及旧实验结果均不覆盖。

文件说明：

- `validate.py`：实验脚本，默认15轮、40步、3个训练种子、3个进程。
- `results/REPORT.md`：全部结果、按负载的主对照及其他成对差异。
- `results/all_training_episodes.csv`、`all_test_trials.csv`：360个训练回合和216次测试原始记录。
- `results/per_seed_load_means.csv`、`summary_by_load.csv`、`paired_differences.csv`：先在种子内平均测试试验，再跨训练种子汇总均值/样本标准差和成对差异。
- `results/observation_summary.csv`：参数数量、观测范围、自环/分支开关、采集节点与边数。
- `results/functional_checks.json`：41项检查，包括自环与全连接分支同时启用、两路Q值相加、邻域边界、历史快照及合法动作掩码。
- `results/comparison_*.png`：6类负载指标和回合累计奖励，共7张12×7英寸、300dpi图片，阴影为训练种子间样本标准差。
- `results/scenarios/`、`source_snapshot/`、`manifest.json`：固定输入、受测代码及哈希。
- `results/算法_seed种子/`：运行配置、训练/测试CSV、权重和训练检查。

在项目根目录复跑：

```powershell
python runs/gat_onehop_self_direct_15ep_20261130/validate.py --output results_repeat --episodes 15 --steps 40 --workers 3
```

输出目录必须不存在。普通compare_algorithms.py默认仍为两跳＋全连接分支、无自环，训练轮数等主配置不因本次实验修改。

如果要自行在普通入口启用新结构，在Setting.json的DQN内设置以下键，保留其他键：

```json
{
  "gat_dynamic_graph": 1,
  "gat_use_queue": 1,
  "gat_observation_hops": 1,
  "gat_self_loops": 1,
  "gat_direct_state": 1
}
```

再用 `python compare_algorithms.py --algorithms gat --episodes 15 --steps 40 --no-render` 运行；这将使用主配置的真实节点数、负载和其他设置，与本文件夹12节点的小规模实验不是同一个场景。

解释结果时需要同时看交付率与时延，时延只统计已交付包。固定40步、有限初始包数，全部交付时吞吐量达到负载/40的窗口上限；拒绝次数/包包含重复尝试与发送容量限制，可大于1。本次没有校准物理秒，也未模拟邻域信息通信成本和滞后；结果不能直接推广为66/144星优势。

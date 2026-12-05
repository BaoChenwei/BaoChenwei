# 一跳、无分支 GAT-DDQN 对比

新增的一跳图包括当前节点及其直接邻居。所有可观测节点输入one-hot、发送队列/接收容量、接收队列/接收容量；诱导子图内真实链路时延除以max_edge_weight，作为注意力的边特征。没有额外的节点处理时延字段。一跳指观测半径，GAT仍是两层；当前节点与邻居进入同一个GAT网络，没有全连接直接分支。

为区分观测半径和自身信息保留的作用，设置7组：

|标识|方法|观测半径|注意力自环|全连接直接分支|
|---|---|---|---|---|
|dqn|DQN|原当前节点输入|无|原全连接模型|
|ddqn|DDQN|原当前节点输入|无|原全连接模型|
|gat_onehop|一跳GAT-DDQN，无分支|1|关|无|
|gat_onehop_self|一跳GAT-DDQN，自环，无分支|1|开|无|
|gat_twohop|两跳GAT-DDQN，无分支|2|关|无|
|gat_twohop_self|两跳GAT-DDQN，自环，无分支|2|开|无|
|gat_twohop_direct|原两跳GAT-DDQN＋全连接分支|2|关|有|

自环只用于GAT内的身份消息，虚拟消息时延为0。它不写回历史图、不修改合法路由掩码、不增加实际转发动作，也不增加可学习参数。两层无自环GAT在星形子图中可能无法将邻居队列保留到当前节点最终输出；自环组用于检查这项结构差异，不能把自环效果全部归因为观测半径。

所有GAT组的共同图参数初始化一致。3个训练种子11/29/47，每组8轮×40步，12节点四邻居环图，动态删除0～2条边并改变时延。初始96包训练，24/60/96包测试，每档3个固定场景、40步，无追加注入，无提前停止。所有方法和训练种子使用相同测试场景。每种子内训练初始流量、拓扑/时延轨迹固定，奖励、时延计算、优化器和历史回放保持一致。DQN/DDQN仍是原局部输入，作为参考，不能把信息范围差异解释为纯算法结构差异。

测试epsilon=0、Dropout关闭，确认没有更新权重。均值先在每个训练种子内平均测试试验，再在训练种子之间汇总；图片阴影为训练种子间样本标准差。固定40步、有限初始负载，完全交付时吞吐量达到初始包数/40的窗口上限；并列不代表容量完全相同。拒绝次数/包包含重复尝试与发送容量限制，可大于1。

文件说明：

- `validate.py`：训练、测试、功能检查、成对统计和绘图，支持增加预算。
- `results/REPORT.md`：结果、消融解释及各负载成对差异。
- `results/all_test_trials.csv`、`all_training_episodes.csv`：189次测试和168个训练回合的原始记录。
- `results/per_seed_load_means.csv`、`summary_by_load.csv`、`paired_differences.csv`：按训练种子汇总的均值、标准差和对照差异。
- `results/observation_summary.csv`：参数量、观测半径、自环/分支开关、平均采集节点/边数量。
- `results/functional_checks.json`：37项功能检查，包括一跳边界、下一状态重新定位、历史回放、自环不改变历史拓扑、当前/邻居队列和链路时延敏感性。
- `results/comparison_*.png`：6类负载指标与回合累计奖励，共7张12×7英寸、300dpi图片；自环组用空心方块虚线，其余用实心圆实线。
- `results/scenarios/`、`source_snapshot/`、`manifest.json`：固定外部场景、受测代码和哈希。
- `results/算法_seed种子/`：每组配置、模型权重、训练/测试CSV和训练检查。
- `smoke_compare.py`、`results/smoke_66_onehop_self/`：真实66节点CSV的原比较入口检查，配置一跳＋自环＋无分支，三种算法各1轮40步，仅用于流程检查。
- `before/`：修改前代码备份。

在项目根目录复跑：

```powershell
python runs/gat_onehop_ablation_20261130/validate.py --output results_repeat
```

增加预算：

```powershell
python runs/gat_onehop_ablation_20261130/validate.py --output results_long --episodes 20 --steps 80 --seeds 11 29 47 71 97
```

输出目录必须不存在。脚本不修改项目根目录Setting.json。正常compare_algorithms.py默认仍是两跳＋全连接分支、无自环。

若自行运行一跳无分支、自环版本，在Setting.json的DQN项内设置以下键，其余键保留：

```json
{
  "gat_dynamic_graph": 1,
  "gat_use_queue": 1,
  "gat_observation_hops": 1,
  "gat_direct_state": 0,
  "gat_self_loops": 1
}
```

严格保持原来无自环结构时，将gat_self_loops设为0。改变自环不会改变参数形状，但会改变前向运算；本实验所有组都重新训练，没有拿旧模型切换自环后直接宣称训练性能。

本次为12节点小规模初步实验，不能直接推广到66/144星。邻域信息由模拟器采集，未模拟通信成本或观测滞后；仍有N行零填充，没有紧凑子图计算加速。

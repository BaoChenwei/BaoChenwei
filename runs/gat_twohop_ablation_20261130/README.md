# 两跳邻域 GAT 与全连接分支消融

当前默认结构：

```text
两跳邻域的节点发送/接收队列与链路时延 → 两层GAT → Q_graph ─┐
                                                         ├→ Q_final
当前节点one-hot＋当前发送/接收队列 → 全连接网络 → Q_local ──┘
```

`Q_final = Q_graph + Q_local`。第二条分支仍为原有全连接网络，没有改成单节点GAT。奖励、动作定义、计时和终止语义未改变。

`our_env.capture_graph_state(center_node=...)` 默认仅读取中心节点两跳以内的队列、容量，以及该诱导子图内部的链路时延；范围外的队列与链路时延不读取。转发后的下一状态以动作节点为中心重新构造两跳快照，回放保留两份独立历史快照。为了兼容全局节点ID、固定动作空间与现有批处理，队列矩阵保留N行零填充；未观测行和被裁掉的链路没有动态输入。该实现限制信息范围，没有压缩GAT的N×N计算。邻域信息由模拟器读取，本次未模拟信息通信成本或滞后。

可选配置键位于根目录 `Setting.json` 的 `DQN` 内，缺省值如下：

```json
{
  "gat_dynamic_graph": 1,
  "gat_observation_hops": 2,
  "gat_direct_state": 1,
  "gat_use_queue": 1
}
```

`gat_observation_hops=-1` 为全图消融基线；`gat_direct_state=0` 关闭全连接分支。根目录Setting.json未被本次实验修改，默认值在代码中生效。两跳与全图模式参数形状相同，同一权重可进行范围对照；本次实验各组均从头训练。

实验为2×2：全图/两跳 × 无/有全连接分支，另加原DQN、DDQN，共6组。三个训练种子11、29、47，每种方法每个种子8轮、每轮40步；12节点四邻居环形拓扑，动态删除0～2条边并改变时延。训练初始96包，测试负载24/60/96，每档3个固定场景、40步，无追加注入，无提前停止。不同方法和训练种子使用同一批测试场景，每种子内训练场景相同；所有场景在训练前生成。共同GAT参数初始化相同，同一分支结构在两种观测范围的全部参数初始化相同。DQN/DDQN观测仍是原来的当前节点与队列，作为参考，不能把其与GAT的差异全部归因于算法结构。

文件说明：

- `validate.py`：可复跑实验、功能检查、成对统计和绘图。
- `results/REPORT.md`：消融结果与解释。
- `results/all_test_trials.csv`、`all_training_episodes.csv`：全部测试、训练指标。
- `results/per_seed_load_means.csv`、`summary_by_load.csv`：先在每种子内汇总测试试验，再在训练种子之间计算均值与样本标准差。
- `results/paired_differences.csv`：观测范围、分支及DQN/DDQN参考对比的成对差异。
- `results/scope_equivalence.json`：全图与两跳测试指标的最大绝对差异。
- `results/functional_checks.json`：25项功能检查，包括不读取范围外状态、下一状态重新定位、历史快照冻结、历史合法动作掩码、匹配权重下输出与梯度等价。
- `results/comparison_*.png`：端到端时延、拥塞率、平均队列、拒绝次数/包、吞吐量、交付率及回合累计奖励，共7张图，12×7英寸、300dpi。全图用空心方块虚线，两跳用实心圆实线；重合曲线表示结果一致。
- `results/scenarios/`、`source_snapshot/`、`manifest.json`：固定输入场景、受测代码及哈希。
- `results/算法_seed种子/`：配置、权重、原始CSV、训练与测试模式检查、平均观测节点/边数量。
- `smoke_compare.py`、`results/smoke_66_steps40/`：真实66节点CSV上的原始比较入口兼容性检查，三种算法各1轮40步、1档负载、1次试验；只验证流程，不用于性能结论。
- `before/`：修改前相关代码备份。

在项目根目录复跑：

```powershell
python runs/gat_twohop_ablation_20261130/validate.py --output results_repeat
```

增加预算：

```powershell
python runs/gat_twohop_ablation_20261130/validate.py --output results_long --episodes 20 --steps 80 --seeds 11 29 47 71 97
```

输出目录必须不存在。原有结果和代码快照不覆盖。当前两层GAT没有全图池化或跨节点归一化，当前Q值只依赖两跳范围，匹配权重/随机掩码的全图与两跳版本因此应一致；这不是所有GNN结构都具备的性质。小规模结果不能直接推广到66/144星场景。

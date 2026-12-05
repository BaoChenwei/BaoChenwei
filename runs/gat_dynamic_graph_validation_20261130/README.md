# GAT 动态图与当前状态分支验证

`validate.py` 是可复跑的小规模成对比较。`results/` 已完成5组方法、3个训练种子，共120个训练回合和135次测试。每种方法每个种子训练8轮，每轮40步；测试负载24、60、96，每档3个固定场景。

- `results/REPORT.md`：按负载汇总结果和解释。
- `results/paired_differences.csv`：完整增强模型相对旧GAT、无直接分支动态图GAT、DDQN、DQN的成对差异，按训练种子计算。
- `results/all_test_trials.csv`、`all_training_episodes.csv`：全部原始指标。
- `results/comparison_*.png`：6类负载指标和回合累计奖励图，12×7英寸、300dpi，阴影为训练种子之间的样本标准差。
- `results/functional_checks.json`：15项功能检查。
- `results/final_weight_audit.json`：15组检查点均有限，36个直接状态分支均学到非零输出。
- `results/scenarios/`、`source_snapshot/`、`manifest.json`：固定场景、实际受测代码和哈希。
- 各 `算法_seed种子/`：配置、训练/测试CSV、目标节点模型权重和训练检查。

本次96包负载的完整增强GAT相对旧GAT，平均时延由13.2771降至13.1146，吞吐量由2.3806升至2.4000包/步；但拥塞率由45.9016%升至49.6023%，平均队列由2.3894升至2.5644，拒绝次数/包由2.0000升至2.0231。不能认定全面优于旧GAT或DDQN。仅增加动态图特征与历史回放、没有直接状态分支的模型，时延为13.4773；这次结果支持继续检查直接状态路径，但3个种子、8轮训练不足以证明一般性结论。奖励及原有包计时未改变。

真实66节点数据的原始比较入口由 `smoke_compare.py` 在副本中运行，1轮、40步、1档负载、1次试验，三种算法均完成训练、测试和绘图。结果在 `results/smoke_66_steps40/`，只用于接口兼容性检查。最初4步检查没有交付包，触发原有 `calc_avg_delivery()` 空列表除零；失败日志保留于 `results/smoke_66/`，随后增加到40步通过。此边界问题未纳入本次特征改造。

在项目根目录运行：

```powershell
python runs/gat_dynamic_graph_validation_20261130/validate.py --output results_repeat
```

增加训练预算：

```powershell
python runs/gat_dynamic_graph_validation_20261130/validate.py --output results_long --episodes 20 --steps 80 --seeds 11 29 47 71 97
```

输出目录必须不存在。项目根目录 `Setting.json` 不会被验证脚本修改。正常 `compare_algorithms.py` 默认启用动态图与直接状态分支，旧GAT权重需要重新训练；开关说明见项目README。

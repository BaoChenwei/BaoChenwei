# 正式GAT-DDQN与保留结果

正式GAT-DDQN固定为一跳、无自环、无额外全连接分支，保留节点发送/接收队列、链路时延和历史图回放。名称为GAT-DDQN。DQN、DDQN保持原方法。

Setting.json保留`gat_use_queue=1`以明确启用队列；当前选中方法不支持设为0。自环、额外分支、其他观测范围和旧GAT回退已从正式代码移除。

本目录仅保留此前15轮×40步实验中DQN、DDQN和选中GAT-DDQN的数据：12节点，训练种子11/29/47，测试负载24/60/96，每档3个固定场景。共135个训练回合、81次测试。每个算法/种子目录含权重、原始CSV和当时的运行配置。

- `REPORT.md`、`comparison_*.png`：只有这三种方法的报告和7张图片。
- `selection_equivalence.json`：三个种子的保留权重在代码精简前后Q值最大差异均为0。
- `selected_output_reference.pt`：供数值等价验证的固定输入及参考输出。
- `summarize.py`：重新汇总保留CSV并生成图片。
- `verification/unit_checks.json`：22项检查，含三种方法的训练/测试、历史图和无隐式自环检查。
- `verification/completion.json`：真实66节点数据的普通对比入口、三个单算法入口及CSV绘图验证结果。
- `verify.py`：验证脚本，输出目录必须不存在；已有验证结果不覆盖。

单算法入口的配置应用顺序也已修正，命令行算法选择不会再被模块重载覆盖。普通运行方式：

```powershell
python compare_algorithms.py
python DeepQSimulation.py --algorithm gat
```

旧消融目录尚未完成物理删除：递归删除被执行策略拒绝，回收站API返回权限错误，用户停止了资源管理器操作。它们不被正式入口调用。相关四个目录是`runs/gat_dynamic_graph_validation_20261130/`、`runs/gat_twohop_ablation_20261130/`、`runs/gat_onehop_ablation_20261130/`、`runs/gat_onehop_self_direct_15ep_20261130/`。

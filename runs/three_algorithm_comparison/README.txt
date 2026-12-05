DQN / DDQN / GAT-DDQN 三算法对比
所有图片均为不透明折线，不含 PPO、淡色原始曲线或误差带。
PNG 为 300 dpi，PDF/SVG 保留矢量文字；每张图片旁 CSV 保存实际绘制数值。
train_* 为训练回合，test_* 为不同网络负载的测试，两者不能互相替代。
最长队列测试图：各次测试的最大队列长度再按负载取算术平均。
difference_vs_dqn：同一横坐标下本算法减 DQN；负值为更低，未人为拉开或归一化。
训练回合并非独立随机种子重复实验；差值只作描述，不能证明统计显著性。
默认线性纵轴自动覆盖完整数据范围；不强制从零起。坐标单位保持源数据定义。
可用 --detail-scale log 输出对数版；建议另指定 --output，保留线性版。
对数轴主要展开低值，并不能保证相近曲线分离；相对差值图更便于读出小差距。
未保存的测试指标：avg_perc_at_capacity, rejection_rate
缺少原始测试数据时不从 PNG 反推，也不以训练值冒充测试值。
复现命令（项目目录）：python runs/plot_three_algorithm_comparison.py

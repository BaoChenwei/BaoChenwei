# DQN 网络路由项目

## 按回合衰减的探索率

`AGENT.epsilon=0.7`、`decay_epsilon_rate=0.97`、`epsilon_min=0.05` 是当前 100 回合训练的起点设置，尚不代表经过调优的最优值。训练回合从 1 编号时，`epsilon(e)=max(0.05, 0.7*0.97**(e-1))`；回合 1/20/50/80/100 约为 0.700/0.392/0.157/0.063/0.050。同一回合全部时间步和数据包保持相同 epsilon，CSV 中的 Epsilon 是该回合实际使用值。普通比较与单算法入口均在回合开始调用 `agent.begin_training_episode(i_episode)`，四种算法共用此规则。独立训练脚本也应在每回合开始调用该方法。测试仍沿用单独的 `epsilon=0.0001`，不执行训练衰减或训练下限。

旧代码在动作选择中大致按时间步衰减，一回合 100 步会将乘数重复约 100 次。当前已移除该路径；`decay_epsilon_rate` 现在只表示每回合乘数。回合提前结束时也不会加快或减慢下一回合的探索率变化。进一步放慢可将乘数设为 `0.98`（100 回合末约 0.095），但需通过相同预算、多种子和相同测试场景比较性能。

## 训练同步、负载与单算法结果

两条训练入口都按实际执行的训练步数累计目标网络同步间隔，跨回合不清零；测试步数不计入。例如同步间隔为 100、训练 15 回合 × 40 步时，在累计第 100、200、300、400、500、600 步同步，共 6 次。提前完成的回合只累计实际执行的步数。

训练负载使用 `NETWORK.initial num packets`（当前为 2500），测试负载范围只用于测试，不再将训练负载覆盖为测试最大值 3000。

单算法入口的 NPY 与配套图片以 `算法小写_时间戳_指标` 命名，时间戳包含微秒，例如 `gat-ddqn_20261203_120000_123456_avg_deliv.npy`。测试图表保存到 `plots/算法小写_时间戳/`，训练图表及奖励数组保存到其 `learnRes/` 子目录；不同算法和重复运行各自保留结果。CSV 继续使用算法名和同次运行的时间戳。以下 NPY 示例中的“时间戳”需替换为实际文件名中的时间戳。

小规模回归检查：`python -m unittest discover -s tests -v`。检查在临时目录运行，不改动正式配置和历史结果。

## 历史动作掩码

DQN、DDQN 和 Dueling-DDQN 在收集有效转发经验时，将该时间步下一节点的合法邻居掩码保存为独立的 CPU 布尔张量（每条经验 N 个布尔值）。经验采样后，DQN 的目标网络取最大值、DDQN 的策略网络选动作都使用该经验的历史掩码，不再使用学习时的当前拓扑。GAT-DDQN 继续从经验保存的下一状态图提取掩码。到达目的节点或历史掩码为空时，后续价值仍为 0。

掩码只限制拓扑邻居，不额外过滤队列已满的节点，保持当前动作定义。旧的非 GAT 回放经验缺少历史掩码时会明确报错，应清空回放后重新采集；无法从当前图补回过去的邻居。已有网络权重格式不变，但修复后的对比结果需要重新训练评估。

## 独立物理链路模型

`physical_link_model.py`根据距离（米）、20GHz载频、120W总功率/60W单束上限、星间40/40dBi收发增益、10kbit包长、200MHz带宽、300K系统噪声温度计算传播与传输时延。50dBi用户接收增益与星间接收增益分开，默认额外损耗0dB、Shannon速率效率1，均为明确的理想假设。

当前66星快照的输出与验证在`runs/physical_delay_66_20261130/`。这是独立模型，主路由程序尚未迁移到物理时钟；实际运行三种方法时仍沿用原计时。接入时必须同时更新发送调度、到达事件、队列计时和指标单位，不能只覆盖`edge_delay`。

## 不同负载测试的 CSV 与对比图

`compare_algorithms.py` 和 `DeepQSimulation.py` 在测试阶段额外保存 `算法名_test_时间戳.csv`，每行对应一个负载的一次试验。训练 CSV 保持独立。主要字段：

- `Network_Load`：初始数据包数量；`Trial`：该负载的试验编号。
- `Time_Steps`：本次试验实际执行的仿真时间步数，不是程序墙钟运行时间。
- `Delivered_Packets`、`Generated_Packets`、`Delivery_Rate`：交付数量、实际生成数量和交付比例。
- `Avg_Delivery_Time`：已交付数据包从源到目的的平均端到端时延，单位为时间步，沿用原模拟器的 `packet._time`。`Delay_Definition=legacy_packet_time_accumulator` 记录具体计时实现。端到端时延包含路径上的传播/处理/排队等时延，但同一段等待时间应只累计一次；该实现的链路时延与接收等待计数仍需核对。项目目前没有定义每步对应的物理秒数。
- `Throughput_Packets_Per_Step`：交付包数除以实际执行时间步数，单位为包/仿真时间步。没有数据包字节数或真实秒映射，不能标作 Mbps。

旧的逐回合训练 CSV 没有 `Network_Load`，不能用于不同负载的测试对比；已有测试 NPY 中的平均交付时间也不能还原吞吐量。新测试记录中的吞吐量可由交付数和时间步数复核，未交付任何数据包时吞吐量为 0、平均交付时间留空/NaN。

运行测试后，在实际的 `compare_from_csv.py` 中选择同次实验的三份测试 CSV：

```powershell
python compare_from_csv.py DQN_test_时间戳.csv DDQN_test_时间戳.csv GAT-DDQN_test_时间戳.csv
```

将文件名替换为实际文件名。输出位于 `plots/comparison/`：`comparison_test_end_to_end_delay_时间戳.png`、`comparison_test_throughput_时间戳.png`。按负载汇总试验均值，阴影为 ±1 总体标准差；沿用原 CSV 绘图脚本的 12×7 英寸、300 dpi PNG、算法配色/标记/图例/网格。混合传入训练和测试 CSV 时，分别绘制训练曲线和负载测试曲线。

## 回合奖励与正式GAT-DDQN

当前仅GAT方法（`DQN.use_gat=1`）在普通成功转发、且下一节点仍可达目的地的分支追加时间惩罚：`reward = 0.8*C-q-5*growth-5*Delta_t`。DQN、DDQN、Dueling-DDQN等非GAT方法的有效时延系数强制为0，普通转发奖励为`0.8*C-q-5*growth`。成功送达仍为 `20*N`，转发后不可达仍为 `-50`，这两个分支均不扣时延。GAT系数配置为 `AGENT.delay_penalty_weight=5.0`，设为 0 可对照原奖励。不将先前讨论的 `10*N` 或拒绝转发 `-50` 加入当前版本。不同方法采用不同奖励时，结果同时反映结构和奖励的差异。

`Delta_t` 是本次有效转发完成计时加法后，该包的 `packet._time` 与上次有效转发结算时间的差。首次从新包的初始时间起算。每次有效转发均更新检查点，但只有GAT的普通成功转发分支扣时延；到达或不可达分支的时间不会在后续追扣。新生成包的检查点重新初始化。各方法共享环境，通过`use_gat`选择是否启用时延惩罚。

本项沿用历史包时间累计口径，包含在发送/接收队列中的逐步计时以及发送时加入的链路时延，单位仍为仿真步；已有重复累计链路等待的计时问题尚未修正，不能称为真实毫秒时延。拒绝转发仍返回 `None` 并不新建学习样本；如果后续有效转发属于普通成功转发分支，累计等待会在该分支计入时间惩罚。仿真截断后未再有效转发的尾部等待不会额外生成终止惩罚。

训练CSV保存真实环境奖励：`Total_Reward`为回合有效转发奖励之和，`Avg_Reward`为平均转发奖励，`Reward_Count`为有效奖励事件数。`reward=None`的拒绝转发不额外赋值。固定状态模型输出变化保留为独立诊断量，不是环境奖励。

项目支持 DQN、DDQN、GAT-DDQN、Dueling-DDQN、GAT-Dueling-DDQN 五种对比方法。GAT-DDQN现采用**一跳邻域、单层多头GAT、无自环、无残差、无额外全连接状态分支**，原名称及普通GAT入口继续使用。2个注意力头聚合并拼接为`2N`维，读取当前节点表示后经`tanh`及线性输出层映射到N个动作Q值；该必要输出层不是额外状态分支。66节点时，每个目标网络参数由35,709减少到18,020。

该结构与`runs/gat_three_way_ablation/`中的`one_no_self`单层消融结构在加载相同权重、关闭Dropout时输出及梯度一致。三种子、15回合×40步的筛选结果见该目录的报告；这是短预算筛选结果。单层结构能够提供邻居队列到输出的路径，但无自环时没有自身特征的直接值聚合路径，不能保证自身队列始终被有效利用。

原两层GAT权重包含`gat_layer2.*`，不能直接当作当前单层模型的权重加载，应使用其配套历史源代码复核，或为新结构重新训练。单层消融检查点的`policies`和`targets`列表可按目标节点严格加载到当前模型。历史消融的源代码快照保持冻结，复现实验不再覆盖为最新正式代码。

每次动作前仅采集当前节点及其直接邻居的发送/接收队列，两类队列分别除以节点接收容量；该诱导子图内部的链路时延除以`max_edge_weight`，加入注意力打分。不读取范围外队列或跨边界链路时延。当前节点特征与邻居特征一起进入GAT，没有另设当前节点分支。注意力不添加自身连接。

当前和下一状态分别以当前节点、动作节点为中心采集一跳图，并冻结到经验回放；训练与bootstrap的合法动作掩码使用经验自己的历史图。为兼容固定节点ID和动作空间，矩阵保留N行零填充，范围外没有动态特征。该实现没有模拟邻域信息通信成本或滞后，也没有进行紧凑子图计算加速。

GAT始终使用两类队列、链路时延和历史图回放。保留`gat_use_queue=1`以明确启用队列；当前保留的方法不支持将其设为0。此前的观测范围、自环、分支及旧结构回退已移除。使用`use_gat`和`use_ddqn`选择原三种方法。测试时策略网络关闭Dropout，目标网络保持评估模式；奖励和包计时沿用现有环境。

Dueling-DDQN 在 DDQN 基础上仅将最后的 Q 输出层替换为状态价值头 `V(s)` 和动作优势头 `A(s,a)`，按 `Q=V+A-mean(A)` 合并（逐状态沿全部动作维度求均值）。输入、两个宽度为 `2N` 的 tanh 隐藏层、SGD、学习率、回放方式、奖励、合法邻居掩码、Double DQN 目标与目标同步频率沿用 DDQN。不引入参考 MATLAB 程序中的混合优先采样、ReLU、奖励或超参数。双流结构会增加参数量，不能保证性能提升。

`use_dueling` 缺省为 0。Dueling-DDQN 对应 `use_dueling=1, use_ddqn=1, use_gat=0`；两个网络都采用 Dueling 结构。GAT-Dueling-DDQN 对应三个标志均为 1。入口会显式切换这些标志，避免后续算法继承前一种算法的配置。不同结构的已训练结果不能直接作为新结构的结果，需要重新训练。

GAT-Dueling-DDQN 保留 GAT-DDQN 的全部一跳编码和历史图回放，仅将 `tanh` 后的 `2N` 维表示映射为 `V:2N→1` 和 `A:2N→N`，按 `Q=V+A-mean(A)` 沿全部 N 个动作合并。策略与目标网络均使用双头，继续采用原 DDQN 选动作/估值规则和经验自身的历史图动作掩码。SGD、学习率、奖励、包计时、Dropout及回放采样不变。66 节点时每个网络为 18,153 个参数，相比 GAT-DDQN 增加 133；不兼容其旧的单输出头权重。

当前所有算法共用 `use_random_sample_memory=1, use_most_recent_memory=0, use_priority_memory=0`，使用均匀随机回放，未启用 PER。代码保留按 TD 误差优先采样的分支，但当前损失没有重要性采样权重。本次新增算法不修改采样配置。

两个入口均可添加 `--per`，仅对本次运行将上述三个采样标志分别设为 `0,0,1`。比较入口中所有选中的算法使用同一种回放方式；结束后恢复原配置，单算法入口也不会改写正式配置文件。该开关启用现有的按 TD 误差优先采样分支，尚不包含重要性采样修正；不加开关时沿用配置文件。

```powershell
# 新算法与原 GAT、Dueling 比较；不传 --algorithms 时默认运行全部五种算法
python compare_algorithms.py --algorithms gat dueling gat-dueling --seed 42
# 单算法入口
python DeepQSimulation.py --algorithm gat-dueling
# 可选优先级回放：同一结构下单独比较采样方式
python DeepQSimulation.py --algorithm gat-dueling --per
python compare_algorithms.py --algorithms gat dueling gat-dueling --per --seed 42
# 五算法对比，可按需指定短预算
python compare_algorithms.py --algorithms dqn ddqn gat dueling gat-dueling --episodes 15 --steps 40 --no-render --seed 42
```

新算法的 CSV/NPY 名称为 `GAT-Dueling-DDQN` / `gat-dueling-ddqn`，比较图使用紫色、加号形标记；`compare_from_csv.py` 同样识别该名称。

```powershell
# 显式选择原四算法（默认比较为五种）；正式运行前等待其他训练结束
python compare_algorithms.py --algorithms dqn ddqn gat dueling --seed 42
# 只比较 DDQN 与 Dueling-DDQN
python compare_algorithms.py --algorithms ddqn dueling --seed 42
# 单独训练 Dueling-DDQN
python DeepQSimulation.py --algorithm dueling
# 继续原来的三算法比较
python compare_algorithms.py --algorithms dqn ddqn gat
```

CSV 和 NPY 以 `Dueling-DDQN` / `dueling-ddqn` 命名；通用比较绘图与 CSV 比较入口已识别该方法，配色为橙色、菱形标记。固定读取旧三算法数据的 `runs/plot_three_algorithm_comparison.py` 仍用于历史三算法图。

历史两层方法的15轮×40步、3种子小规模结果及权重位于`runs/gat_ddqn_selected_20261130/`，不代表当前单层正式结构。当前66节点单层筛选权重位于`runs/gat_three_way_ablation/one_no_self_seed*/checkpoint.pt`。历史12节点权重不适用于66/144节点；正式拓扑训练请使用对应节点数量。

普通对比入口：

```powershell
python compare_algorithms.py
```

单独运行GAT-DDQN：

```powershell
python DeepQSimulation.py --algorithm gat
```

主配置的节点数、负载、训练轮数和每轮时间步保持原值；需要临时指定预算时可运行：

```powershell
python compare_algorithms.py --episodes 15 --steps 40 --no-render
```

基于深度Q网络（Deep Q-Network, DQN）的智能网络路由系统，用于在动态网络环境中进行数据包路由决策。

## 项目简介

本项目实现了一个使用深度强化学习进行网络路由的仿真系统。系统通过DQN算法学习最优路由策略，能够在动态变化的网络环境中高效地路由数据包。项目支持多种网络拓扑（包括Barabasi-Albert网络和卫星网络），并提供了完整的训练、测试和可视化功能。

## 主要功能

- **深度Q网络路由**：为每个目标节点训练独立的DQN网络，实现智能路由决策
- **多种算法支持**：
  - **DQN**：标准深度Q网络
  - **DDQN**：Double DQN，减少过估计问题
  - **GAT-DDQN**：图注意力网络结合DDQN，更好地利用网络拓扑结构
- **动态网络支持**：支持网络边的动态删除/重建和权重变化（正弦波、随机游走等）
- **卫星网络支持**：可以从CSV文件加载卫星网络拓扑数据
- **经验回放机制**：支持随机采样、最近经验采样和优先级采样三种经验回放策略
- **多指标统计**：跟踪平均交付时间、队列长度、节点拥塞率等多个性能指标
- **可视化分析**：自动生成训练过程和测试结果的可视化图表

## 环境要求

- Python 3.6+
- PyTorch
- NetworkX
- NumPy
- Matplotlib
- Gymnasium（推荐）或 Gym（用于环境接口）

## 安装步骤

1. **克隆或下载项目**
```bash
cd DQN-Project-Doctor
```

2. **安装依赖包**
```bash
pip install torch networkx numpy matplotlib gymnasium
```

或者使用 `requirements.txt` 文件安装：
```bash
pip install -r requirements.txt
```

**注意**：项目已更新为使用 `gymnasium`（Gym 的维护版本）。如果您的环境中已安装 `gym`，代码会自动回退使用 `gym`，但建议安装 `gymnasium` 以获得更好的兼容性。

## 项目结构

```
DQN-Project-Doctor/
├── DeepQSimulation.py      # 主程序入口，包含训练和测试流程
├── our_env.py              # 环境类，定义网络环境和路由逻辑
├── our_agent.py            # 智能体类，实现DQN/DDQN学习和决策
├── DQN.py                  # DQN神经网络结构定义
├── GAT_DQN.py              # GAT（图注意力网络）结构定义
├── neural_network.py       # 神经网络封装类，包含策略网络和目标网络
├── replay_memory.py        # 经验回放缓冲区实现
├── dynetwork.py            # 动态网络类，管理网络状态和数据包
├── Packet.py               # 数据包类定义
├── satellite_graphy.py     # 卫星网络图生成工具
├── UpdateEdges.py          # 网络边更新工具
├── Setting.json            # 配置文件（网络参数、DQN参数、训练参数等）
├── AER_data/               # 网络数据目录（需要包含result*.csv文件）
├── starlink_AER/           # 卫星网络数据目录
├── plots/                  # 输出图表目录
│   └── 算法小写_时间戳/    # 单算法运行目录，含 learnRes/ 训练图表
└── network_images/         # 网络可视化图像
```

## 使用方法

### 1. 配置参数

编辑 `Setting.json` 文件来配置网络和训练参数：

```json
{
  "NETWORK": {
    "number nodes": 500,           // 网络节点数
    "edge degree": 4,               // 边度数
    "holding capacity": 75,         // 节点最大队列容量
    "sending capacity": 20,         // 节点最大发送容量
    "initial num packets": 2500,   // 初始数据包数量
    "max_additional_packets": 500, // 最大额外数据包数
    "network_type": "barabasi-albert" // 网络类型
  },
  "DQN": {
    "memory_batch_size": 16,       // 经验回放批次大小
    "memory_bank_size": 1000,      // 经验回放缓冲区大小
    "optimizer_learning_rate": 0.005 // 学习率
  },
  "AGENT": {
    "epsilon": 0.7,                // 探索率
    "decay_epsilon_rate": 0.99998, // 探索率衰减率
    "gamma_for_next_q_val": 0.6    // 折扣因子
  },
  "Simulation": {
    "training_episodes": 10,       // 训练轮数
    "max_allowed_time_step_per_episode": 100 // 每轮最大时间步数
  }
}
```

### 2. 准备网络数据

如果使用卫星网络，确保在 `starlink_AER/` 目录下有 `result1.csv`, `result2.csv` 等网络拓扑文件。

如果使用Barabasi-Albert网络，程序会自动生成。

### 3. 运行训练和测试

#### 方式一：运行单个算法

直接运行主程序，可以通过命令行参数指定算法：

**使用命令行参数（推荐）**：

```bash
# 使用 DQN 算法
python DeepQSimulation.py --algorithm dqn
# 或简写
python DeepQSimulation.py -a dqn

# 使用 DDQN 算法
python DeepQSimulation.py --algorithm ddqn
# 或简写
python DeepQSimulation.py -a ddqn

# 使用 GAT-DDQN 算法
python DeepQSimulation.py --algorithm gat
# 或简写
python DeepQSimulation.py -a gat
```

**使用配置文件**：

如果不指定命令行参数，程序将使用 `Setting.json` 中的配置：

```bash
python DeepQSimulation.py
```

程序将执行以下步骤：

1. **训练阶段**：
   - 初始化网络环境
   - 训练DQN网络多个轮次（episodes）
   - 记录训练过程中的各项指标
   - 生成训练过程图表（保存在 `plots/算法小写_时间戳/learnRes/`）

2. **测试阶段**：
   - 在不同网络负载下测试训练好的模型
   - 记录测试指标
   - 生成测试结果图表（保存在 `plots/`）

**注意**：命令行参数会覆盖 `Setting.json` 中的 `use_ddqn` 和 `use_gat` 设置，其他配置仍使用 `Setting.json` 中的值。

#### 方式二：运行算法对比（推荐）

运行对比脚本，默认对比 DQN、DDQN、GAT-DDQN、Dueling-DDQN、GAT-Dueling-DDQN 五种方法：

```bash
python compare_algorithms.py
```

对比脚本将：
1. 依次运行五种算法（每个算法都会完整训练和测试）
2. 收集所有算法的训练和测试结果
3. 生成对比图表（保存在 `plots/comparison/`）
4. 自动恢复原始配置文件

**注意**：对比脚本运行时间较长，因为默认需要训练五个算法。可以用 `--algorithms` 指定子集，或先用单个算法测试，确认无误后再运行对比。

### 4. 查看结果

训练和测试完成后，可以在以下位置查看结果：

- **训练过程图表**：`plots/算法小写_时间戳/learnRes/`
  - `avg_deliv_learning.png` - 平均交付时间随训练轮次的变化
  - `avg_q_len_learning.png` - 平均队列长度变化
  - `avg_perc_at_capacity_learning.png` - 节点拥塞率变化
  - `reward.png` - 奖励值变化

- **单算法测试结果图表**：`plots/算法小写_时间戳/`
  - `avg_deliv.png` - 不同负载下的平均交付时间
  - `maxNumPkts.png` - 最大队列长度
  - `avg_q_len.png` - 平均队列长度
  - `avg_perc_at_capacity.png` - 节点拥塞率

- **算法对比图表**：`plots/comparison/`（运行 `compare_algorithms.py` 后生成）
  - `comparison_avg_deliv.png` - 三种算法的平均交付时间对比
  - `comparison_maxNumPkts.png` - 最大队列长度对比
  - `comparison_avg_q_len.png` - 平均队列长度对比
  - `comparison_avg_perc_at_capacity.png` - 节点拥塞率对比
  - `comparison_rejection_rate.png` - 拒绝率对比
  - `comparison_train_avg_deliv.png` - 训练过程平均交付时间对比
  - `comparison_train_reward.png` - 训练过程奖励对比

- **数据文件**：项目根目录下的 `.npy` 文件包含数值结果
  - **注意**：现在保存 `.npy` 文件时会自动生成对应的 `_plot.png` 图片文件，无需手动转换

### 5. 查看 .npy 数据文件

项目运行后会生成 `.npy` 格式的数据文件，这些文件保存了训练和测试过程中的数值结果。可以使用以下方法查看：

#### 方法一：使用查看工具脚本（推荐）

项目提供了 `view_npy.py` 工具脚本，可以方便地查看 `.npy` 文件：

```bash
# 查看基本信息（数组形状、内容、基本统计）
python view_npy.py dqn_时间戳_avg_deliv.npy

# 查看详细统计信息（最小值、最大值、平均值、分位数等）
python view_npy.py dqn_时间戳_avg_deliv.npy --stats

# 查看详细信息（可指定显示前N个和后N个元素）
python view_npy.py dqn_时间戳_avg_deliv.npy --detailed --head 10 --tail 10

# 绘制数据图表
python view_npy.py dqn_时间戳_avg_deliv.npy --plot

# 对比多个算法的数据文件
python view_npy.py dqn_时间戳_avg_deliv.npy ddqn_时间戳_avg_deliv.npy gat-ddqn_时间戳_avg_deliv.npy --compare --labels DQN DDQN "GAT-DDQN"
```

#### 方法二：使用 Python 直接加载

在 Python 中直接使用 NumPy 加载：

```python
import numpy as np

# 加载数据
data = np.load('dqn_时间戳_avg_deliv.npy')

# 查看基本信息
print(f"数组形状: {data.shape}")
print(f"数组内容: {data}")

# 查看统计信息
print(f"平均值: {np.mean(data)}")
print(f"最小值: {np.min(data)}")
print(f"最大值: {np.max(data)}")
```

#### 方法三：使用命令行快速查看

```bash
# 使用 Python 一行命令查看
python -c "import numpy as np; data = np.load('dqn_时间戳_avg_deliv.npy'); print(f'形状: {data.shape}'); print(f'内容: {data}'); print(f'平均值: {np.mean(data):.4f}')"
```

#### 常见数据文件说明

保存数据时会自动生成对应的图片文件（文件名后加 `_plot.png`）：

**单个算法运行结果**（项目根目录）：
- `dqn_时间戳_avg_deliv.npy` / `dqn_时间戳_avg_deliv_plot.png` - 平均交付时间
- `dqn_时间戳_maxNumPkts.npy` / `dqn_时间戳_maxNumPkts_plot.png` - 最大队列长度
- `dqn_时间戳_avg_capac.npy` / `dqn_时间戳_avg_capac_plot.png` - 节点拥塞率
- `dqn_时间戳_avg_idle.npy` / `dqn_时间戳_avg_idle_plot.png` - 拒绝率
- `dqn_时间戳_avg_empty.npy` / `dqn_时间戳_avg_empty_plot.png` - 空节点百分比

**算法对比结果**（`plots/` 目录）：
- `dqn_test_avg_deliv.npy` / `dqn_test_avg_deliv_plot.png` - DQN 测试阶段平均交付时间
- `ddqn_test_avg_deliv.npy` / `ddqn_test_avg_deliv_plot.png` - DDQN 测试阶段平均交付时间
- `gat_ddqn_test_avg_deliv.npy` / `gat_ddqn_test_avg_deliv_plot.png` - GAT-DDQN 测试阶段平均交付时间
- `dqn_train_avg_deliv.npy` / `dqn_train_avg_deliv_plot.png` - DQN 训练过程平均交付时间
- 等等...

**对比数据**（`plots/comparison/` 目录）：
- 每个算法的测试和训练数据都会自动生成对应的图片文件

## 配置说明

### 网络配置（NETWORK）

- `number nodes`: 网络中的节点数量
- `edge degree`: 每个新节点连接的边数（Barabasi-Albert网络）
- `holding capacity`: 每个节点可以容纳的最大数据包数
- `sending capacity`: 每个节点每个时间步可以发送的最大数据包数
- `network_type`: 网络类型，可选 `"barabasi-albert"` 或 `"gnm_random"`

### DQN配置（DQN）

- `take_queue_size_as_input`: 是否将队列大小作为网络输入（0或1）
- `memory_batch_size`: 经验回放时采样的批次大小
- `memory_bank_size`: 经验回放缓冲区的最大容量
- `optimizer_learning_rate`: 优化器学习率
- `optimize_per_episode`: 是否限制每个时间步只优化一次（0或1）
- `use_ddqn`: 是否使用 DDQN（Double DQN）算法（0或1）
  - `0`: 使用标准 DQN
  - `1`: 使用 DDQN（减少过估计，通常性能更好）
- `use_gat`: 是否使用 GAT（Graph Attention Network）作为网络结构（0或1）
  - `0`: 使用标准全连接 DQN
  - `1`: 使用 GAT（图注意力网络，更好地利用网络拓扑结构）
  - **注意**：`use_gat=1` 时，建议同时设置 `use_ddqn=1` 以获得最佳性能（GAT-DDQN）

**提示**：除了在配置文件中设置，也可以通过命令行参数 `--algorithm` 或 `-a` 来指定算法，命令行参数会覆盖配置文件中的设置。

### 智能体配置（AGENT）

- `epsilon`: 初始探索率（0-1之间）
- `decay_epsilon_rate`: 探索率衰减系数
- `gamma_for_next_q_val`: 未来奖励折扣因子
- `use_random_sample_memory`: 使用随机采样（0或1）
- `use_most_recent_memory`: 使用最近经验采样（0或1）
- `use_priority_memory`: 使用优先级采样（0或1）

**注意**：三种采样方式只能选择一种，即三个参数之和必须为1。

### 仿真配置（Simulation）

- `training_episodes`: 训练轮数
- `max_allowed_time_step_per_episode`: 每轮训练的最大时间步数
- `num_time_step_to_update_target_network`: 更新目标网络的间隔（时间步数）
- `test_network_load_min/max/step_size`: 测试时的网络负载范围
- `test_trials_per_load`: 每个负载下的测试次数
- `learning_plot`: 是否生成训练过程图表（0或1）
- `test_diff_network_load_plot`: 是否生成测试结果图表（0或1）
- `plot_routing_network`: 是否生成网络可视化图像（0或1）

## 核心算法

### DQN架构

- **输入层**：节点one-hot编码 + 可选的队列大小信息
- **隐藏层**：两层全连接层，每层大小为 `2 * num_nodes`
- **输出层**：输出每个节点的Q值
- **激活函数**：Tanh

### 经验回放策略

1. **随机采样**：从经验池中随机采样
2. **最近经验采样**：采样最近的经验
3. **优先级采样**：根据TD误差的优先级采样

### 奖励函数

- 到达目标节点：`20 * num_nodes`（大奖励）
- 正常转发：基于目标节点队列长度和增长率的负奖励
- 无法到达目标：`-50`（惩罚）

## 输出指标说明

- **平均交付时间**：数据包从生成到到达目标节点的平均时间步数
- **最大队列长度**：网络中任意节点在任意时刻的最大队列长度
- **平均队列长度**：所有非空节点的平均队列长度
- **节点拥塞率**：达到最大容量的节点百分比
- **空节点百分比**：没有数据包的节点百分比
- **数据包空闲时间**：数据包被拒绝转发的次数比例

## 注意事项

1. **内存使用**：大型网络（节点数>1000）可能需要较大内存
2. **训练时间**：训练时间取决于网络大小、数据包数量和训练轮数
3. **GPU支持**：如果安装了CUDA版本的PyTorch，程序会自动使用GPU加速
4. **数据文件路径**：确保网络数据文件路径正确，特别是卫星网络数据

## 故障排除

### 常见问题

1. **"Error: All Nodes are Full"**
   - 原因：网络负载过高，所有节点队列已满
   - 解决：减少初始数据包数量或增加节点容量

2. **"Error: Check memory type!"**
   - 原因：经验回放策略配置错误
   - 解决：确保 `use_random_sample_memory` + `use_most_recent_memory` + `use_priority_memory` = 1

3. **找不到数据文件**
   - 原因：网络数据文件路径不正确
   - 解决：确保 `AER_data/` 目录存在于项目根目录，并且包含所需的 `result*.csv` 文件。代码已自动使用相对路径，无需手动配置。

4. **Gym/Gymnasium 警告**
   - 原因：使用了旧版本的 Gym 库
   - 解决：安装 `gymnasium`：`pip install gymnasium`。代码已自动兼容，优先使用 gymnasium，如果没有则回退到 gym。

5. **"AttributeError: module 'networkx' has no attribute 'to_numpy_matrix'"**
   - 原因：NetworkX 2.6+ 版本移除了 `to_numpy_matrix` 函数
   - 解决：代码已更新为使用 `to_numpy_array`，这是推荐的替代方法。如果仍有问题，可以降级 NetworkX：`pip install networkx<2.6`

6. **"TypeError: Population must be a sequence"**
   - 原因：NetworkX 2.x 中 `edges()` 返回 `EdgeView` 对象，不是列表
   - 解决：代码已更新，在使用 `random.sample()` 前将 `edges()` 转换为列表

7. **"IndexError: only integers, slices... are valid indices (got numpy.bool)"**
   - 原因：使用 `to_numpy_array` 后，numpy bool 数组不能直接用于 PyTorch tensor 索引
   - 解决：代码已更新，将 numpy bool 数组转换为 torch bool tensor 后再进行索引

## 扩展功能

- 可以修改 `our_env.py` 中的奖励函数来优化路由策略
- 可以添加新的网络拓扑类型
- 可以实现其他强化学习算法（如A3C等）进行对比

## 许可证

本项目仅供学习和研究使用。

## 联系方式

如有问题或建议，请通过项目仓库提交Issue。


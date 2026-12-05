# 66星独立射频链路时延模型

已实现于项目根目录 `physical_link_model.py`，并用当前 `AER_data/result1.csv`（66节点、用户确认单位为米）验证。它计算链路预算、传播时延、10kbit包的串行传输时延及理想速率；尚未替换主路由仿真的原时钟和调度方式。

参数见 `model_config.json`：

|参数|值|
|---|---|
|数据包长度|10000 bit（1250 byte）|
|每条链路的带宽|200 MHz|
|接收系统等效噪声温度|300 K|
|Boltzmann常数对数值|-228.6 dBW/(K·Hz)|
|载频|20 GHz|
|每颗卫星总发射功率上限|120 W|
|单束功率上限|60 W|
|卫星发射/接收天线增益|40/40 dBi|
|用户接收增益|50 dBi，仅保留给用户链路，不用于星间链路|
|额外损耗|0 dB，理想假设|
|速率效率|1，使用Shannon容量上界|

第一版把总功率在每颗星所有可用出链路间预留均分：`P=min(60,120/出度)` W。未启用链路的预留功率不自动重分配。每条链路独享200MHz，忽略互扰；这是可行的静态预算分配，不是功率优化器。

当前快照每颗星出度4，每条链路30W，全部预留总功率120W。共132条无向链路，导出为264条有向记录，以支持未来源节点出度不同时的非对称速率。

公式：

```text
k = 10^(-228.6/10)
N = k*T*B
FSPL_dB = 20*log10(4*pi*f*d/c)
Pr_dBW = 10*log10(Ptx_W) + Gtx_dBi + Grx_dBi - FSPL_dB - extra_loss_dB
SNR_dB = Pr_dBW - 10*log10(N)
R_bps = efficiency * B * log2(1 + 10^(SNR_dB/10))
t_prop_s = d/c
t_tx_s = packet_bits/R_bps
t_base_link_s = t_prop_s + t_tx_s
```

噪声功率约 `8.2823e-13 W = -120.8185 dBW = -90.8185 dBm`。基于当前快照，传播时延2.196～18.726ms，串行传输时延3.693～6.791μs，基础链路时延2.200～18.733ms，理想速率1.472～2.707Gbit/s。高于200Mbit/s不矛盾：200MHz是频谱带宽，bit/s还取决于信噪比和频谱效率；此处是理论上界，不是承诺的硬件有效速率。

例如1000km距离、源节点4条出链路时，每束30W，SNR约37.121dB，理论速率2.466Gbit/s；传播3.335641ms、串行传输4.054586μs，合计3.339696ms，不含队列及节点处理。

文件：

- `result1_physical/directed_links.csv`：每条有向链路的距离、功率、损耗、SNR、速率和时延。
- `result1_physical/node_power_budget.csv`：逐节点功率预算校验。
- `result1_physical/propagation_delay_s.csv`：传播时延矩阵，单位秒。
- `result1_physical/transmission_delay_s.csv`：串行传输时延矩阵，单位秒。
- `result1_physical/base_link_delay_s.csv`：两者之和，单位秒。
- `result1_physical/rate_bps.csv`：速率矩阵，单位bit/s。
- `result1_physical/summary.json`：输入哈希、参数、范围及所有假设。
- `validation.json`、`verify_model.py`：单位、功率、距离/包长/带宽变化、收发增益分离等验证。原始距离CSV未修改。

矩阵的无链路位置为0。这些以秒计的结果**不能直接替换原距离CSV**交给旧的`>1`拓扑判断，否则毫秒级数值会被误认为无链路。

在项目根目录重新导出到一个不存在的新目录：

```powershell
python physical_link_model.py --matrix AER_data/result1.csv --config runs/physical_delay_66_20261130/model_config.json --output runs/physical_delay_66_20261130/result1_repeat --expected-nodes 66
```

要完整接入路由环境，还需配套完成：

1. 保留CSV距离，停止用随机数和正弦波覆盖物理链路时延；动态距离需按快照的物理采样间隔更新。
2. 以秒维护发送开始、发送结束和到达时间。发射机只在`t_tx`内忙碌，不能把`t_prop`全部算成发射占用，否则吞吐量会被严重低估。
3. 在实际到达目的节点时记录交付，端到端时延直接用到达时间减生成时间；排队等待只计一次。
4. 从实际速率、包长及调度周期推导服务能力，或明确旧的发送容量代表额外处理限制，不能继续把任意“20包/步”当作带宽。
5. 实测吞吐量用`delivered_packets*10000/elapsed_seconds/1e6`换算Mbps；更新CSV单位、GAT时延归一化和奖励尺度。

模块提供`transmission_times()`明确区分发射机空闲时间和到达时间，提供`throughput_mbps()`完成物理单位换算。完整路由环境仍需上述配套改造后才能报告物理端到端时延和Mbps。

依据：[NIST SI常数](https://www.nist.gov/pml/special-publication-330/sp-330-section-2)、[热噪声与系统噪声温度](https://docs.spacetime.aalyria.com/data_model/sources_of_noise/index.html)、[Shannon容量公式示例](https://in.mathworks.com/help/antenna/ref/propagationdata.html)。

# 铱星 TLE 连续快照

根据用户提供的 `iridium66_selected.tle` 中 66 颗卫星的轨道根数，用 SGP4/WGS72 推算连续位置，再生成星间几何候选链路距离矩阵。没有人工重新设置轨道；这属于基于所给 TLE 的轨道预测，不是实测轨迹，也没有独立核验 TLE 发布来源。

## 时间与文件

- 起点：2026-11-24 01:21:00 UTC（北京时间 09:21:00）。默认取全部 TLE 中最新历元之后的第一个整分钟。
- 终点：2026-11-24 02:21:00 UTC（北京时间 10:21:00）。
- 间隔 120 秒，覆盖 3600 秒，包含两端，共 31 份快照。
- `AER_data/result1.csv` 对应 0 秒，`result2.csv` 对应 120 秒，依次至 `result31.csv` 对应 3600 秒。
- 每份矩阵 66×66，无表头，单位为米。矩阵对称，0 表示无候选链路或对角线。
- `node_mapping.csv` 固定记录节点编号、卫星名、NORAD ID 和各自 TLE 历元。节点顺序沿用输入文件顺序，不能直接套用旧 66 星数据的编号解释。
- `snapshot_index.csv` 记录每份快照的 UTC 时间、链路数、度数、连通分量数和 SHA256。
- `states_teme.npz` 保存 `elapsed_seconds`、`positions_m`、`velocities_m_s`、`norad_ids`、`start_utc` 和 `coordinate_frame`。位置与速度数组均为 `(31, 66, 3)`，采用 TEME 坐标系；没有转换为经纬度或地固坐标。
- `source.tle` 为输入文件副本；`metadata.json` 记录数据来源、参数和假设。
- `snapshot_changes.csv` 记录相邻快照的新增/消失链路和距离变化数。
- `validation.json` 记录全部 31 份矩阵的独立核对结果。
- 原先的 10 秒间隔数据保留在同级目录 `AER_data_iridium66_tle_10s_backup_20261201`；120 秒间隔、覆盖 10 分钟的版本保留在 `AER_data_iridium66_tle_120s_10min_backup_20261201`。扩展后一小时前 10 分钟的 6 份 CSV 与前一版本逐字节一致。

## 链路模型的含义

对全部卫星对计算欧氏距离。两星间直线段到地心的最小距离不小于 `6,378,135 + 80,000` 米，且星间距离不超过 5,000 km 时，保留为一条无向候选链路。

5,000 km 距离上限和 80 km 球形地球净空均为本次仿真设定，不是 TLE 中的参数。候选图没有施加四终端/四邻居限制、轨道面连接约束、反向接缝限制、极区切换规则、天线指向或通信链路预算，因此不能称为铱星实际启用的通信拓扑。

生成结果：每份快照 304—317 条无向候选链路，节点度数范围 6—15，全部连通。`result1 → result2` 新增 17 条、消失 15 条链路；保留链路中 292 条距离发生变化。

## 重新生成

依赖 `numpy` 和 `sgp4`。在项目根目录执行以下命令会写入另一个新目录：

```powershell
python AER_data_iridium66_tle/generate_csv.py --tle AER_data_iridium66_tle/source.tle --output AER_data_iridium66_tle_rerun --interval-seconds 120 --duration-seconds 3600
```

可用 `--start-utc 2026-11-24T01:21:00Z` 指定起点，也可用 `--max-range-km` 和 `--clearance-km` 改变候选链路规则。脚本拒绝覆盖已存在的输出 `AER_data` 目录。

每 120 秒使用同一份输入 TLE 传播到相应时刻，未重新获取或生成新的 TLE。

## GIF 动图

`iridium66_120s_1hour.gif` 为 1512×1400 像素、31 帧的循环动图，每帧播放 700 ms，完整播放 21.7 秒，对应一小时仿真时间。包含深色太空背景、高清明亮地球、荧光绿卫星圆点及圆圈内编号，逐帧标注时间和候选链路增减数。地球遮挡背面卫星与链路，因此每帧看到的节点少于 66 个。

地球纹理来自 NASA Blue Marble 2004 年 11 月合成底图，并非 TLE 日期当天的卫星影像。`earth_texture_day.jpg` 保留 5400×2700 原始纹理，`earth_texture.json` 为较低分辨率回退版本。GIF 采用统一 256 色调色板；静态预览 `iridium66_1hour_preview.png` 保留完整 RGB 色彩。`gif_manifest.json` 保存播放设置和每帧统计。

在项目根目录重新渲染 GIF（依赖 numpy、sgp4、matplotlib、Pillow）可执行：

```powershell
python AER_data_iridium66_tle/render_gif.py
```

可用 `--frame-ms 1000` 将每帧播放时间改为 1 秒，或用 `--preview` 只渲染首帧。渲染会更新同名 GIF/预览文件，不改变 CSV 或 TLE。

本次只生成数据与动图，主路由程序仍按原配置读取数据。已有 `satellite_graphy.py` 只取大于 1 的元素连边，既不会自动切换这 31 份快照，也不会把距离作为时延使用。

SGP4 方法与坐标说明：https://github.com/brandon-rhodes/python-sgp4

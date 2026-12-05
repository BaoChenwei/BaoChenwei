#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
从CSV文件比较多个算法的脚本
可以读取已有的CSV文件，生成算法对比图表
"""

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
import numpy as np
import argparse
import os
import glob
import sys
from datetime import datetime
from pathlib import Path
matplotlib.use('Agg')  # 非交互式后端

if sys.platform == 'win32':
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300

# 算法颜色和标记配置
ALGORITHM_STYLES = {
    'DQN': {'color': '#1f77b4', 'marker': 'o', 'name': 'DQN'},
    'DDQN': {'color': '#2ca02c', 'marker': 's', 'name': 'DDQN'},
    'DUELING-DDQN': {'color': '#ff7f0e', 'marker': 'D', 'name': 'Dueling-DDQN'},
    'GAT-DUELING-DDQN': {'color': '#9467bd', 'marker': 'P', 'name': 'GAT-Dueling-DDQN'},
    'GAT-DDQN': {'color': '#d62728', 'marker': '^', 'name': 'GAT-DDQN'},
    'default': {'color': '#ff7f0e', 'marker': 'd', 'name': 'Unknown'}
}


def extract_algorithm_name(filename):
    """
    从文件名提取算法名称
    
    参数:
        filename: CSV文件名
    返回:
        算法名称
    """
    # 移除路径和扩展名
    basename = os.path.basename(filename).replace('.csv', '')
    
    # 尝试从文件名中提取算法名
    # 格式可能是: DQN_20240101_1200.csv 或 training_results_DQN_20240101_1200.csv
    if 'training_results_' in basename:
        basename = basename.replace('training_results_', '')
    
    # 分割文件名，第一部分应该是算法名
    parts = basename.split('_')
    if len(parts) > 0:
        alg_name = parts[0]
        # 处理特殊名称
        if alg_name.upper() in ['GAT', 'GATDDQN']:
            return 'GAT_DDQN'
        return alg_name.upper()
    
    return 'Unknown'


def extract_timestamp(filename):
    """
    从文件名提取时间戳
    
    参数:
        filename: CSV文件名
    返回:
        时间戳字符串（格式：YYYYMMDD_HHMM）
    """
    basename = os.path.basename(filename).replace('.csv', '')
    
    # 移除 training_results_ 前缀
    if 'training_results_' in basename:
        basename = basename.replace('training_results_', '')
    
    # 查找时间戳模式 YYYYMMDD_HHMM
    import re
    pattern = r'(\d{8}_\d{4})'
    match = re.search(pattern, basename)
    if match:
        return match.group(1)
    
    # 如果没有找到，使用当前时间
    return datetime.now().strftime("%Y%m%d_%H%M")


def plot_load_comparison(dataframes, alg_info, output_dir, timestamp):
    """Plot per-trial test data; never treat episode CSVs as load tests."""
    if len(dataframes) < 2:
        print('警告: 不同负载对比至少需要两个测试 CSV')
        return []
    outputs = []
    metrics = [
        ('Avg_Delivery_Time', '平均端到端时延（时间步）',
         '不同负载下的平均端到端时延', 'comparison_test_end_to_end_delay'),
        ('Throughput_Packets_Per_Step', '吞吐量（包/仿真时间步）',
         '不同负载下的吞吐量', 'comparison_test_throughput'),
    ]
    for column, ylabel, title, stem in metrics:
        fig, ax = plt.subplots(figsize=(12, 7))
        plotted = False
        for key, original in dataframes.items():
            df = original.copy()
            if column not in df and column == 'Throughput_Packets_Per_Step':
                if {'Delivered_Packets', 'Time_Steps'}.issubset(df.columns):
                    elapsed = pd.to_numeric(df['Time_Steps'], errors='raise')
                    if (elapsed <= 0).any():
                        raise ValueError('Test Time_Steps must be positive')
                    df[column] = pd.to_numeric(df['Delivered_Packets'], errors='raise') / elapsed
            if column not in df:
                print(f"  跳过 {alg_info[key]['file']}: 没有 {column}")
                continue
            df['Network_Load'] = pd.to_numeric(df['Network_Load'], errors='raise')
            df[column] = pd.to_numeric(df[column], errors='raise')
            df = df[np.isfinite(df['Network_Load']) & np.isfinite(df[column])]
            if df.empty:
                continue
            grouped = df.groupby('Network_Load', sort=True)[column]
            mean = grouped.mean()
            std = grouped.std(ddof=0).fillna(0)
            info = alg_info[key]
            ax.plot(mean.index, mean.values, color=info['color'], marker=info['marker'],
                    markersize=5, linewidth=2, label=info['name'], alpha=0.8)
            ax.fill_between(mean.index.to_numpy(), (mean-std).to_numpy(), (mean+std).to_numpy(),
                            color=info['color'], alpha=0.15)
            plotted = True
        if not plotted:
            plt.close(fig)
            continue
        ax.set_xlabel('网络负载（初始数据包数量）', fontsize=12)
        ax.set_ylabel(ylabel, fontsize=12)
        ax.set_title(title+'（均值 ± 1 标准差）', fontsize=14, fontweight='bold')
        ax.legend(loc='best', fontsize=11, frameon=True, fancybox=True, shadow=True)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.tick_params(direction='in')
        fig.tight_layout()
        path = os.path.join(output_dir, f'{stem}_{timestamp}.png')
        fig.savefig(path, dpi=300, bbox_inches='tight')
        plt.close(fig)
        outputs.append(path)
        print(f'  ✓ 负载测试对比图已保存: {os.path.basename(path)}')
    return outputs


def plot_comparison_from_csv(csv_files, output_dir='plots/comparison/', timestamp=None):
    """
    从CSV文件生成算法对比图表
    
    参数:
        csv_files: CSV文件路径列表
        output_dir: 输出目录
        timestamp: 时间戳（用于文件命名，精确到分钟）
    """
    if timestamp is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 读取所有CSV文件
    dataframes = {}
    alg_info = {}
    
    print(f"\n正在读取 {len(csv_files)} 个CSV文件...")
    for csv_file in csv_files:
        try:
            df = pd.read_csv(csv_file)
            if df.empty:
                print(f"  警告: {csv_file} 文件为空，跳过")
                continue
            
            alg_name = extract_algorithm_name(csv_file)
            file_timestamp = extract_timestamp(csv_file)
            
            # 如果算法名已存在，添加时间戳区分
            key = alg_name
            if key in dataframes:
                key = f"{alg_name}_{file_timestamp}"
                suffix = 2
                while key in dataframes:
                    key = f'{alg_name}_{file_timestamp}_{suffix}'
                    suffix += 1
            
            dataframes[key] = df
            alg_info[key] = {
                'name': ALGORITHM_STYLES.get(alg_name, ALGORITHM_STYLES['default'])['name'],
                'color': ALGORITHM_STYLES.get(alg_name, ALGORITHM_STYLES['default'])['color'],
                'marker': ALGORITHM_STYLES.get(alg_name, ALGORITHM_STYLES['default'])['marker'],
                'file': os.path.basename(csv_file)
            }
            
            print(f"  ✓ {alg_info[key]['name']}: {len(df)} 个数据点 ({os.path.basename(csv_file)})")
            
        except Exception as e:
            print(f"  错误: 无法读取 {csv_file}: {e}")
            continue
    
    test_frames, train_frames = {}, {}
    for key, df in dataframes.items():
        if 'Network_Load' in df.columns:
            selected = df if 'Phase' not in df else df[df['Phase'].str.lower().eq('test')]
            if not selected.empty:
                test_frames[key] = selected
        if 'Episode' in df.columns:
            selected = df if 'Phase' not in df else df[df['Phase'].str.lower().eq('train')]
            if not selected.empty:
                train_frames[key] = selected
    if test_frames:
        plot_load_comparison(test_frames, alg_info, output_dir, timestamp)
    else:
        print('提示: 未发现含 Network_Load 的测试记录，无法从训练 CSV 绘制不同负载的时延/吞吐量图。')
    dataframes = train_frames
    if not dataframes:
        return
    if len(dataframes) == 1:
        print("警告: 只有一个算法，无法生成对比图")
        return
    
    print(f"\n正在生成对比图表（时间戳: {timestamp}）...")
    
    # 1. 平均交付时间对比（训练过程）
    fig, ax = plt.subplots(figsize=(12, 7))
    for key, df in dataframes.items():
        if 'Avg_Delivery_Time' not in df.columns:
            continue
        info = alg_info[key]
        ax.plot(df['Episode'], df['Avg_Delivery_Time'], 
               color=info['color'], marker=info['marker'], 
               markersize=5, markevery=max(1, len(df)//30), 
               linewidth=2, label=info['name'], alpha=0.8)
    
    ax.set_xlabel('训练轮次 (Episode)', fontsize=12)
    ax.set_ylabel('平均交付时间 (时间步)', fontsize=12)
    ax.set_title('算法对比：平均交付时间（训练过程）', fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=11, frameon=True, fancybox=True, shadow=True)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.tick_params(direction='in')
    plt.tight_layout()
    output_path = os.path.join(output_dir, f"comparison_avg_delivery_time_{timestamp}.png")
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ 平均交付时间对比图已保存: {os.path.basename(output_path)}")
    
    # 2. 最大队列长度对比
    fig, ax = plt.subplots(figsize=(12, 7))
    for key, df in dataframes.items():
        if 'Max_Queue_Length' not in df.columns:
            continue
        info = alg_info[key]
        ax.plot(df['Episode'], df['Max_Queue_Length'], 
               color=info['color'], marker=info['marker'], 
               markersize=5, markevery=max(1, len(df)//30), 
               linewidth=2, label=info['name'], alpha=0.8)
    
    ax.set_xlabel('训练轮次 (Episode)', fontsize=12)
    ax.set_ylabel('最大队列长度', fontsize=12)
    ax.set_title('算法对比：最大队列长度（训练过程）', fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=11, frameon=True, fancybox=True, shadow=True)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.tick_params(direction='in')
    plt.tight_layout()
    output_path = os.path.join(output_dir, f"comparison_max_queue_length_{timestamp}.png")
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ 最大队列长度对比图已保存: {os.path.basename(output_path)}")
    
    # 3. 平均队列长度对比
    fig, ax = plt.subplots(figsize=(12, 7))
    for key, df in dataframes.items():
        if 'Avg_Queue_Length' not in df.columns:
            continue
        info = alg_info[key]
        ax.plot(df['Episode'], df['Avg_Queue_Length'], 
               color=info['color'], marker=info['marker'], 
               markersize=5, markevery=max(1, len(df)//30), 
               linewidth=2, label=info['name'], alpha=0.8)
    
    ax.set_xlabel('训练轮次 (Episode)', fontsize=12)
    ax.set_ylabel('平均队列长度', fontsize=12)
    ax.set_title('算法对比：平均队列长度（训练过程）', fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=11, frameon=True, fancybox=True, shadow=True)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.tick_params(direction='in')
    plt.tight_layout()
    output_path = os.path.join(output_dir, f"comparison_avg_queue_length_{timestamp}.png")
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ 平均队列长度对比图已保存: {os.path.basename(output_path)}")
    
    # 4. 节点拥塞率对比
    fig, ax = plt.subplots(figsize=(12, 7))
    for key, df in dataframes.items():
        if 'Node_Congestion_Rate' not in df.columns:
            continue
        info = alg_info[key]
        ax.plot(df['Episode'], df['Node_Congestion_Rate'], 
               color=info['color'], marker=info['marker'], 
               markersize=5, markevery=max(1, len(df)//30), 
               linewidth=2, label=info['name'], alpha=0.8)
    
    ax.set_xlabel('训练轮次 (Episode)', fontsize=12)
    ax.set_ylabel('节点拥塞率 (%)', fontsize=12)
    ax.set_title('算法对比：节点拥塞率（训练过程）', fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=11, frameon=True, fancybox=True, shadow=True)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.tick_params(direction='in')
    plt.tight_layout()
    output_path = os.path.join(output_dir, f"comparison_node_congestion_{timestamp}.png")
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ 节点拥塞率对比图已保存: {os.path.basename(output_path)}")
    
    # 5. Epsilon衰减对比
    fig, ax = plt.subplots(figsize=(12, 7))
    for key, df in dataframes.items():
        if 'Epsilon' not in df.columns:
            continue
        info = alg_info[key]
        ax.plot(df['Episode'], df['Epsilon'], 
               color=info['color'], marker=info['marker'], 
               markersize=5, markevery=max(1, len(df)//30), 
               linewidth=2, label=info['name'], alpha=0.8)
    
    ax.set_xlabel('训练轮次 (Episode)', fontsize=12)
    ax.set_ylabel('Epsilon (探索率)', fontsize=12)
    ax.set_title('算法对比：Epsilon衰减', fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=11, frameon=True, fancybox=True, shadow=True)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.tick_params(direction='in')
    plt.tight_layout()
    output_path = os.path.join(output_dir, f"comparison_epsilon_{timestamp}.png")
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Epsilon衰减对比图已保存: {os.path.basename(output_path)}")
    
    # 6. 奖励差异对比（收敛性分析）
    fig, ax = plt.subplots(figsize=(12, 7))
    for key, df in dataframes.items():
        if 'Reward_Diff' not in df.columns:
            continue
        info = alg_info[key]
        # 处理Reward_Diff可能是字符串的情况
        reward_diff = df['Reward_Diff'].apply(
            lambda x: float(x) if isinstance(x, (int, float)) 
            else eval(str(x)) if isinstance(x, str) else 0
        )
        ax.plot(df['Episode'], reward_diff, 
               color=info['color'], marker=info['marker'], 
               markersize=5, markevery=max(1, len(df)//30), 
               linewidth=2, label=info['name'], alpha=0.8)
    
    ax.set_xlabel('训练轮次 (Episode)', fontsize=12)
    ax.set_ylabel('固定状态模型输出相对变化', fontsize=12)
    ax.set_title('算法对比：模型输出变化诊断', fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=11, frameon=True, fancybox=True, shadow=True)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.tick_params(direction='in')
    plt.tight_layout()
    output_path = os.path.join(output_dir, f"comparison_reward_diff_{timestamp}.png")
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ 奖励差异对比图已保存: {os.path.basename(output_path)}")
    
    for column, label in [('Total_Reward', '回合累计奖励'), ('Avg_Reward', '平均转发奖励')]:
        if not any(column in df.columns for df in dataframes.values()):
            continue
        fig, ax = plt.subplots(figsize=(10, 6))
        for key, df in dataframes.items():
            if column not in df.columns:
                continue  # Legacy Reward_Diff cannot reconstruct earned rewards.
            info = alg_info[key]
            ax.plot(df['Episode'], pd.to_numeric(df[column], errors='raise'),
                    color=info['color'], label=info['name'])
        ax.set(xlabel='Episode', ylabel=label, title=label)
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(output_dir, f'comparison_{column.lower()}_{timestamp}.png'), dpi=300)
        plt.close(fig)
    # 7. 综合对比图（2x3子图）
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle('算法性能综合对比', fontsize=16, fontweight='bold')
    
    metrics = [
        ('Avg_Delivery_Time', '平均交付时间 (时间步)', 0, 0),
        ('Max_Queue_Length', '最大队列长度', 0, 1),
        ('Avg_Queue_Length', '平均队列长度', 0, 2),
        ('Node_Congestion_Rate', '节点拥塞率 (%)', 1, 0),
        ('Epsilon', 'Epsilon (探索率)', 1, 1),
        ('Rejection_Rate', '拒绝率', 1, 2)
    ]
    
    for metric_name, metric_label, row, col in metrics:
        ax = axes[row, col]
        for key, df in dataframes.items():
            if metric_name not in df.columns:
                continue
            info = alg_info[key]
            ax.plot(df['Episode'], df[metric_name], 
                   color=info['color'], marker=info['marker'], 
                   markersize=3, markevery=max(1, len(df)//40), 
                   linewidth=1.5, label=info['name'], alpha=0.8)
        
        ax.set_xlabel('训练轮次 (Episode)', fontsize=10)
        ax.set_ylabel(metric_label, fontsize=10)
        ax.set_title(metric_label, fontsize=11, fontweight='bold')
        ax.legend(loc='best', fontsize=8, frameon=True)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.tick_params(direction='in')
    
    plt.tight_layout()
    output_path = os.path.join(output_dir, f"comparison_comprehensive_{timestamp}.png")
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ 综合对比图已保存: {os.path.basename(output_path)}")
    
    # 8. 生成统计摘要
    summary_path = os.path.join(output_dir, f"statistical_summary_{timestamp}.txt")
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write("="*80 + "\n")
        f.write("算法性能统计摘要\n")
        f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("="*80 + "\n\n")
        
        for key, df in dataframes.items():
            info = alg_info[key]
            f.write(f"\n{info['name']} (来源: {info['file']}):\n")
            f.write("-" * 40 + "\n")
            
            metrics_to_summarize = [
                ('Avg_Delivery_Time', '平均交付时间'),
                ('Max_Queue_Length', '最大队列长度'),
                ('Avg_Queue_Length', '平均队列长度'),
                ('Node_Congestion_Rate', '节点拥塞率 (%)'),
                ('Rejection_Rate', '拒绝率')
            ]
            
            for metric_name, metric_label in metrics_to_summarize:
                if metric_name in df.columns:
                    values = df[metric_name].values
                    mean_val = np.mean(values)
                    std_val = np.std(values)
                    min_val = np.min(values)
                    max_val = np.max(values)
                    final_val = values[-1] if len(values) > 0 else 0
                    
                    f.write(f"  {metric_label}:\n")
                    f.write(f"    最终值: {final_val:.4f}\n")
                    f.write(f"    平均值: {mean_val:.4f} ± {std_val:.4f}\n")
                    f.write(f"    范围: [{min_val:.4f}, {max_val:.4f}]\n")
        
        f.write("\n" + "="*80 + "\n")
    
    print(f"  ✓ 统计摘要已保存: {os.path.basename(summary_path)}")
    print(f"\n✓ 所有对比图表已生成完成！输出目录: {output_dir}")


def main():
    parser = argparse.ArgumentParser(
        description='从CSV文件比较多个算法的性能',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
示例:
  # 比较指定的CSV文件
  python compare_from_csv.py DQN_20240101_1200.csv DDQN_20240101_1200.csv GAT_DDQN_20240101_1200.csv
  
  # 使用通配符自动查找
  python compare_from_csv.py --pattern "*_20240101_*.csv"
  
  # 自动查找所有CSV文件
  python compare_from_csv.py --auto
  
  # 指定输出目录
  python compare_from_csv.py --auto --output my_comparison/

  # 比较同次实验的三种算法负载测试 CSV（图表默认保存在 plots/comparison/）
  python compare_from_csv.py DQN_test_时间戳.csv DDQN_test_时间戳.csv GAT+DDQN_test_时间戳.csv
        '''
    )
    
    parser.add_argument('files', nargs='*', help='CSV文件路径（支持通配符）')
    parser.add_argument('--pattern', '-p', help='文件匹配模式（如: "*_20240101_*.csv"）')
    parser.add_argument('--auto', '-a', action='store_true', 
                       help='自动查找所有 CSV 文件（匹配模式: *_*.csv）')
    parser.add_argument('--output', '-o', default='plots/comparison/', 
                       help='输出目录（默认: plots/comparison/）')
    parser.add_argument('--timestamp', '-t', help='时间戳（格式: YYYYMMDD_HHMM），默认使用当前时间')
    
    args = parser.parse_args()
    
    # 收集CSV文件
    csv_files = []
    
    if args.auto:
        # 自动模式：查找所有CSV文件
        csv_files = glob.glob('*_*.csv')
        if len(csv_files) == 0:
            print("错误: 未找到任何 CSV 文件")
            sys.exit(1)
        print(f"自动找到 {len(csv_files)} 个CSV文件:")
        for f in csv_files:
            print(f"  - {f}")
    elif args.pattern:
        # 使用指定模式
        csv_files = glob.glob(args.pattern)
        if len(csv_files) == 0:
            print(f"错误: 未找到匹配模式 '{args.pattern}' 的文件")
            sys.exit(1)
    elif args.files:
        # 处理指定的文件
        expanded_files = []
        for pattern in args.files:
            if '*' in pattern or '?' in pattern:
                expanded_files.extend(glob.glob(pattern))
            else:
                if os.path.exists(pattern):
                    expanded_files.append(pattern)
                else:
                    print(f"警告: 文件不存在: {pattern}")
        csv_files = expanded_files
    else:
        parser.print_help()
        sys.exit(1)
    
    if not csv_files:
        print("错误: 没有有效的CSV文件")
        sys.exit(1)
    
    # 确定时间戳
    timestamp = args.timestamp
    if timestamp is None:
        # 尝试从第一个文件名提取时间戳
        timestamp = extract_timestamp(csv_files[0])
    
    # 生成对比图
    plot_comparison_from_csv(csv_files, args.output, timestamp)


if __name__ == '__main__':
    main()


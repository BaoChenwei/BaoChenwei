#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
训练结果绘图脚本
支持单个算法的图表和多个算法的对比图
"""

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
import argparse
import os
import glob
import sys
from pathlib import Path
matplotlib.use('Agg')  # 非交互式后端

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def plot_single_algorithm(csv_file, output_dir='plots/training/'):
    """
    绘制单个算法的训练结果图表
    
    参数:
        csv_file: CSV文件路径
        output_dir: 输出目录
    """
    try:
        # 读取CSV文件
        df = pd.read_csv(csv_file)
        
        if df.empty:
            print(f"警告: {csv_file} 文件为空")
            return
        
        # 创建输出目录
        os.makedirs(output_dir, exist_ok=True)
        
        # 从文件名提取算法名称和时间戳
        filename = os.path.basename(csv_file)
        if 'training_results_' in filename:
            parts = filename.replace('training_results_', '').replace('.csv', '').split('_')
            alg_name = parts[0] if len(parts) > 0 else 'Unknown'
            timestamp = '_'.join(parts[1:]) if len(parts) > 1 else ''
        else:
            alg_name = 'Unknown'
            timestamp = ''
        
        print(f"正在绘制 {alg_name} 的训练结果...")
        print(f"  数据点数量: {len(df)}")
        
        # 1. 平均交付时间
        metric_col = 'Avg_Delivery_Time' if 'Avg_Delivery_Time' in df.columns else 'Avg_Inference_Time'
        plt.figure(figsize=(12, 6))
        plt.plot(df['Episode'], df[metric_col], 'b-o', markersize=4, linewidth=1.5, alpha=0.7)
        plt.title(f'{alg_name} - 平均交付时间随训练轮次的变化', fontsize=14, fontweight='bold')
        plt.xlabel('训练轮次 (Episode)', fontsize=12)
        plt.ylabel('平均交付时间 (时间步)', fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        output_path = os.path.join(output_dir, f'{alg_name}_avg_delivery_time_{timestamp}.png')
        plt.savefig(output_path, dpi=300)
        plt.close()
        print(f"  ✓ 平均交付时间图已保存: {output_path}")
        
        # 2. 最大队列长度
        plt.figure(figsize=(12, 6))
        plt.plot(df['Episode'], df['Max_Queue_Length'], 'r-s', markersize=4, linewidth=1.5, alpha=0.7)
        plt.title(f'{alg_name} - 最大队列长度随训练轮次的变化', fontsize=14, fontweight='bold')
        plt.xlabel('训练轮次 (Episode)', fontsize=12)
        plt.ylabel('最大队列长度', fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        output_path = os.path.join(output_dir, f'{alg_name}_max_queue_length_{timestamp}.png')
        plt.savefig(output_path, dpi=300)
        plt.close()
        print(f"  ✓ 最大队列长度图已保存: {output_path}")
        
        # 3. 平均队列长度
        plt.figure(figsize=(12, 6))
        plt.plot(df['Episode'], df['Avg_Queue_Length'], 'g-^', markersize=4, linewidth=1.5, alpha=0.7)
        plt.title(f'{alg_name} - 平均队列长度随训练轮次的变化', fontsize=14, fontweight='bold')
        plt.xlabel('训练轮次 (Episode)', fontsize=12)
        plt.ylabel('平均队列长度', fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        output_path = os.path.join(output_dir, f'{alg_name}_avg_queue_length_{timestamp}.png')
        plt.savefig(output_path, dpi=300)
        plt.close()
        print(f"  ✓ 平均队列长度图已保存: {output_path}")
        
        # 4. 节点拥塞率
        plt.figure(figsize=(12, 6))
        plt.plot(df['Episode'], df['Node_Congestion_Rate'], 'm-d', markersize=4, linewidth=1.5, alpha=0.7)
        plt.title(f'{alg_name} - 节点拥塞率随训练轮次的变化', fontsize=14, fontweight='bold')
        plt.xlabel('训练轮次 (Episode)', fontsize=12)
        plt.ylabel('节点拥塞率 (%)', fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        output_path = os.path.join(output_dir, f'{alg_name}_node_congestion_{timestamp}.png')
        plt.savefig(output_path, dpi=300)
        plt.close()
        print(f"  ✓ 节点拥塞率图已保存: {output_path}")
        
        # 5. Epsilon衰减
        plt.figure(figsize=(12, 6))
        plt.plot(df['Episode'], df['Epsilon'], 'c-*', markersize=4, linewidth=1.5, alpha=0.7)
        plt.title(f'{alg_name} - Epsilon (探索率) 衰减曲线', fontsize=14, fontweight='bold')
        plt.xlabel('训练轮次 (Episode)', fontsize=12)
        plt.ylabel('Epsilon', fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        output_path = os.path.join(output_dir, f'{alg_name}_epsilon_{timestamp}.png')
        plt.savefig(output_path, dpi=300)
        plt.close()
        print(f"  ✓ Epsilon衰减图已保存: {output_path}")
        
        # 6. 奖励差异
        if 'Reward_Diff' in df.columns:
            plt.figure(figsize=(12, 6))
            # Reward_Diff可能是列表格式，需要处理
            reward_diff = df['Reward_Diff'].apply(lambda x: float(x) if isinstance(x, (int, float)) else eval(str(x)) if isinstance(x, str) else 0)
            plt.plot(df['Episode'], reward_diff, 'orange', marker='o', markersize=4, linewidth=1.5, alpha=0.7)
            plt.title(f'{alg_name} - 奖励差异范数随训练轮次的变化', fontsize=14, fontweight='bold')
            plt.xlabel('训练轮次 (Episode)', fontsize=12)
            plt.ylabel('奖励差异范数', fontsize=12)
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            output_path = os.path.join(output_dir, f'{alg_name}_reward_diff_{timestamp}.png')
            plt.savefig(output_path, dpi=300)
            plt.close()
            print(f"  ✓ 奖励差异图已保存: {output_path}")
        
        # 7. 综合指标图（子图）
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        fig.suptitle(f'{alg_name} - 训练过程综合指标', fontsize=16, fontweight='bold')
        
        # 平均交付时间
        axes[0, 0].plot(df['Episode'], df['Avg_Delivery_Time'], 'b-o', markersize=3, linewidth=1)
        axes[0, 0].set_title('平均交付时间', fontsize=12)
        axes[0, 0].set_xlabel('Episode')
        axes[0, 0].set_ylabel('时间步')
        axes[0, 0].grid(True, alpha=0.3)
        
        # 最大队列长度
        axes[0, 1].plot(df['Episode'], df['Max_Queue_Length'], 'r-s', markersize=3, linewidth=1)
        axes[0, 1].set_title('最大队列长度', fontsize=12)
        axes[0, 1].set_xlabel('Episode')
        axes[0, 1].set_ylabel('队列长度')
        axes[0, 1].grid(True, alpha=0.3)
        
        # 平均队列长度
        axes[0, 2].plot(df['Episode'], df['Avg_Queue_Length'], 'g-^', markersize=3, linewidth=1)
        axes[0, 2].set_title('平均队列长度', fontsize=12)
        axes[0, 2].set_xlabel('Episode')
        axes[0, 2].set_ylabel('队列长度')
        axes[0, 2].grid(True, alpha=0.3)
        
        # 节点拥塞率
        axes[1, 0].plot(df['Episode'], df['Node_Congestion_Rate'], 'm-d', markersize=3, linewidth=1)
        axes[1, 0].set_title('节点拥塞率', fontsize=12)
        axes[1, 0].set_xlabel('Episode')
        axes[1, 0].set_ylabel('百分比 (%)')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Epsilon
        axes[1, 1].plot(df['Episode'], df['Epsilon'], 'c-*', markersize=3, linewidth=1)
        axes[1, 1].set_title('Epsilon (探索率)', fontsize=12)
        axes[1, 1].set_xlabel('Episode')
        axes[1, 1].set_ylabel('Epsilon')
        axes[1, 1].grid(True, alpha=0.3)
        
        # 拒绝率
        if 'Rejection_Rate' in df.columns:
            axes[1, 2].plot(df['Episode'], df['Rejection_Rate'], 'orange', marker='o', markersize=3, linewidth=1)
            axes[1, 2].set_title('拒绝率', fontsize=12)
            axes[1, 2].set_xlabel('Episode')
            axes[1, 2].set_ylabel('拒绝率')
            axes[1, 2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        output_path = os.path.join(output_dir, f'{alg_name}_comprehensive_{timestamp}.png')
        plt.savefig(output_path, dpi=300)
        plt.close()
        print(f"  ✓ 综合指标图已保存: {output_path}")
        
        print(f"\n✓ {alg_name} 的所有图表已生成完成！")
        
    except Exception as e:
        print(f"错误: 无法处理文件 {csv_file}")
        print(f"详细信息: {e}")
        import traceback
        traceback.print_exc()


def plot_comparison(csv_files, output_dir='plots/comparison/'):
    """
    绘制多个算法的对比图表
    
    参数:
        csv_files: CSV文件路径列表
        output_dir: 输出目录
    """
    try:
        # 创建输出目录
        os.makedirs(output_dir, exist_ok=True)
        
        # 读取所有CSV文件
        dataframes = {}
        alg_names = []
        
        for csv_file in csv_files:
            try:
                df = pd.read_csv(csv_file)
                if df.empty:
                    print(f"警告: {csv_file} 文件为空，跳过")
                    continue
                
                # 从文件名提取算法名称
                filename = os.path.basename(csv_file)
                if 'training_results_' in filename:
                    parts = filename.replace('training_results_', '').replace('.csv', '').split('_')
                    alg_name = parts[0] if len(parts) > 0 else 'Unknown'
                else:
                    alg_name = filename.replace('.csv', '')
                
                dataframes[alg_name] = df
                alg_names.append(alg_name)
                print(f"  已加载: {alg_name} ({len(df)} 个数据点)")
            except Exception as e:
                print(f"警告: 无法读取 {csv_file}: {e}")
                continue
        
        if len(dataframes) == 0:
            print("错误: 没有可用的数据文件")
            return
        
        if len(dataframes) == 1:
            print("警告: 只有一个算法，将绘制单个算法图表")
            plot_single_algorithm(csv_files[0], output_dir)
            return
        
        print(f"\n正在生成 {len(dataframes)} 个算法的对比图表...")
        
        # 定义颜色和标记
        colors = ['blue', 'green', 'red', 'orange', 'purple', 'brown', 'pink', 'gray']
        markers = ['o', 's', '^', 'd', '*', 'v', 'p', 'h']
        
        # 1. 平均交付时间对比
        plt.figure(figsize=(14, 7))
        for idx, (alg_name, df) in enumerate(dataframes.items()):
            color = colors[idx % len(colors)]
            marker = markers[idx % len(markers)]
            plt.plot(df['Episode'], df['Avg_Delivery_Time'], 
                    color=color, marker=marker, markersize=5, linewidth=2, 
                    label=alg_name, alpha=0.8)
        plt.title('算法对比：平均交付时间', fontsize=16, fontweight='bold')
        plt.xlabel('训练轮次 (Episode)', fontsize=12)
        plt.ylabel('平均交付时间 (时间步)', fontsize=12)
        plt.legend(fontsize=10, loc='best')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        output_path = os.path.join(output_dir, 'comparison_avg_delivery_time.png')
        plt.savefig(output_path, dpi=300)
        plt.close()
        print(f"  ✓ 平均交付时间对比图已保存: {output_path}")
        
        # 2. 最大队列长度对比
        plt.figure(figsize=(14, 7))
        for idx, (alg_name, df) in enumerate(dataframes.items()):
            color = colors[idx % len(colors)]
            marker = markers[idx % len(markers)]
            plt.plot(df['Episode'], df['Max_Queue_Length'], 
                    color=color, marker=marker, markersize=5, linewidth=2, 
                    label=alg_name, alpha=0.8)
        plt.title('算法对比：最大队列长度', fontsize=16, fontweight='bold')
        plt.xlabel('训练轮次 (Episode)', fontsize=12)
        plt.ylabel('最大队列长度', fontsize=12)
        plt.legend(fontsize=10, loc='best')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        output_path = os.path.join(output_dir, 'comparison_max_queue_length.png')
        plt.savefig(output_path, dpi=300)
        plt.close()
        print(f"  ✓ 最大队列长度对比图已保存: {output_path}")
        
        # 3. 平均队列长度对比
        plt.figure(figsize=(14, 7))
        for idx, (alg_name, df) in enumerate(dataframes.items()):
            color = colors[idx % len(colors)]
            marker = markers[idx % len(markers)]
            plt.plot(df['Episode'], df['Avg_Queue_Length'], 
                    color=color, marker=marker, markersize=5, linewidth=2, 
                    label=alg_name, alpha=0.8)
        plt.title('算法对比：平均队列长度', fontsize=16, fontweight='bold')
        plt.xlabel('训练轮次 (Episode)', fontsize=12)
        plt.ylabel('平均队列长度', fontsize=12)
        plt.legend(fontsize=10, loc='best')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        output_path = os.path.join(output_dir, 'comparison_avg_queue_length.png')
        plt.savefig(output_path, dpi=300)
        plt.close()
        print(f"  ✓ 平均队列长度对比图已保存: {output_path}")
        
        # 4. Epsilon衰减对比
        plt.figure(figsize=(14, 7))
        for idx, (alg_name, df) in enumerate(dataframes.items()):
            color = colors[idx % len(colors)]
            marker = markers[idx % len(markers)]
            plt.plot(df['Episode'], df['Epsilon'], 
                    color=color, marker=marker, markersize=5, linewidth=2, 
                    label=alg_name, alpha=0.8)
        plt.title('算法对比：Epsilon (探索率) 衰减', fontsize=16, fontweight='bold')
        plt.xlabel('训练轮次 (Episode)', fontsize=12)
        plt.ylabel('Epsilon', fontsize=12)
        plt.legend(fontsize=10, loc='best')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        output_path = os.path.join(output_dir, 'comparison_epsilon.png')
        plt.savefig(output_path, dpi=300)
        plt.close()
        print(f"  ✓ Epsilon衰减对比图已保存: {output_path}")
        
        # 5. 综合对比图（子图）
        fig, axes = plt.subplots(2, 2, figsize=(16, 10))
        fig.suptitle('算法综合对比', fontsize=16, fontweight='bold')
        
        # 平均交付时间
        for idx, (alg_name, df) in enumerate(dataframes.items()):
            color = colors[idx % len(colors)]
            marker = markers[idx % len(markers)]
            axes[0, 0].plot(df['Episode'], df['Avg_Delivery_Time'], 
                           color=color, marker=marker, markersize=4, linewidth=1.5, 
                           label=alg_name, alpha=0.8)
        axes[0, 0].set_title('平均交付时间', fontsize=12)
        axes[0, 0].set_xlabel('Episode')
        axes[0, 0].set_ylabel('时间步')
        axes[0, 0].legend(fontsize=9)
        axes[0, 0].grid(True, alpha=0.3)
        
        # 最大队列长度
        for idx, (alg_name, df) in enumerate(dataframes.items()):
            color = colors[idx % len(colors)]
            marker = markers[idx % len(markers)]
            axes[0, 1].plot(df['Episode'], df['Max_Queue_Length'], 
                           color=color, marker=marker, markersize=4, linewidth=1.5, 
                           label=alg_name, alpha=0.8)
        axes[0, 1].set_title('最大队列长度', fontsize=12)
        axes[0, 1].set_xlabel('Episode')
        axes[0, 1].set_ylabel('队列长度')
        axes[0, 1].legend(fontsize=9)
        axes[0, 1].grid(True, alpha=0.3)
        
        # 平均队列长度
        for idx, (alg_name, df) in enumerate(dataframes.items()):
            color = colors[idx % len(colors)]
            marker = markers[idx % len(markers)]
            axes[1, 0].plot(df['Episode'], df['Avg_Queue_Length'], 
                           color=color, marker=marker, markersize=4, linewidth=1.5, 
                           label=alg_name, alpha=0.8)
        axes[1, 0].set_title('平均队列长度', fontsize=12)
        axes[1, 0].set_xlabel('Episode')
        axes[1, 0].set_ylabel('队列长度')
        axes[1, 0].legend(fontsize=9)
        axes[1, 0].grid(True, alpha=0.3)
        
        # Epsilon
        for idx, (alg_name, df) in enumerate(dataframes.items()):
            color = colors[idx % len(colors)]
            marker = markers[idx % len(markers)]
            axes[1, 1].plot(df['Episode'], df['Epsilon'], 
                           color=color, marker=marker, markersize=4, linewidth=1.5, 
                           label=alg_name, alpha=0.8)
        axes[1, 1].set_title('Epsilon (探索率)', fontsize=12)
        axes[1, 1].set_xlabel('Episode')
        axes[1, 1].set_ylabel('Epsilon')
        axes[1, 1].legend(fontsize=9)
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        output_path = os.path.join(output_dir, 'comparison_comprehensive.png')
        plt.savefig(output_path, dpi=300)
        plt.close()
        print(f"  ✓ 综合对比图已保存: {output_path}")
        
        print(f"\n✓ 所有对比图表已生成完成！")
        
    except Exception as e:
        print(f"错误: 无法生成对比图表")
        print(f"详细信息: {e}")
        import traceback
        traceback.print_exc()


def main():
    parser = argparse.ArgumentParser(
        description='绘制训练结果图表',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
示例:
  # 绘制单个算法的图表
  python plot_training_results.py training_results_DQN_20240101_120000.csv
  
  # 绘制多个算法的对比图
  python plot_training_results.py --compare training_results_DQN_*.csv training_results_DDQN_*.csv
  
  # 自动查找所有CSV文件并绘制对比图
  python plot_training_results.py --auto
  
  # 指定输出目录
  python plot_training_results.py --compare *.csv --output my_plots/
        '''
    )
    
    parser.add_argument('files', nargs='*', help='CSV文件路径（支持通配符）')
    parser.add_argument('--compare', '-c', action='store_true', help='绘制对比图（需要多个文件）')
    parser.add_argument('--auto', '-a', action='store_true', help='自动查找所有 training_results_*.csv 文件并绘制对比图')
    parser.add_argument('--output', '-o', default='plots/training/', help='输出目录（默认: plots/training/）')
    
    args = parser.parse_args()
    
    # 自动模式：查找所有CSV文件
    if args.auto:
        csv_files = glob.glob('training_results_*.csv')
        if len(csv_files) == 0:
            print("错误: 未找到任何 training_results_*.csv 文件")
            sys.exit(1)
        print(f"找到 {len(csv_files)} 个CSV文件:")
        for f in csv_files:
            print(f"  - {f}")
        args.compare = True
        args.files = csv_files
    
    # 处理通配符
    if args.files:
        expanded_files = []
        for pattern in args.files:
            if '*' in pattern or '?' in pattern:
                expanded_files.extend(glob.glob(pattern))
            else:
                if os.path.exists(pattern):
                    expanded_files.append(pattern)
                else:
                    print(f"警告: 文件不存在: {pattern}")
        args.files = expanded_files
    
    if not args.files:
        parser.print_help()
        sys.exit(1)
    
    # 检查文件是否存在
    valid_files = []
    for f in args.files:
        if os.path.exists(f):
            valid_files.append(f)
        else:
            print(f"警告: 文件不存在: {f}")
    
    if not valid_files:
        print("错误: 没有有效的CSV文件")
        sys.exit(1)
    
    # 绘制图表
    if args.compare and len(valid_files) > 1:
        # 对比模式
        comparison_dir = os.path.join(args.output, '../comparison/')
        plot_comparison(valid_files, comparison_dir)
    else:
        # 单个算法模式
        for csv_file in valid_files:
            plot_single_algorithm(csv_file, args.output)


if __name__ == '__main__':
    main()




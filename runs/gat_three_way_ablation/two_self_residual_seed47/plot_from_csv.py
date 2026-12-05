#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
从CSV文件绘制训练结果图表
支持单个文件绘图和多个文件对比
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


def plot_single_csv(csv_path, output_dir=None):
    """
    绘制单个CSV文件的训练结果
    
    参数:
        csv_path: CSV文件路径
        output_dir: 输出目录（如果为None，则在CSV文件同目录）
    """
    try:
        # 读取CSV文件
        df = pd.read_csv(csv_path)
        
        if df.empty:
            print(f"错误: CSV文件 {csv_path} 为空")
            return
        
        # 获取文件名（不含扩展名）用于输出
        csv_name = Path(csv_path).stem
        if output_dir is None:
            output_dir = os.path.dirname(csv_path)
        else:
            os.makedirs(output_dir, exist_ok=True)
        
        print(f"正在绘制: {csv_path}")
        print(f"  包含 {len(df)} 个episode的数据")
        
        # 创建图表
        fig, axes = plt.subplots(3, 2, figsize=(14, 12))
        fig.suptitle(f'训练结果 - {csv_name}', fontsize=16, fontweight='bold')
        
        episodes = df['Episode'].values
        
        # 1. 平均交付时间
        axes[0, 0].plot(episodes, df['Avg_Delivery_Time'], 'b-o', markersize=4, linewidth=1.5, alpha=0.7)
        axes[0, 0].set_xlabel('训练轮次 (Episode)', fontsize=11)
        axes[0, 0].set_ylabel('平均交付时间 (时间步)', fontsize=11)
        axes[0, 0].set_title('平均交付时间', fontsize=12, fontweight='bold')
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. 最大队列长度
        axes[0, 1].plot(episodes, df['Max_Queue_Length'], 'r-s', markersize=4, linewidth=1.5, alpha=0.7)
        axes[0, 1].set_xlabel('训练轮次 (Episode)', fontsize=11)
        axes[0, 1].set_ylabel('最大队列长度', fontsize=11)
        axes[0, 1].set_title('最大队列长度', fontsize=12, fontweight='bold')
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. 平均队列长度
        axes[1, 0].plot(episodes, df['Avg_Queue_Length'], 'g-^', markersize=4, linewidth=1.5, alpha=0.7)
        axes[1, 0].set_xlabel('训练轮次 (Episode)', fontsize=11)
        axes[1, 0].set_ylabel('平均队列长度', fontsize=11)
        axes[1, 0].set_title('平均队列长度', fontsize=12, fontweight='bold')
        axes[1, 0].grid(True, alpha=0.3)
        
        # 4. 节点拥塞率
        axes[1, 1].plot(episodes, df['Node_Congestion_Rate'], 'm-d', markersize=4, linewidth=1.5, alpha=0.7)
        axes[1, 1].set_xlabel('训练轮次 (Episode)', fontsize=11)
        axes[1, 1].set_ylabel('节点拥塞率 (%)', fontsize=11)
        axes[1, 1].set_title('节点拥塞率', fontsize=12, fontweight='bold')
        axes[1, 1].grid(True, alpha=0.3)
        
        # 5. Epsilon衰减
        axes[2, 0].plot(episodes, df['Epsilon'], 'c-*', markersize=4, linewidth=1.5, alpha=0.7)
        axes[2, 0].set_xlabel('训练轮次 (Episode)', fontsize=11)
        axes[2, 0].set_ylabel('Epsilon (探索率)', fontsize=11)
        axes[2, 0].set_title('Epsilon衰减', fontsize=12, fontweight='bold')
        axes[2, 0].grid(True, alpha=0.3)
        
        # 6. 拒绝率
        axes[2, 1].plot(episodes, df['Rejection_Rate'], 'orange', marker='o', markersize=4, linewidth=1.5, alpha=0.7)
        axes[2, 1].set_xlabel('训练轮次 (Episode)', fontsize=11)
        axes[2, 1].set_ylabel('拒绝率', fontsize=11)
        axes[2, 1].set_title('拒绝率', fontsize=12, fontweight='bold')
        axes[2, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # 保存图片
        output_path = os.path.join(output_dir, f"{csv_name}_plots.png")
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"  ✓ 图表已保存到: {output_path}")
        
        # 单独保存平均交付时间图（最常用的指标）
        plt.figure(figsize=(10, 6))
        plt.plot(episodes, df['Avg_Delivery_Time'], 'b-o', markersize=5, linewidth=2, alpha=0.8)
        plt.xlabel('训练轮次 (Episode)', fontsize=12)
        plt.ylabel('平均交付时间 (时间步)', fontsize=12)
        plt.title(f'平均交付时间 - {csv_name}', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        output_path_single = os.path.join(output_dir, f"{csv_name}_avg_delivery.png")
        plt.savefig(output_path_single, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"  ✓ 平均交付时间图已保存到: {output_path_single}")
        
    except Exception as e:
        print(f"错误: 无法绘制文件 {csv_path}")
        print(f"详细信息: {e}")
        import traceback
        traceback.print_exc()


def plot_compare_csvs(csv_paths, labels=None, output_dir=None):
    """
    对比多个CSV文件的训练结果
    
    参数:
        csv_paths: CSV文件路径列表
        labels: 标签列表（如果为None，则使用文件名）
        output_dir: 输出目录
    """
    try:
        if len(csv_paths) < 2:
            print("错误: 对比模式需要至少2个CSV文件")
            return
        
        # 读取所有CSV文件
        dataframes = []
        for csv_path in csv_paths:
            df = pd.read_csv(csv_path)
            if df.empty:
                print(f"警告: 跳过空文件 {csv_path}")
                continue
            dataframes.append(df)
        
        if len(dataframes) < 2:
            print("错误: 有效的CSV文件少于2个")
            return
        
        # 生成标签
        if labels is None:
            labels = [Path(path).stem for path in csv_paths[:len(dataframes)]]
        else:
            labels = labels[:len(dataframes)]
        
        # 确定输出目录
        if output_dir is None:
            output_dir = os.path.dirname(csv_paths[0])
        else:
            os.makedirs(output_dir, exist_ok=True)
        
        print(f"正在对比 {len(dataframes)} 个算法...")
        
        # 创建对比图表
        fig, axes = plt.subplots(3, 2, figsize=(14, 12))
        fig.suptitle('算法对比', fontsize=16, fontweight='bold')
        
        colors = ['blue', 'green', 'red', 'orange', 'purple', 'brown', 'pink', 'gray']
        markers = ['o', 's', '^', 'd', '*', 'v', '<', '>']
        
        for idx, (df, label) in enumerate(zip(dataframes, labels)):
            color = colors[idx % len(colors)]
            marker = markers[idx % len(markers)]
            episodes = df['Episode'].values
            
            # 1. 平均交付时间
            axes[0, 0].plot(episodes, df['Avg_Delivery_Time'], 
                           color=color, marker=marker, label=label,
                           markersize=4, linewidth=1.5, alpha=0.7)
            
            # 2. 最大队列长度
            axes[0, 1].plot(episodes, df['Max_Queue_Length'],
                           color=color, marker=marker, label=label,
                           markersize=4, linewidth=1.5, alpha=0.7)
            
            # 3. 平均队列长度
            axes[1, 0].plot(episodes, df['Avg_Queue_Length'],
                           color=color, marker=marker, label=label,
                           markersize=4, linewidth=1.5, alpha=0.7)
            
            # 4. 节点拥塞率
            axes[1, 1].plot(episodes, df['Node_Congestion_Rate'],
                           color=color, marker=marker, label=label,
                           markersize=4, linewidth=1.5, alpha=0.7)
            
            # 5. Epsilon衰减
            axes[2, 0].plot(episodes, df['Epsilon'],
                           color=color, marker=marker, label=label,
                           markersize=4, linewidth=1.5, alpha=0.7)
            
            # 6. 拒绝率
            axes[2, 1].plot(episodes, df['Rejection_Rate'],
                           color=color, marker=marker, label=label,
                           markersize=4, linewidth=1.5, alpha=0.7)
        
        # 设置子图标题和标签
        axes[0, 0].set_xlabel('训练轮次 (Episode)', fontsize=11)
        axes[0, 0].set_ylabel('平均交付时间 (时间步)', fontsize=11)
        axes[0, 0].set_title('平均交付时间对比', fontsize=12, fontweight='bold')
        axes[0, 0].legend(fontsize=9)
        axes[0, 0].grid(True, alpha=0.3)
        
        axes[0, 1].set_xlabel('训练轮次 (Episode)', fontsize=11)
        axes[0, 1].set_ylabel('最大队列长度', fontsize=11)
        axes[0, 1].set_title('最大队列长度对比', fontsize=12, fontweight='bold')
        axes[0, 1].legend(fontsize=9)
        axes[0, 1].grid(True, alpha=0.3)
        
        axes[1, 0].set_xlabel('训练轮次 (Episode)', fontsize=11)
        axes[1, 0].set_ylabel('平均队列长度', fontsize=11)
        axes[1, 0].set_title('平均队列长度对比', fontsize=12, fontweight='bold')
        axes[1, 0].legend(fontsize=9)
        axes[1, 0].grid(True, alpha=0.3)
        
        axes[1, 1].set_xlabel('训练轮次 (Episode)', fontsize=11)
        axes[1, 1].set_ylabel('节点拥塞率 (%)', fontsize=11)
        axes[1, 1].set_title('节点拥塞率对比', fontsize=12, fontweight='bold')
        axes[1, 1].legend(fontsize=9)
        axes[1, 1].grid(True, alpha=0.3)
        
        axes[2, 0].set_xlabel('训练轮次 (Episode)', fontsize=11)
        axes[2, 0].set_ylabel('Epsilon (探索率)', fontsize=11)
        axes[2, 0].set_title('Epsilon衰减对比', fontsize=12, fontweight='bold')
        axes[2, 0].legend(fontsize=9)
        axes[2, 0].grid(True, alpha=0.3)
        
        axes[2, 1].set_xlabel('训练轮次 (Episode)', fontsize=11)
        axes[2, 1].set_ylabel('拒绝率', fontsize=11)
        axes[2, 1].set_title('拒绝率对比', fontsize=12, fontweight='bold')
        axes[2, 1].legend(fontsize=9)
        axes[2, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # 保存对比图
        output_path = os.path.join(output_dir, "algorithm_comparison.png")
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"  ✓ 对比图表已保存到: {output_path}")
        
        # 单独保存平均交付时间对比图（最常用的指标）
        plt.figure(figsize=(10, 6))
        for idx, (df, label) in enumerate(zip(dataframes, labels)):
            color = colors[idx % len(colors)]
            marker = markers[idx % len(markers)]
            episodes = df['Episode'].values
            plt.plot(episodes, df['Avg_Delivery_Time'],
                    color=color, marker=marker, label=label,
                    markersize=5, linewidth=2, alpha=0.8)
        
        plt.xlabel('训练轮次 (Episode)', fontsize=12)
        plt.ylabel('平均交付时间 (时间步)', fontsize=12)
        plt.title('算法对比：平均交付时间', fontsize=14, fontweight='bold')
        plt.legend(fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        output_path_single = os.path.join(output_dir, "comparison_avg_delivery.png")
        plt.savefig(output_path_single, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"  ✓ 平均交付时间对比图已保存到: {output_path_single}")
        
    except Exception as e:
        print(f"错误: 无法绘制对比图")
        print(f"详细信息: {e}")
        import traceback
        traceback.print_exc()


def list_csv_files(directory='.'):
    """列出目录中的所有训练结果CSV文件"""
    pattern = os.path.join(directory, 'training_results_*.csv')
    csv_files = sorted(glob.glob(pattern))
    return csv_files


def main():
    parser = argparse.ArgumentParser(
        description='从CSV文件绘制训练结果图表',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
示例:
  # 绘制单个CSV文件
  python plot_from_csv.py training_results_DQN_20240101_120000.csv
  
  # 对比多个CSV文件
  python plot_from_csv.py --compare training_results_DQN_*.csv
  
  # 对比多个文件并指定标签
  python plot_from_csv.py --compare file1.csv file2.csv file3.csv --labels DQN DDQN "GAT+DDQN"
  
  # 列出所有可用的CSV文件
  python plot_from_csv.py --list
  
  # 指定输出目录
  python plot_from_csv.py file.csv --output plots/
        '''
    )
    
    parser.add_argument('files', nargs='*', help='CSV文件路径（支持通配符）')
    parser.add_argument('--compare', '-c', action='store_true', help='对比模式（需要至少2个文件）')
    parser.add_argument('--labels', '-l', nargs='+', help='算法标签（用于对比模式）')
    parser.add_argument('--output', '-o', help='输出目录（默认：CSV文件同目录）')
    parser.add_argument('--list', action='store_true', help='列出所有可用的CSV文件')
    
    args = parser.parse_args()
    
    # 列出文件
    if args.list:
        csv_files = list_csv_files()
        if csv_files:
            print("找到以下训练结果CSV文件:")
            for i, f in enumerate(csv_files, 1):
                print(f"  {i}. {f}")
        else:
            print("未找到训练结果CSV文件")
        return
    
    # 处理文件路径（支持通配符）
    if args.files:
        all_files = []
        for pattern in args.files:
            if '*' in pattern or '?' in pattern:
                all_files.extend(glob.glob(pattern))
            else:
                if os.path.exists(pattern):
                    all_files.append(pattern)
                else:
                    print(f"警告: 文件不存在: {pattern}")
        
        if not all_files:
            print("错误: 未找到有效的CSV文件")
            sys.exit(1)
        
        all_files = sorted(set(all_files))  # 去重并排序
    else:
        # 如果没有指定文件，列出所有可用的
        all_files = list_csv_files()
        if not all_files:
            print("错误: 未找到训练结果CSV文件")
            print("提示: 使用 --list 查看可用文件")
            sys.exit(1)
    
    # 绘制图表
    if args.compare or len(all_files) > 1:
        # 对比模式
        if len(all_files) < 2:
            print("错误: 对比模式需要至少2个CSV文件")
            sys.exit(1)
        plot_compare_csvs(all_files, args.labels, args.output)
    else:
        # 单个文件模式
        plot_single_csv(all_files[0], args.output)


if __name__ == '__main__':
    main()


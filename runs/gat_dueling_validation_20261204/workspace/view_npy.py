#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
查看 .npy 文件的工具脚本
支持多种查看方式：基本信息、详细数据、统计信息、可视化等
"""

import numpy as np
import sys
import os
import argparse
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # 非交互式后端


def view_npy_basic(filepath):
    """查看 .npy 文件的基本信息"""
    try:
        data = np.load(filepath)
        print("="*60)
        print(f"文件: {filepath}")
        print("="*60)
        print(f"数据类型: {type(data)}")
        print(f"数组形状: {data.shape}")
        print(f"数据类型: {data.dtype}")
        print(f"数组大小: {data.size}")
        print(f"维度数: {data.ndim}")
        print("\n数组内容:")
        print(data)
        print("\n基本统计信息:")
        if data.size > 0:
            print(f"  最小值: {np.min(data)}")
            print(f"  最大值: {np.max(data)}")
            print(f"  平均值: {np.mean(data):.4f}")
            print(f"  标准差: {np.std(data):.4f}")
            if data.ndim == 1:
                print(f"  中位数: {np.median(data):.4f}")
        print("="*60)
    except Exception as e:
        print(f"错误: 无法加载文件 {filepath}")
        print(f"详细信息: {e}")


def view_npy_detailed(filepath, head=None, tail=None):
    """查看 .npy 文件的详细数据"""
    try:
        data = np.load(filepath)
        print("="*60)
        print(f"文件: {filepath}")
        print("="*60)
        print(f"数组形状: {data.shape}")
        print(f"数组大小: {data.size}")
        
        if head is not None:
            print(f"\n前 {head} 个元素:")
            if data.ndim == 1:
                print(data[:head])
            else:
                print(data[:head] if head <= len(data) else data)
        
        if tail is not None:
            print(f"\n后 {tail} 个元素:")
            if data.ndim == 1:
                print(data[-tail:])
            else:
                print(data[-tail:] if tail <= len(data) else data)
        
        print("\n完整数组:")
        print(data)
        print("="*60)
    except Exception as e:
        print(f"错误: 无法加载文件 {filepath}")
        print(f"详细信息: {e}")


def view_npy_statistics(filepath):
    """查看 .npy 文件的统计信息"""
    try:
        data = np.load(filepath)
        print("="*60)
        print(f"文件: {filepath}")
        print("="*60)
        print(f"数组形状: {data.shape}")
        print(f"数组大小: {data.size}")
        
        if data.size == 0:
            print("数组为空")
            return
        
        print("\n统计信息:")
        print(f"  最小值: {np.min(data):.6f}")
        print(f"  最大值: {np.max(data):.6f}")
        print(f"  平均值: {np.mean(data):.6f}")
        print(f"  中位数: {np.median(data):.6f}")
        print(f"  标准差: {np.std(data):.6f}")
        print(f"  方差: {np.var(data):.6f}")
        
        if data.ndim == 1:
            print(f"\n分位数:")
            print(f"  25%: {np.percentile(data, 25):.6f}")
            print(f"  50%: {np.percentile(data, 50):.6f}")
            print(f"  75%: {np.percentile(data, 75):.6f}")
            print(f"  90%: {np.percentile(data, 90):.6f}")
            print(f"  95%: {np.percentile(data, 95):.6f}")
            print(f"  99%: {np.percentile(data, 99):.6f}")
        
        print("="*60)
    except Exception as e:
        print(f"错误: 无法加载文件 {filepath}")
        print(f"详细信息: {e}")


def plot_npy(filepath, output_path=None, title=None):
    """绘制 .npy 文件的数据图表"""
    try:
        data = np.load(filepath)
        
        if data.size == 0:
            print("错误: 数组为空，无法绘图")
            return
        
        plt.figure(figsize=(10, 6))
        
        if data.ndim == 1:
            # 一维数组：绘制折线图
            plt.plot(data, marker='o', markersize=3, linewidth=1)
            plt.xlabel('索引')
            plt.ylabel('值')
        elif data.ndim == 2:
            # 二维数组：绘制热力图
            plt.imshow(data, cmap='viridis', aspect='auto')
            plt.colorbar()
            plt.xlabel('列索引')
            plt.ylabel('行索引')
        else:
            print(f"错误: 不支持 {data.ndim} 维数组的可视化")
            return
        
        if title is None:
            title = os.path.basename(filepath)
        plt.title(title)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if output_path is None:
            output_path = filepath.replace('.npy', '_plot.png')
        
        plt.savefig(output_path, dpi=300)
        plt.close()
        print(f"图表已保存到: {output_path}")
    except Exception as e:
        print(f"错误: 无法绘制文件 {filepath}")
        print(f"详细信息: {e}")


def compare_npy_files(filepaths, labels=None, output_path=None):
    """对比多个 .npy 文件"""
    try:
        plt.figure(figsize=(12, 6))
        
        for i, filepath in enumerate(filepaths):
            data = np.load(filepath)
            if data.ndim != 1:
                print(f"警告: {filepath} 不是一维数组，跳过")
                continue
            
            label = labels[i] if labels and i < len(labels) else os.path.basename(filepath)
            plt.plot(data, marker='o', markersize=3, linewidth=1, label=label, alpha=0.7)
        
        plt.xlabel('索引')
        plt.ylabel('值')
        plt.title('多个 .npy 文件对比')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if output_path is None:
            output_path = 'npy_comparison.png'
        
        plt.savefig(output_path, dpi=300)
        plt.close()
        print(f"对比图表已保存到: {output_path}")
    except Exception as e:
        print(f"错误: 无法对比文件")
        print(f"详细信息: {e}")


def main():
    parser = argparse.ArgumentParser(
        description='查看 .npy 文件的工具',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
示例:
  # 查看基本信息
  python view_npy.py dqn_时间戳_avg_deliv.npy
  
  # 查看详细信息（前10个和后10个元素）
  python view_npy.py dqn_时间戳_avg_deliv.npy --detailed --head 10 --tail 10
  
  # 查看统计信息
  python view_npy.py dqn_时间戳_avg_deliv.npy --stats
  
  # 绘制图表
  python view_npy.py dqn_时间戳_avg_deliv.npy --plot
  
  # 对比多个文件
  python view_npy.py dqn_时间戳_avg_deliv.npy ddqn_时间戳_avg_deliv.npy gat-ddqn_时间戳_avg_deliv.npy --compare
        '''
    )
    
    parser.add_argument('files', nargs='+', help='要查看的 .npy 文件路径')
    parser.add_argument('--detailed', '-d', action='store_true', help='显示详细信息')
    parser.add_argument('--head', type=int, help='显示前 N 个元素')
    parser.add_argument('--tail', type=int, help='显示后 N 个元素')
    parser.add_argument('--stats', '-s', action='store_true', help='显示统计信息')
    parser.add_argument('--plot', '-p', action='store_true', help='绘制图表')
    parser.add_argument('--compare', '-c', action='store_true', help='对比多个文件')
    parser.add_argument('--output', '-o', help='输出文件路径（用于绘图）')
    parser.add_argument('--labels', nargs='+', help='文件标签（用于对比）')
    
    args = parser.parse_args()
    
    # 检查文件是否存在
    for filepath in args.files:
        if not os.path.exists(filepath):
            print(f"错误: 文件不存在: {filepath}")
            sys.exit(1)
    
    # 如果是对比模式
    if args.compare:
        if len(args.files) < 2:
            print("错误: 对比模式需要至少2个文件")
            sys.exit(1)
        compare_npy_files(args.files, args.labels, args.output)
        return
    
    # 处理单个或多个文件
    for filepath in args.files:
        if args.detailed:
            view_npy_detailed(filepath, args.head, args.tail)
        elif args.stats:
            view_npy_statistics(filepath)
        elif args.plot:
            output = args.output if args.output else None
            plot_npy(filepath, output)
        else:
            view_npy_basic(filepath)
        
        if len(args.files) > 1:
            print()  # 多个文件之间添加空行


if __name__ == '__main__':
    main()


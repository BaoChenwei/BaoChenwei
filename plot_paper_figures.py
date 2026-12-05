#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
论文级绘图脚本
生成适合学术论文的高质量图表，包含平滑曲线、置信区间、统计显著性等
"""

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
import numpy as np
import argparse
import os
import glob
import sys
from pathlib import Path
from scipy import stats
from scipy.ndimage import uniform_filter1d
matplotlib.use('Agg')  # 非交互式后端

# 配置中英文字体支持
def setup_fonts():
    """配置matplotlib支持中文（宋体）和英文（Times New Roman）显示"""
    import warnings
    from matplotlib.font_manager import FontProperties
    
    # 中文字体优先级：宋体（SimSun）优先
    chinese_fonts = ['SimSun', 'STSong', 'SimHei', 'Microsoft YaHei', 'WenQuanYi Micro Hei', 
                     'STHeiti', 'Arial Unicode MS']
    
    # 英文字体：Times New Roman
    english_fonts = ['Times New Roman', 'Times', 'DejaVu Serif']
    
    # 获取系统可用字体
    try:
        available_fonts = [f.name for f in matplotlib.font_manager.fontManager.ttflist]
        
        # 查找第一个可用的中文字体（优先宋体）
        chinese_font = None
        for font in chinese_fonts:
            if font in available_fonts:
                chinese_font = font
                break
        
        # 查找第一个可用的英文字体（优先Times New Roman）
        english_font = None
        for font in english_fonts:
            if font in available_fonts:
                english_font = font
                break
        
        # 设置字体：中文使用宋体，英文使用Times New Roman
        if chinese_font:
            plt.rcParams['font.sans-serif'] = [chinese_font] + [f for f in chinese_fonts if f != chinese_font] + plt.rcParams['font.sans-serif']
        else:
            plt.rcParams['font.sans-serif'] = chinese_fonts + ['DejaVu Sans', 'sans-serif']
        
        if english_font:
            plt.rcParams['font.serif'] = [english_font] + [f for f in english_fonts if f != english_font] + plt.rcParams['font.serif']
        
        plt.rcParams['font.family'] = 'sans-serif'  # 默认使用sans-serif（中文宋体）
        
    except Exception as e:
        plt.rcParams['font.sans-serif'] = chinese_fonts + ['DejaVu Sans', 'sans-serif']
        plt.rcParams['font.serif'] = english_fonts + ['DejaVu Serif', 'serif']
        warnings.filterwarnings('ignore', category=UserWarning, module='matplotlib')
    
    plt.rcParams['axes.unicode_minus'] = False
    warnings.filterwarnings('ignore', category=UserWarning, module='matplotlib', message='.*Glyph.*missing.*')

setup_fonts()

# 设置论文级样式
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['savefig.bbox'] = 'tight'
plt.rcParams['font.size'] = 11
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['legend.fontsize'] = 10
plt.rcParams['figure.titlesize'] = 16

# 论文常用颜色（适合黑白打印）
PAPER_COLORS = {
    'GAT-DDQN': '#d62728',
    'DQN': '#1f77b4',      # 蓝色
    'DDQN': '#2ca02c',     # 绿色
    'GAT+DDQN': '#d62728', # 红色
    'GAT_DDQN': '#d62728',
    'default': ['#1f77b4', '#2ca02c', '#d62728', '#ff7f0e', '#9467bd', '#8c564b']
}

# 论文常用标记
PAPER_MARKERS = {
    'GAT-DDQN': '^',
    'DQN': 'o',
    'DDQN': 's',
    'GAT+DDQN': '^',
    'GAT_DDQN': '^',
    'default': ['o', 's', '^', 'd', '*', 'v']
}


def smooth_curve(data, window_size=10):
    """
    使用移动平均平滑曲线
    
    参数:
        data: 数据数组
        window_size: 窗口大小
    返回:
        平滑后的数据
    """
    if len(data) < window_size:
        return data
    return uniform_filter1d(data.astype(float), size=window_size, mode='nearest')


def calculate_confidence_interval(data, confidence=0.95):
    """
    计算置信区间
    
    参数:
        data: 数据数组
        confidence: 置信水平（默认0.95）
    返回:
        (mean, lower_bound, upper_bound)
    """
    if len(data) == 0:
        return 0, 0, 0
    mean = np.mean(data)
    std = np.std(data, ddof=1)
    n = len(data)
    if n < 2:
        return mean, mean, mean
    t_critical = stats.t.ppf((1 + confidence) / 2, n - 1)
    margin = t_critical * std / np.sqrt(n)
    return mean, mean - margin, mean + margin


def plot_training_curve_with_ci(df, metric_name, metric_label, output_path, 
                                 smooth=True, window_size=10, show_ci=True):
    """
    绘制带置信区间的训练曲线（适合论文）
    
    参数:
        df: DataFrame
        metric_name: 指标列名
        metric_label: 指标显示名称
        output_path: 输出路径
        smooth: 是否平滑
        window_size: 平滑窗口大小
        show_ci: 是否显示置信区间
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    
    episodes = df['Episode'].values
    values = df[metric_name].values
    
    if smooth and len(values) > window_size:
        values_smooth = smooth_curve(values, window_size)
        ax.plot(episodes, values_smooth, 'b-', linewidth=2, label='平滑曲线', alpha=0.8)
        if show_ci:
            # 计算滚动置信区间
            ci_lower = []
            ci_upper = []
            for i in range(len(values)):
                start_idx = max(0, i - window_size // 2)
                end_idx = min(len(values), i + window_size // 2 + 1)
                window_data = values[start_idx:end_idx]
                if len(window_data) > 1:
                    _, lower, upper = calculate_confidence_interval(window_data)
                    ci_lower.append(lower)
                    ci_upper.append(upper)
                else:
                    ci_lower.append(values[i])
                    ci_upper.append(values[i])
            ax.fill_between(episodes, ci_lower, ci_upper, alpha=0.2, color='blue', label='95% 置信区间')
        # 原始数据点（稀疏显示）
        if len(episodes) > 100:
            step = len(episodes) // 50
            ax.scatter(episodes[::step], values[::step], s=10, alpha=0.3, color='blue', zorder=1)
    else:
        ax.plot(episodes, values, 'b-', linewidth=1.5, alpha=0.7)
    
    ax.set_xlabel('训练轮次 (Episode)', fontsize=12)
    ax.set_ylabel(metric_label, fontsize=12)
    ax.set_title(f'训练过程：{metric_label}', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, linestyle='--')
    if show_ci:
        ax.legend(loc='best', fontsize=10)
    ax.tick_params(direction='in')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ 已保存: {output_path}")


def plot_comparison_paper_style(csv_files, output_dir='plots/paper_figures/'):
    """
    生成论文风格的算法对比图
    
    参数:
        csv_files: CSV文件路径列表
        output_dir: 输出目录
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # 读取所有CSV文件
    dataframes = {}
    alg_names = []
    
    for csv_file in csv_files:
        try:
            df = pd.read_csv(csv_file)
            # 检查文件是否为空（包括只有表头的情况）
            if df.empty or len(df) == 0:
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
    
    print(f"\n正在生成论文级对比图表...")
    
    # 1. 平均交付时间对比（论文核心指标）
    fig, ax = plt.subplots(figsize=(10, 6))
    for alg_name in alg_names:
        df = dataframes[alg_name]
        color = PAPER_COLORS.get(alg_name, PAPER_COLORS['default'][alg_names.index(alg_name) % len(PAPER_COLORS['default'])])
        marker = PAPER_MARKERS.get(alg_name, PAPER_MARKERS['default'][alg_names.index(alg_name) % len(PAPER_MARKERS['default'])])
        
        episodes = df['Episode'].values
        # 兼容旧列名和新列名：优先使用Avg_Delivery_Time
        metric_col = 'Avg_Delivery_Time' if 'Avg_Delivery_Time' in df.columns else 'Avg_Inference_Time'
        if metric_col not in df.columns:
            print(f"警告: {alg_name} 缺少交付时间列，跳过")
            continue
        values = df[metric_col].values
        
        # 平滑处理
        if len(values) > 10:
            values_smooth = smooth_curve(values, window_size=10)
            ax.plot(episodes, values_smooth, color=color, marker=marker, 
                   markersize=5, markevery=max(1, len(episodes)//20), 
                   linewidth=2, label=alg_name, alpha=0.8)
        else:
            ax.plot(episodes, values, color=color, marker=marker, 
                   markersize=5, linewidth=2, label=alg_name, alpha=0.8)
    
    ax.set_xlabel('训练轮次 (Episode)', fontsize=12)
    ax.set_ylabel('平均交付时间 (时间步)', fontsize=12)
    ax.set_title('算法对比：平均交付时间', fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=11, frameon=True, fancybox=True, shadow=True)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.tick_params(direction='in')
    plt.tight_layout()
    output_path = os.path.join(output_dir, 'paper_comparison_avg_delivery_time.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ 平均交付时间对比图已保存: {output_path}")
    
    # 1.5. 平均推理时间对比（毫秒级别，测试阶段的推理时间）
    fig, ax = plt.subplots(figsize=(10, 6))
    has_inference_data = False
    for alg_name in alg_names:
        df = dataframes[alg_name]
        # 检查是否有Avg_Inference_Time列（新格式）且值大于0（表示有实际数据）
        if 'Avg_Inference_Time' not in df.columns:
            continue
        inference_values = df['Avg_Inference_Time'].values
        # 过滤掉为0的值（训练阶段通常为0）
        if len(inference_values) == 0 or np.all(inference_values == 0):
            continue
        
        has_inference_data = True
        color = PAPER_COLORS.get(alg_name, PAPER_COLORS['default'][alg_names.index(alg_name) % len(PAPER_COLORS['default'])])
        marker = PAPER_MARKERS.get(alg_name, PAPER_MARKERS['default'][alg_names.index(alg_name) % len(PAPER_MARKERS['default'])])
        
        episodes = df['Episode'].values
        # 只显示非零的推理时间数据
        non_zero_mask = inference_values > 0
        if np.any(non_zero_mask):
            episodes_filtered = episodes[non_zero_mask]
            values_filtered = inference_values[non_zero_mask]
            
            if len(values_filtered) > 10:
                values_smooth = smooth_curve(values_filtered, window_size=10)
                ax.plot(episodes_filtered, values_smooth, color=color, marker=marker, 
                       markersize=5, markevery=max(1, len(episodes_filtered)//20), 
                       linewidth=2, label=alg_name, alpha=0.8)
            else:
                ax.plot(episodes_filtered, values_filtered, color=color, marker=marker, 
                       markersize=5, linewidth=2, label=alg_name, alpha=0.8)
    
    if has_inference_data:
        ax.set_xlabel('训练轮次 (Episode)', fontsize=12)
        ax.set_ylabel('平均推理时间 (毫秒)', fontsize=12)
        ax.set_title('算法对比：平均推理时间（模型推理耗时）', fontsize=14, fontweight='bold')
        ax.legend(loc='best', fontsize=11, frameon=True, fancybox=True, shadow=True)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.tick_params(direction='in')
        plt.tight_layout()
        output_path = os.path.join(output_dir, 'paper_comparison_avg_inference_time.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  ✓ 平均推理时间对比图已保存: {output_path}")
    else:
        plt.close()
        print(f"  ⚠️  跳过推理时间对比图：没有可用的推理时间数据（训练阶段通常不记录推理时间）")
    
    # 2. 最大队列长度对比
    fig, ax = plt.subplots(figsize=(10, 6))
    for alg_name in alg_names:
        df = dataframes[alg_name]
        color = PAPER_COLORS.get(alg_name, PAPER_COLORS['default'][alg_names.index(alg_name) % len(PAPER_COLORS['default'])])
        marker = PAPER_MARKERS.get(alg_name, PAPER_MARKERS['default'][alg_names.index(alg_name) % len(PAPER_MARKERS['default'])])
        
        episodes = df['Episode'].values
        if 'Max_Queue_Length' not in df.columns:
            print(f"警告: {alg_name} 缺少 Max_Queue_Length 列，跳过")
            continue
        values = df['Max_Queue_Length'].values
        
        if len(values) > 10:
            values_smooth = smooth_curve(values, window_size=10)
            ax.plot(episodes, values_smooth, color=color, marker=marker, 
                   markersize=5, markevery=max(1, len(episodes)//20), 
                   linewidth=2, label=alg_name, alpha=0.8)
        else:
            ax.plot(episodes, values, color=color, marker=marker, 
                   markersize=5, linewidth=2, label=alg_name, alpha=0.8)
    
    ax.set_xlabel('训练轮次 (Episode)', fontsize=12)
    ax.set_ylabel('最大队列长度', fontsize=12)
    ax.set_title('算法对比：最大队列长度', fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=11, frameon=True, fancybox=True, shadow=True)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.tick_params(direction='in')
    plt.tight_layout()
    output_path = os.path.join(output_dir, 'paper_comparison_max_queue_length.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ 最大队列长度对比图已保存: {output_path}")
    
    # 3. 收敛性分析：奖励差异
    fig, ax = plt.subplots(figsize=(10, 6))
    for alg_name in alg_names:
        df = dataframes[alg_name]
        if 'Reward_Diff' not in df.columns:
            continue
        
        color = PAPER_COLORS.get(alg_name, PAPER_COLORS['default'][alg_names.index(alg_name) % len(PAPER_COLORS['default'])])
        marker = PAPER_MARKERS.get(alg_name, PAPER_MARKERS['default'][alg_names.index(alg_name) % len(PAPER_MARKERS['default'])])
        
        episodes = df['Episode'].values
        # 处理Reward_Diff可能是字符串的情况
        reward_diff = df['Reward_Diff'].apply(lambda x: float(x) if isinstance(x, (int, float)) else eval(str(x)) if isinstance(x, str) else 0).values
        
        if len(reward_diff) > 10:
            values_smooth = smooth_curve(reward_diff, window_size=10)
            ax.plot(episodes, values_smooth, color=color, marker=marker, 
                   markersize=5, markevery=max(1, len(episodes)//20), 
                   linewidth=2, label=alg_name, alpha=0.8)
        else:
            ax.plot(episodes, reward_diff, color=color, marker=marker, 
                   markersize=5, linewidth=2, label=alg_name, alpha=0.8)
    
    ax.set_xlabel('训练轮次 (Episode)', fontsize=12)
    ax.set_ylabel('奖励差异范数', fontsize=12)
    ax.set_title('算法对比：收敛性分析（奖励差异）', fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=11, frameon=True, fancybox=True, shadow=True)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.tick_params(direction='in')
    plt.tight_layout()
    output_path = os.path.join(output_dir, 'paper_comparison_convergence.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ 收敛性分析图已保存: {output_path}")
    
    # 4. 综合对比图（2x2子图，适合论文）
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('算法性能综合对比', fontsize=16, fontweight='bold')
    
    metrics = [
        ('Avg_Delivery_Time', '平均交付时间 (时间步)', 0, 0),
        ('Max_Queue_Length', '最大队列长度', 0, 1),
        ('Avg_Queue_Length', '平均队列长度', 1, 0),
        ('Node_Congestion_Rate', '节点拥塞率 (%)', 1, 1)
    ]
    
    for metric_name, metric_label, row, col in metrics:
        ax = axes[row, col]
        for alg_name in alg_names:
            df = dataframes[alg_name]
            # 兼容旧列名和新列名
            actual_metric_name = metric_name
            if metric_name == 'Avg_Delivery_Time':
                # 优先使用Avg_Delivery_Time，如果没有则使用旧的Avg_Inference_Time
                actual_metric_name = 'Avg_Delivery_Time' if 'Avg_Delivery_Time' in df.columns else 'Avg_Inference_Time'
            if actual_metric_name not in df.columns:
                continue
            if 'Episode' not in df.columns:
                continue
            
            color = PAPER_COLORS.get(alg_name, PAPER_COLORS['default'][alg_names.index(alg_name) % len(PAPER_COLORS['default'])])
            marker = PAPER_MARKERS.get(alg_name, PAPER_MARKERS['default'][alg_names.index(alg_name) % len(PAPER_MARKERS['default'])])
            
            episodes = df['Episode'].values
            values = df[actual_metric_name].values
            
            if len(values) > 10:
                values_smooth = smooth_curve(values, window_size=10)
                ax.plot(episodes, values_smooth, color=color, marker=marker, 
                       markersize=4, markevery=max(1, len(episodes)//30), 
                       linewidth=1.5, label=alg_name, alpha=0.8)
            else:
                ax.plot(episodes, values, color=color, marker=marker, 
                       markersize=4, linewidth=1.5, label=alg_name, alpha=0.8)
        
        ax.set_xlabel('训练轮次 (Episode)', fontsize=10)
        ax.set_ylabel(metric_label, fontsize=10)
        ax.set_title(metric_label, fontsize=11, fontweight='bold')
        ax.legend(loc='best', fontsize=9, frameon=True)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.tick_params(direction='in')
    
    plt.tight_layout()
    output_path = os.path.join(output_dir, 'paper_comparison_comprehensive.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ 综合对比图已保存: {output_path}")
    
    # 5. 统计摘要表（保存为文本）
    summary_path = os.path.join(output_dir, 'statistical_summary.txt')
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write("="*80 + "\n")
        f.write("算法性能统计摘要\n")
        f.write("="*80 + "\n\n")
        
        for alg_name in alg_names:
            df = dataframes[alg_name]
            f.write(f"\n{alg_name}:\n")
            f.write("-" * 40 + "\n")
            
            metrics_to_summarize = [
                ('Avg_Delivery_Time', '平均交付时间'),
                ('Avg_Inference_Time', '平均推理时间 (毫秒)'),
                ('Max_Queue_Length', '最大队列长度'),
                ('Avg_Queue_Length', '平均队列长度'),
                ('Node_Congestion_Rate', '节点拥塞率 (%)'),
                ('Rejection_Rate', '拒绝率')
            ]
            
            for metric_name, metric_label in metrics_to_summarize:
                # 兼容旧列名和新列名
                actual_metric_name = metric_name
                if metric_name == 'Avg_Delivery_Time':
                    # 优先使用Avg_Delivery_Time，如果没有则使用旧的Avg_Inference_Time
                    actual_metric_name = 'Avg_Delivery_Time' if 'Avg_Delivery_Time' in df.columns else 'Avg_Inference_Time'
                if actual_metric_name in df.columns:
                    values = df[actual_metric_name].values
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
    
    print(f"  ✓ 统计摘要已保存: {summary_path}")
    print(f"\n✓ 所有论文级图表已生成完成！")


def plot_single_algorithm_paper_style(csv_file, output_dir='plots/paper_figures/'):
    """
    生成单个算法的论文级图表
    
    参数:
        csv_file: CSV文件路径
        output_dir: 输出目录
    """
    try:
        df = pd.read_csv(csv_file)
        
        if df.empty:
            print(f"警告: {csv_file} 文件为空")
            return
        
        os.makedirs(output_dir, exist_ok=True)
        
        # 从文件名提取算法名称
        filename = os.path.basename(csv_file)
        if 'training_results_' in filename:
            parts = filename.replace('training_results_', '').replace('.csv', '').split('_')
            alg_name = parts[0] if len(parts) > 0 else 'Unknown'
        else:
            alg_name = 'Unknown'
        
        print(f"正在生成 {alg_name} 的论文级图表...")
        print(f"  数据点数量: {len(df)}")
        
        # 关键指标列表
        key_metrics = [
            ('Avg_Delivery_Time', '平均交付时间 (时间步)'),
            ('Avg_Inference_Time', '平均推理时间 (毫秒)'),
            ('Max_Queue_Length', '最大队列长度'),
            ('Avg_Queue_Length', '平均队列长度'),
            ('Node_Congestion_Rate', '节点拥塞率 (%)'),
            ('Rejection_Rate', '拒绝率')
        ]
        
        # 为每个关键指标生成图表
        for metric_name, metric_label in key_metrics:
            # 兼容旧列名和新列名
            actual_metric_name = metric_name
            if metric_name == 'Avg_Delivery_Time':
                # 优先使用Avg_Delivery_Time，如果没有则使用旧的Avg_Inference_Time
                actual_metric_name = 'Avg_Delivery_Time' if 'Avg_Delivery_Time' in df.columns else 'Avg_Inference_Time'
            if actual_metric_name in df.columns:
                output_path = os.path.join(output_dir, f'{alg_name}_paper_{actual_metric_name.lower()}.png')
                plot_training_curve_with_ci(df, actual_metric_name, metric_label, output_path, 
                                           smooth=True, window_size=10, show_ci=True)
        
        # Epsilon衰减曲线
        if 'Epsilon' in df.columns:
            fig, ax = plt.subplots(figsize=(8, 6))
            episodes = df['Episode'].values
            epsilon = df['Epsilon'].values
            ax.plot(episodes, epsilon, 'g-', linewidth=2, alpha=0.8)
            ax.set_xlabel('训练轮次 (Episode)', fontsize=12)
            ax.set_ylabel('Epsilon (探索率)', fontsize=12)
            ax.set_title(f'{alg_name} - Epsilon衰减曲线', fontsize=14, fontweight='bold')
            ax.grid(True, alpha=0.3, linestyle='--')
            ax.tick_params(direction='in')
            plt.tight_layout()
            output_path = os.path.join(output_dir, f'{alg_name}_paper_epsilon.png')
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            plt.close()
            print(f"  ✓ Epsilon衰减图已保存: {output_path}")
        
        print(f"\n✓ {alg_name} 的所有论文级图表已生成完成！")
        
    except Exception as e:
        print(f"错误: 无法处理文件 {csv_file}")
        print(f"详细信息: {e}")
        import traceback
        traceback.print_exc()


def main():
    parser = argparse.ArgumentParser(
        description='生成论文级训练结果图表',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
示例:
  # 绘制单个算法的论文级图表
  python plot_paper_figures.py training_results_DQN_20240101_120000.csv
  
  # 绘制多个算法的对比图（论文风格）
  python plot_paper_figures.py --compare training_results_DQN_*.csv training_results_DDQN_*.csv
  
  # 自动查找所有CSV文件并绘制对比图
  python plot_paper_figures.py --auto
  
  # 指定输出目录
  python plot_paper_figures.py --compare *.csv --output my_paper_plots/
        '''
    )
    
    parser.add_argument('files', nargs='*', help='CSV文件路径（支持通配符）')
    parser.add_argument('--compare', '-c', action='store_true', help='绘制对比图（需要多个文件）')
    parser.add_argument('--auto', '-a', action='store_true', help='自动查找所有 training_results_*.csv 文件并绘制对比图')
    parser.add_argument('--output', '-o', default='plots/paper_figures/', help='输出目录（默认: plots/paper_figures/）')
    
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
        plot_comparison_paper_style(valid_files, args.output)
    else:
        # 单个算法模式
        for csv_file in valid_files:
            plot_single_algorithm_paper_style(csv_file, args.output)


if __name__ == '__main__':
    main()


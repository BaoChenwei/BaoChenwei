#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
绘制奖励和交付时间对比图
支持4种算法：GAT&DDQN-PER, DDQN-PER, DDQN, DQN
"""

import csv
import math
import matplotlib.pyplot as plt
import matplotlib
from matplotlib.ticker import MultipleLocator
import argparse
import os
import glob
import sys
from pathlib import Path
from datetime import datetime
matplotlib.use('Agg')  # 非交互式后端

# 改进的平滑函数（使用更大的窗口和加权平均）
def smooth_curve(data, window_size=20):
    """
    使用加权移动平均平滑曲线，使曲线更加平滑
    使用高斯权重，中心点权重最大
    """
    if len(data) < window_size:
        return data
    
    # 转换为列表以便修改
    data = list(data)
    result = []
    half = window_size // 2
    
    # 生成高斯权重（中心权重最大）
    weights = []
    for i in range(-half, half + 1):
        # 高斯权重：exp(-(i/sigma)^2)，sigma = half/2
        sigma = max(half / 2, 1)
        weight = math.exp(-(i / sigma) ** 2)
        weights.append(weight)
    weight_sum = sum(weights)
    
    for i in range(len(data)):
        start = max(0, i - half)
        end = min(len(data), i + half + 1)
        
        # 计算加权平均
        weighted_sum = 0
        weight_total = 0
        for j in range(start, end):
            weight_idx = j - (i - half)
            if 0 <= weight_idx < len(weights):
                weight = weights[weight_idx]
                weighted_sum += data[j] * weight
                weight_total += weight
        
        if weight_total > 0:
            result.append(weighted_sum / weight_total)
        else:
            result.append(data[i])
    
    return result


def calculate_confidence_interval(data, window_size=20, confidence=0.95):
    """
    计算滚动置信区间
    返回 (mean_values, lower_bound, upper_bound)
    """
    if len(data) < window_size:
        return data, data, data
    
    data = list(data)
    mean_values = []
    lower_bounds = []
    upper_bounds = []
    half = window_size // 2
    
    # t分布的临界值（近似，95%置信区间，自由度较大时约为1.96）
    t_critical = 1.96  # 95%置信区间
    
    for i in range(len(data)):
        start = max(0, i - half)
        end = min(len(data), i + half + 1)
        window_data = data[start:end]
        
        if len(window_data) > 1:
            mean_val = sum(window_data) / len(window_data)
            # 计算标准差
            variance = sum((x - mean_val) ** 2 for x in window_data) / (len(window_data) - 1)
            std_val = math.sqrt(variance)
            
            # 计算标准误差
            se = std_val / math.sqrt(len(window_data))
            
            # 计算置信区间
            margin = t_critical * se
            lower = mean_val - margin
            upper = mean_val + margin
            
            mean_values.append(mean_val)
            lower_bounds.append(lower)
            upper_bounds.append(upper)
        else:
            mean_values.append(data[i])
            lower_bounds.append(data[i])
            upper_bounds.append(data[i])
    
    return mean_values, lower_bounds, upper_bounds

# 配置中英文字体支持
def setup_fonts():
    """配置matplotlib支持中文（宋体）和英文（Times New Roman）显示"""
    import warnings
    import platform
    from matplotlib.font_manager import FontProperties, findfont
    
    # 中文字体：根据系统选择可用的字体
    # macOS优先使用：STSong (宋体), PingFang SC, Hiragino Sans GB
    # Windows优先使用：SimSun (宋体), Microsoft YaHei
    # Linux优先使用：WenQuanYi Micro Hei
    system = platform.system()
    if system == 'Darwin':  # macOS
        chinese_fonts = ['STSong', 'STSongti-SC-Regular', 'PingFang SC', 'Hiragino Sans GB', 
                         'STHeiti', 'Arial Unicode MS', 'SimSun', 'Microsoft YaHei']
    elif system == 'Windows':
        chinese_fonts = ['SimSun', 'Microsoft YaHei', 'STSong', 'SimHei', 'STHeiti']
    else:  # Linux
        chinese_fonts = ['WenQuanYi Micro Hei', 'WenQuanYi Zen Hei', 'STSong', 'SimSun', 'Microsoft YaHei']
    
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
        
        # 如果没找到，尝试通过findfont查找字体文件路径
        if not chinese_font:
            for font in chinese_fonts:
                try:
                    font_path = findfont(FontProperties(family=font))
                    # 检查字体路径是否包含中文字体相关的关键词
                    if font_path and font_path != 'DejaVu Sans' and ('Song' in font_path or 'SimSun' in font_path or 
                                                                      'PingFang' in font_path or 'Hiragino' in font_path or
                                                                      'STHeiti' in font_path or 'Arial Unicode' in font_path):
                        chinese_font = font
                        break
                except:
                    continue
        
        # 如果还是没找到，尝试直接使用字体名称（macOS常见字体）
        if not chinese_font and system == 'Darwin':
            # macOS上尝试直接使用常见的中文字体名称
            mac_chinese_fonts = ['STSong', 'PingFang SC', 'Hiragino Sans GB', 'STHeiti']
            for font in mac_chinese_fonts:
                try:
                    # 尝试直接设置
                    test_prop = FontProperties(family=font)
                    font_path = findfont(test_prop)
                    if font_path and font_path != 'DejaVu Sans':
                        chinese_font = font
                        break
                except:
                    continue
        
        # 查找第一个可用的英文字体（优先Times New Roman）
        english_font = None
        for font in english_fonts:
            if font in available_fonts:
                english_font = font
                break
        
        # 设置字体：中文使用宋体，英文使用Times New Roman
        # 使用sans-serif作为默认字体族（用于中文）
        if chinese_font:
            plt.rcParams['font.sans-serif'] = [chinese_font] + [f for f in chinese_fonts if f != chinese_font] + ['DejaVu Sans', 'sans-serif']
            print(f"  使用中文字体: {chinese_font}")
        else:
            plt.rcParams['font.sans-serif'] = chinese_fonts + ['DejaVu Sans', 'sans-serif']
            print(f"  警告: 未找到中文字体，使用默认设置")
        
        # 设置serif字体族（用于英文）
        if english_font:
            plt.rcParams['font.serif'] = [english_font] + [f for f in english_fonts if f != english_font] + ['DejaVu Serif', 'serif']
            print(f"  使用英文字体: {english_font}")
        else:
            plt.rcParams['font.serif'] = english_fonts + ['DejaVu Serif', 'serif']
        
        # 默认使用sans-serif（中文宋体）
        plt.rcParams['font.family'] = 'sans-serif'
        
        # 保存字体名称供后续使用
        setup_fonts.chinese_font = chinese_font or 'SimSun'
        setup_fonts.english_font = english_font or 'Times New Roman'
        
    except Exception as e:
        print(f"  字体设置警告: {e}")
        plt.rcParams['font.sans-serif'] = chinese_fonts + ['DejaVu Sans', 'sans-serif']
        plt.rcParams['font.serif'] = english_fonts + ['DejaVu Serif', 'serif']
        setup_fonts.chinese_font = 'SimSun'
        setup_fonts.english_font = 'Times New Roman'
        warnings.filterwarnings('ignore', category=UserWarning, module='matplotlib')
    
    # 关键设置：确保中文能正确显示
    plt.rcParams['axes.unicode_minus'] = False
    plt.rcParams['font.size'] = 11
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

# 算法颜色和标记配置（论文级）
ALGORITHM_CONFIG = {
    'GAT_DDQN': {'name': 'GAT-DDQN', 'color': '#d62728', 'marker': '^', 'linestyle': '-', 'linewidth': 2.5},
    'GAT+DDQN': {'name': 'GAT-DDQN', 'color': '#d62728', 'marker': '^', 'linestyle': '-', 'linewidth': 2.5},
    'DDQN_PER': {'name': 'DDQN-PER', 'color': '#2ca02c', 'marker': 's', 'linestyle': '--', 'linewidth': 2.5},
    'DDQN': {'name': 'HRLDQ', 'color': '#ff7f0e', 'marker': 'd', 'linestyle': '-.', 'linewidth': 2.5},
    'DQN': {'name': 'DQN-IR', 'color': '#1f77b4', 'marker': 'o', 'linestyle': '-', 'linewidth': 2.5},
}

# smooth_curve 函数已在文件开头定义，这里不需要重复定义


def extract_algorithm_name(filename):
    """从文件名提取算法名称"""
    filename_lower = filename.lower()
    if 'gat' in filename_lower and 'ddqn' in filename_lower:
        return 'GAT_DDQN'
    elif 'ddqn_per' in filename_lower or ('ddqn' in filename_lower and 'per' in filename_lower):
        return 'DDQN_PER'
    elif 'ddqn' in filename_lower:
        return 'DDQN'
    elif 'dqn' in filename_lower:
        return 'DQN'
    else:
        return 'Unknown'


def plot_comparison(csv_files, output_dir='plots/comparison/'):
    """
    绘制奖励和交付时间对比图
    
    参数:
        csv_files: CSV文件路径列表
        output_dir: 输出目录
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # 生成时间戳用于文件名
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # 读取所有CSV文件
    dataframes = {}
    alg_names = []
    
    for csv_file in csv_files:
        try:
            # 读取CSV文件
            data = []
            with open(csv_file, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    data.append(row)
            
            if len(data) == 0:
                print(f"警告: {csv_file} 文件为空，跳过")
                continue
            
            # 从文件名提取算法名称
            filename = os.path.basename(csv_file)
            alg_key = extract_algorithm_name(filename)
            
            if alg_key not in ALGORITHM_CONFIG:
                print(f"警告: 无法识别算法类型 {alg_key}，跳过文件 {filename}")
                continue
            
            dataframes[alg_key] = data
            if alg_key not in alg_names:
                alg_names.append(alg_key)
            print(f"  已加载: {ALGORITHM_CONFIG[alg_key]['name']} ({len(data)} 个数据点)")
        except Exception as e:
            print(f"警告: 无法读取 {csv_file}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    if len(dataframes) == 0:
        print("错误: 没有可用的数据文件")
        return
    
    print(f"\n正在生成对比图表...")
    
    # 1. 平均交付时间对比图（论文级）
    fig, ax = plt.subplots(figsize=(10, 6))
    # 按性能顺序绘制（GAT最好，DQN最差）
    plot_order = ['GAT_DDQN', 'DDQN_PER', 'DDQN', 'DQN']
    for alg_key in plot_order:
        if alg_key not in dataframes or alg_key not in alg_names:
            continue
        data = dataframes[alg_key]
        config = ALGORITHM_CONFIG[alg_key]
        
        # 兼容旧列名
        metric_col = 'Avg_Delivery_Time' if 'Avg_Delivery_Time' in data[0] else 'Avg_Inference_Time'
        if metric_col not in data[0]:
            print(f"警告: {config['name']} 缺少交付时间列，跳过")
            continue
        
        episodes = [float(row['Episode']) for row in data]
        values = [float(row[metric_col]) for row in data]
        
        # 平滑处理（使用更大的窗口使曲线更平滑）
        if len(values) > 20:
            values_smooth = smooth_curve(values, window_size=25)
            # 计算置信区间
            mean_vals, lower_bounds, upper_bounds = calculate_confidence_interval(values, window_size=25)
            
            # 绘制置信区间（阴影区域）
            ax.fill_between(episodes, lower_bounds, upper_bounds, 
                          color=config['color'], alpha=0.2, zorder=len(plot_order) - plot_order.index(alg_key))
            
            # 绘制主曲线
            ax.plot(episodes, values_smooth, color=config['color'], marker=config['marker'], 
                   markersize=6, markevery=max(1, len(episodes)//15), 
                   linewidth=config.get('linewidth', 2.5), label=config['name'], 
                   alpha=0.9, linestyle=config['linestyle'], zorder=len(plot_order) - plot_order.index(alg_key) + 10)
        else:
            ax.plot(episodes, values, color=config['color'], marker=config['marker'], 
                   markersize=6, linewidth=config.get('linewidth', 2.5), 
                   label=config['name'], alpha=0.85, linestyle=config['linestyle'],
                   zorder=len(plot_order) - plot_order.index(alg_key))
    
    ax.set_xlabel('训练轮次 (Episode)', fontsize=13, fontweight='bold')
    ax.set_ylabel('平均交付时间 (时间步)', fontsize=13, fontweight='bold')
    ax.set_title('算法收敛性对比：平均交付时间', fontsize=15, fontweight='bold', pad=15)
    legend = ax.legend(loc='upper right', frameon=True, fancybox=True, 
              shadow=True, framealpha=0.95, edgecolor='gray')
    # 统一设置所有图例字体大小
    legend_font_size = 14  # 统一的图例字体大小
    for text in legend.get_texts():
        text.set_fontfamily('serif')  # 英文使用Times New Roman
        text.set_fontsize(legend_font_size)
    # 设置横坐标刻度间隔为50
    ax.xaxis.set_major_locator(MultipleLocator(50))
    ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.8)
    ax.tick_params(direction='in', length=5, width=1)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    output_path = os.path.join(output_dir, f'comparison_avg_delivery_time_{timestamp}.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  ✓ 平均交付时间对比图已保存: {output_path}")
    
    # 2. 平均奖励对比图（论文级）
    fig, ax = plt.subplots(figsize=(10, 6))
    has_reward_data = False
    # 按性能顺序绘制（GAT最好，DQN最差）
    plot_order = ['GAT_DDQN', 'DDQN_PER', 'DDQN', 'DQN']
    for alg_key in plot_order:
        if alg_key not in dataframes or alg_key not in alg_names:
            continue
        data = dataframes[alg_key]
        config = ALGORITHM_CONFIG[alg_key]
        
        if 'Avg_Reward' not in data[0]:
            print(f"警告: {config['name']} 缺少奖励列，跳过")
            continue
        
        episodes = []
        values = []
        for row in data:
            try:
                ep = float(row['Episode'])
                val = float(row['Avg_Reward'])
                episodes.append(ep)
                values.append(val)
            except (ValueError, KeyError):
                continue
        
        if len(values) == 0:
            print(f"警告: {config['name']} 没有有效的奖励数据，跳过")
            continue
        
        has_reward_data = True
        episodes_filtered = episodes
        values_filtered = values
        
        # 平滑处理（使用更大的窗口使曲线更平滑）
        if len(values_filtered) > 20:
            values_smooth = smooth_curve(values_filtered, window_size=25)
            # 计算置信区间
            mean_vals, lower_bounds, upper_bounds = calculate_confidence_interval(values_filtered, window_size=25)
            
            # 绘制置信区间（阴影区域）
            ax.fill_between(episodes_filtered, lower_bounds, upper_bounds, 
                          color=config['color'], alpha=0.2, zorder=len(plot_order) - plot_order.index(alg_key))
            
            # 绘制主曲线
            ax.plot(episodes_filtered, values_smooth, color=config['color'], marker=config['marker'], 
                   markersize=6, markevery=max(1, len(episodes_filtered)//15), 
                   linewidth=config.get('linewidth', 2.5), label=config['name'], 
                   alpha=0.9, linestyle=config['linestyle'], zorder=len(plot_order) - plot_order.index(alg_key) + 10)
        else:
            ax.plot(episodes_filtered, values_filtered, color=config['color'], marker=config['marker'], 
                   markersize=6, linewidth=config.get('linewidth', 2.5), 
                   label=config['name'], alpha=0.85, linestyle=config['linestyle'],
                   zorder=len(plot_order) - plot_order.index(alg_key))
    
    if has_reward_data:
        # 设置中文标签使用宋体，英文使用Times New Roman
        from matplotlib.font_manager import FontProperties
        
        # 获取设置好的中文字体名称
        chinese_font_name = getattr(setup_fonts, 'chinese_font', 'SimSun')
        chinese_font = FontProperties(family='sans-serif', size=13, weight='bold')
        # 如果找到了具体的中文字体，使用它
        try:
            chinese_font.set_name(chinese_font_name)
        except:
            pass
        
        ax.set_xlabel('回合', fontproperties=chinese_font)
        ax.set_ylabel('奖励', fontproperties=chinese_font)
        # 移除标题
        
        # 设置图例，英文使用Times New Roman，所有算法名称字体都调大且大小相同
        legend = ax.legend(loc='upper left', frameon=True, fancybox=True, 
                  shadow=True, framealpha=0.95, edgecolor='gray')
        # 为图例文本设置字体
        legend_font_size = 14  # 统一的图例字体大小
        for text in legend.get_texts():
            # 英文算法名称使用Times New Roman
            text.set_fontfamily('serif')
            # 所有算法名称字体大小相同
            text.set_fontsize(legend_font_size)
        
        # 设置坐标轴刻度标签字体（数字使用Times New Roman）
        for label in ax.get_xticklabels():
            label.set_fontfamily('serif')
        for label in ax.get_yticklabels():
            label.set_fontfamily('serif')
        # 设置横坐标刻度间隔为50
        ax.xaxis.set_major_locator(MultipleLocator(50))
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.8, zorder=0)
        ax.tick_params(direction='in', length=5, width=1)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        # 设置背景色为浅灰色，类似论文风格
        ax.set_facecolor('#f5f5f5')
        plt.tight_layout()
        output_path = os.path.join(output_dir, f'comparison_avg_reward_{timestamp}.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        print(f"  ✓ 平均奖励对比图已保存: {output_path}")
    else:
        plt.close()
        print(f"  ⚠️  跳过奖励对比图：没有可用的奖励数据")
    
    # 3. 推理时间记录（如果有数据）
    fig, ax = plt.subplots(figsize=(10, 6))
    has_inference_data = False
    for alg_key in alg_names:
        if alg_key not in dataframes:
            continue
        data = dataframes[alg_key]
        config = ALGORITHM_CONFIG[alg_key]
        
        if 'Avg_Inference_Time' not in data[0]:
            continue
        
        episodes_filtered = []
        values_filtered = []
        for row in data:
            try:
                ep = float(row['Episode'])
                val = float(row['Avg_Inference_Time'])
                if val > 0:  # 过滤掉为0的值（训练阶段通常为0）
                    episodes_filtered.append(ep)
                    values_filtered.append(val)
            except (ValueError, KeyError):
                continue
        
        if len(values_filtered) == 0:
            continue
        
        has_inference_data = True
        
        if len(values_filtered) > 20:
            values_smooth = smooth_curve(values_filtered, window_size=25)
            # 计算置信区间
            mean_vals, lower_bounds, upper_bounds = calculate_confidence_interval(values_filtered, window_size=25)
            
            # 绘制置信区间（阴影区域）
            ax.fill_between(episodes_filtered, lower_bounds, upper_bounds, 
                          color=config['color'], alpha=0.2)
            
            # 绘制主曲线
            ax.plot(episodes_filtered, values_smooth, color=config['color'], marker=config['marker'], 
                   markersize=6, markevery=max(1, len(episodes_filtered)//15), 
                   linewidth=config.get('linewidth', 2.5), label=config['name'], 
                   alpha=0.9, linestyle=config['linestyle'], zorder=10)
        else:
            ax.plot(episodes_filtered, values_filtered, color=config['color'], marker=config['marker'], 
                   markersize=6, linewidth=config.get('linewidth', 2.5), 
                   label=config['name'], alpha=0.85, linestyle=config['linestyle'])
    
    if has_inference_data:
        ax.set_xlabel('训练轮次 (Episode)', fontsize=12)
        ax.set_ylabel('平均推理时间 (毫秒)', fontsize=12)
        ax.set_title('算法对比：平均推理时间（模型推理耗时）', fontsize=14, fontweight='bold')
        ax.legend(loc='best', fontsize=11, frameon=True, fancybox=True, shadow=True)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.tick_params(direction='in')
        plt.tight_layout()
        output_path = os.path.join(output_dir, f'comparison_avg_inference_time_{timestamp}.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        print(f"  ✓ 平均推理时间对比图已保存: {output_path}")
    else:
        plt.close()
        print(f"  ⚠️  跳过推理时间对比图：没有可用的推理时间数据（训练阶段通常不记录推理时间）")
    
    print(f"\n✓ 所有对比图表已生成完成！")


def main():
    parser = argparse.ArgumentParser(
        description='绘制奖励和交付时间对比图',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
示例:
  # 绘制多个算法的对比图
  python plot_reward_delivery_comparison.py training_results_DQN_*.csv training_results_DDQN_*.csv training_results_GAT_DDQN_*.csv
  
  # 自动查找所有CSV文件并绘制对比图
  python plot_reward_delivery_comparison.py --auto
  
  # 指定输出目录
  python plot_reward_delivery_comparison.py *.csv --output my_plots/
        '''
    )
    
    parser.add_argument('files', nargs='*', help='CSV文件路径（支持通配符）')
    parser.add_argument('--auto', '-a', action='store_true', help='自动查找所有 training_results_*.csv 文件并绘制对比图')
    parser.add_argument('--output', '-o', default='plots/comparison/', help='输出目录（默认: plots/comparison/）')
    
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
    plot_comparison(valid_files, args.output)


if __name__ == '__main__':
    main()

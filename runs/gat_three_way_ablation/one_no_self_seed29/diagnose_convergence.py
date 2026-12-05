#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DQN收敛性诊断工具
检查可能导致算法不收敛的问题
"""

import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')

def analyze_config():
    """分析配置文件，找出可能导致不收敛的问题"""
    with open('Setting.json') as f:
        setting = json.load(f)
    
    print("="*80)
    print("DQN 收敛性诊断报告")
    print("="*80)
    
    issues = []
    warnings = []
    suggestions = []
    
    # 1. 训练轮数检查
    training_episodes = setting['Simulation']['training_episodes']
    if training_episodes < 50:
        issues.append(f"❌ 训练轮数过少: {training_episodes} 轮")
        issues.append("   DQN通常需要至少50-100轮才能开始收敛，建议至少100-500轮")
    elif training_episodes < 100:
        warnings.append(f"⚠️  训练轮数较少: {training_episodes} 轮")
        warnings.append("   建议增加到100-500轮以获得更好的收敛效果")
    else:
        print(f"✓ 训练轮数: {training_episodes} 轮（合理）")
    
    # 2. Epsilon衰减检查
    epsilon = setting['AGENT']['epsilon']
    decay_rate = setting['AGENT']['decay_epsilon_rate']
    final_epsilon = epsilon * (decay_rate ** training_episodes)
    
    print(f"\n探索率 (Epsilon) 分析:")
    print(f"  初始值: {epsilon}")
    print(f"  衰减率: {decay_rate}")
    print(f"  训练{training_episodes}轮后的值: {final_epsilon:.6f}")
    
    if final_epsilon > 0.1:
        issues.append(f"❌ Epsilon衰减过慢: 训练{training_episodes}轮后仍为 {final_epsilon:.4f}")
        issues.append("   建议将 decay_epsilon_rate 调整为 0.995-0.999（取决于训练轮数）")
        issues.append("   或者使用线性衰减策略")
    elif final_epsilon > 0.05:
        warnings.append(f"⚠️  Epsilon衰减较慢: 训练{training_episodes}轮后为 {final_epsilon:.4f}")
        warnings.append("   建议进一步降低衰减率或增加训练轮数")
    else:
        print(f"  ✓ Epsilon衰减合理")
    
    # 3. 学习率检查
    lr = setting['DQN']['optimizer_learning_rate']
    if lr > 0.01:
        issues.append(f"❌ 学习率过高: {lr}")
        issues.append("   过高的学习率可能导致训练不稳定，建议使用 0.0001-0.001")
    elif lr < 0.0001:
        warnings.append(f"⚠️  学习率可能过低: {lr}")
        warnings.append("   过低的学习率会导致收敛过慢，建议使用 0.0001-0.001")
    else:
        print(f"\n✓ 学习率: {lr}（合理范围）")
    
    # 4. 经验回放缓冲区大小
    memory_size = setting['DQN']['memory_bank_size']
    num_nodes = setting['NETWORK']['number nodes']
    if memory_size < num_nodes:
        issues.append(f"❌ 经验回放缓冲区过小: {memory_size} < 节点数 {num_nodes}")
        issues.append(f"   建议至少设置为节点数的2-5倍: {num_nodes * 2}-{num_nodes * 5}")
    elif memory_size < num_nodes * 2:
        warnings.append(f"⚠️  经验回放缓冲区较小: {memory_size}")
        warnings.append(f"   建议增加到 {num_nodes * 2}-{num_nodes * 5}")
    else:
        print(f"\n✓ 经验回放缓冲区大小: {memory_size}（合理）")
    
    # 5. 批次大小检查
    batch_size = setting['DQN']['memory_batch_size']
    if batch_size < 16:
        issues.append(f"❌ 批次大小过小: {batch_size}")
        issues.append("   建议使用 32-128 的批次大小")
    elif batch_size > 128:
        warnings.append(f"⚠️  批次大小较大: {batch_size}")
        warnings.append("   过大的批次可能导致训练不稳定，建议使用 32-64")
    else:
        print(f"\n✓ 批次大小: {batch_size}（合理）")
    
    # 6. 目标网络更新频率
    update_freq = setting['Simulation']['num_time_step_to_update_target_network']
    max_steps = setting['Simulation']['max_allowed_time_step_per_episode']
    
    if update_freq < 10:
        issues.append(f"❌ 目标网络更新频率过高: 每 {update_freq} 步更新一次")
        issues.append("   过频繁的更新可能导致训练不稳定，建议每 100-1000 步更新一次")
    elif update_freq > max_steps:
        issues.append(f"❌ 目标网络更新频率过低: 每 {update_freq} 步更新一次，但每轮只有 {max_steps} 步")
        issues.append("   目标网络可能永远不会更新，建议设置为 50-200 步")
    elif update_freq < 50:
        warnings.append(f"⚠️  目标网络更新频率较高: 每 {update_freq} 步更新一次")
        warnings.append("   建议设置为 100-500 步以获得更稳定的训练")
    else:
        print(f"\n✓ 目标网络更新频率: 每 {update_freq} 步（合理）")
    
    # 7. Gamma折扣因子
    gamma = setting['AGENT']['gamma_for_next_q_val']
    if gamma < 0.5:
        warnings.append(f"⚠️  Gamma折扣因子较低: {gamma}")
        warnings.append("   较低的gamma可能导致算法过于短视，建议使用 0.9-0.99")
    elif gamma > 0.99:
        warnings.append(f"⚠️  Gamma折扣因子很高: {gamma}")
        warnings.append("   过高的gamma可能导致训练不稳定，建议使用 0.9-0.99")
    else:
        print(f"\n✓ Gamma折扣因子: {gamma}（合理）")
    
    # 8. 网络负载检查
    initial_packets = setting['NETWORK']['initial num packets']
    max_packets = initial_packets + setting['NETWORK']['max_additional_packets']
    num_nodes = setting['NETWORK']['number nodes']
    capacity = setting['NETWORK']['holding capacity']
    max_total_capacity = num_nodes * capacity
    
    load_ratio = max_packets / max_total_capacity if max_total_capacity > 0 else 0
    if load_ratio > 0.8:
        warnings.append(f"⚠️  网络负载较高: {load_ratio*100:.1f}%")
        warnings.append("   高负载可能导致网络拥塞，影响学习效果")
    else:
        print(f"\n✓ 网络负载: {load_ratio*100:.1f}%（合理）")
    
    # 打印所有问题
    print("\n" + "="*80)
    if issues:
        print("发现的问题:")
        for issue in issues:
            print(f"  {issue}")
        print()
    
    if warnings:
        print("警告:")
        for warning in warnings:
            print(f"  {warning}")
        print()
    
    if not issues and not warnings:
        print("✓ 配置检查通过，未发现明显问题")
        print("  如果仍然不收敛，可能需要:")
        print("  1. 增加训练轮数")
        print("  2. 检查奖励函数设计")
        print("  3. 检查网络结构是否合适")
        print("  4. 考虑使用DDQN或GAT+DDQN")
    
    # 生成改进建议
    print("\n" + "="*80)
    print("改进建议:")
    print("="*80)
    
    improved_config = setting.copy()
    
    if training_episodes < 100:
        improved_config['Simulation']['training_episodes'] = 100
        suggestions.append(f"  训练轮数: {training_episodes} → 100")
    
    if final_epsilon > 0.1:
        # 计算合适的衰减率，使得训练结束时epsilon约为0.01
        target_epsilon = 0.01
        new_decay_rate = (target_epsilon / epsilon) ** (1.0 / improved_config['Simulation']['training_episodes'])
        improved_config['AGENT']['decay_epsilon_rate'] = round(new_decay_rate, 6)
        suggestions.append(f"  Epsilon衰减率: {decay_rate} → {improved_config['AGENT']['decay_epsilon_rate']}")
    
    if lr > 0.01:
        improved_config['DQN']['optimizer_learning_rate'] = 0.001
        suggestions.append(f"  学习率: {lr} → 0.001")
    elif lr < 0.0001:
        improved_config['DQN']['optimizer_learning_rate'] = 0.0005
        suggestions.append(f"  学习率: {lr} → 0.0005")
    
    if memory_size < num_nodes * 2:
        improved_config['DQN']['memory_bank_size'] = num_nodes * 3
        suggestions.append(f"  经验回放缓冲区: {memory_size} → {num_nodes * 3}")
    
    if batch_size < 16:
        improved_config['DQN']['memory_batch_size'] = 32
        suggestions.append(f"  批次大小: {batch_size} → 32")
    
    if update_freq < 50:
        improved_config['Simulation']['num_time_step_to_update_target_network'] = 100
        suggestions.append(f"  目标网络更新频率: {update_freq} → 100")
    
    if suggestions:
        print("\n建议的配置修改:")
        for suggestion in suggestions:
            print(suggestion)
        
        print("\n是否保存改进后的配置到 Setting_improved.json? (y/n): ", end='')
        # 自动保存（非交互模式）
        save_improved = True
        if save_improved:
            with open('Setting_improved.json', 'w', encoding='utf-8') as f:
                json.dump(improved_config, f, indent='\t', ensure_ascii=False)
            print("✓ 已保存改进配置到 Setting_improved.json")
            print("  可以使用该文件替换 Setting.json，或手动对比修改")
    else:
        print("  当前配置已经比较合理，建议:")
        print("  1. 增加训练轮数到 200-500")
        print("  2. 使用更稳定的算法（DDQN 或 GAT+DDQN）")
        print("  3. 检查奖励函数是否合理")
    
    print("\n" + "="*80)
    
    # 计算epsilon衰减曲线
    plot_epsilon_decay(epsilon, decay_rate, training_episodes)
    
    return issues, warnings


def plot_epsilon_decay(initial_epsilon, decay_rate, episodes):
    """绘制epsilon衰减曲线"""
    episodes_range = np.arange(0, episodes + 1)
    epsilon_values = initial_epsilon * (decay_rate ** episodes_range)
    
    plt.figure(figsize=(10, 6))
    plt.plot(episodes_range, epsilon_values, 'b-', linewidth=2, label='当前衰减率')
    
    # 计算推荐的衰减率（使得最后epsilon约为0.01）
    target_epsilon = 0.01
    recommended_decay = (target_epsilon / initial_epsilon) ** (1.0 / episodes)
    recommended_epsilon = initial_epsilon * (recommended_decay ** episodes_range)
    plt.plot(episodes_range, recommended_epsilon, 'r--', linewidth=2, label='推荐衰减率')
    
    plt.axhline(y=0.1, color='orange', linestyle=':', linewidth=1, label='高探索阈值 (0.1)')
    plt.axhline(y=0.01, color='green', linestyle=':', linewidth=1, label='低探索阈值 (0.01)')
    
    plt.xlabel('训练轮次 (Episode)', fontsize=12)
    plt.ylabel('Epsilon (探索率)', fontsize=12)
    plt.title('Epsilon 衰减曲线分析', fontsize=14, fontweight='bold')
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    output_path = 'epsilon_decay_analysis.png'
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"\n✓ Epsilon衰减曲线已保存到: {output_path}")


if __name__ == '__main__':
    try:
        issues, warnings = analyze_config()
        
        if issues:
            print(f"\n⚠️  发现 {len(issues)//2} 个严重问题，建议优先修复")
        if warnings:
            print(f"ℹ️  发现 {len(warnings)//2} 个警告，建议优化")
            
    except Exception as e:
        print(f"错误: {e}")
        import traceback
        traceback.print_exc()


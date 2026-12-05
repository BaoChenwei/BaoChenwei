"""
算法对比脚本
依次运行 DQN、DDQN、GAT-DDQN、Dueling-DDQN、GAT-Dueling-DDQN，并生成对比结果
"""
import sys
import os

if sys.platform == 'win32':
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8')

# 解决OpenMP库冲突问题（必须在导入torch/numpy之前设置）
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
os.environ['OMP_NUM_THREADS'] = '1'  # 限制OpenMP线程数，避免冲突

from datetime import datetime
import torch
import torch.nn.functional as F
import time
import matplotlib.pyplot as plt
import matplotlib
import json
import numpy as np
import copy
import shutil
import importlib
import signal
import gc
import argparse
import random
from routing_metrics import make_test_record, initialize_test_csv, append_test_record
matplotlib.use('Agg')

# 导入设备管理工具
from device_utils import print_device_info, set_device_preferences

# 设置设备偏好并显示设备信息
set_device_preferences()
print_device_info()

# 注册信号处理器，在程序被kill前保存数据
def signal_handler(sig, frame):
    """处理SIGTERM和SIGINT信号，在程序退出前保存数据"""
    print("\n\n收到终止信号，正在保存数据...")
    sys.exit(0)

signal.signal(signal.SIGTERM, signal_handler)
signal.signal(signal.SIGINT, signal_handler)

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
            # 设置默认字体为中文宋体
            plt.rcParams['font.sans-serif'] = [chinese_font] + [f for f in chinese_fonts if f != chinese_font] + plt.rcParams['font.sans-serif']
            print(f"  已设置中文字体: {chinese_font}")
        else:
            plt.rcParams['font.sans-serif'] = chinese_fonts + ['DejaVu Sans', 'sans-serif']
            print(f"  警告: 未找到中文字体，使用默认字体")
        
        if english_font:
            # 设置serif字体为Times New Roman（用于英文）
            plt.rcParams['font.serif'] = [english_font] + [f for f in english_fonts if f != english_font] + plt.rcParams['font.serif']
            print(f"  已设置英文字体: {english_font}")
        
        # 创建全局字体属性对象，用于混合中英文文本
        # 对于包含中文的文本，使用sans-serif（宋体）
        # 对于纯英文文本，可以使用serif（Times New Roman）
        plt.rcParams['font.family'] = 'sans-serif'  # 默认使用sans-serif（中文宋体）
        
    except Exception as e:
        # 如果字体检测失败，使用默认配置并禁用警告
        plt.rcParams['font.sans-serif'] = chinese_fonts + ['DejaVu Sans', 'sans-serif']
        plt.rcParams['font.serif'] = english_fonts + ['DejaVu Serif', 'serif']
        warnings.filterwarnings('ignore', category=UserWarning, module='matplotlib')
        print(f"  字体设置警告: {e}")
    
    plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
    plt.rcParams['figure.autolayout'] = True
    plt.rcParams['figure.dpi'] = 300
    
    # 禁用字体警告（如果找不到特定字体）
    warnings.filterwarnings('ignore', category=UserWarning, module='matplotlib', message='.*Glyph.*missing.*')

setup_fonts()

'''打开包含学习参数的文件Setting.json. '''
with open('Setting.json') as f:
    setting = json.load(f)
script_dir = os.path.dirname(os.path.abspath(__file__))

# 定义算法配置
algorithms = [
    {
        'name': 'DQN',
        'use_ddqn': 0,
        'use_gat': 0,
        'color': 'blue',
        'marker': 'o'
    },
    {
        'name': 'DDQN',
        'use_ddqn': 1,
        'use_gat': 0,
        'color': 'green',
        'marker': 's'
    },
    {
        'name': 'GAT-DDQN',
        'use_ddqn': 1,
        'use_gat': 1,
        'color': 'red',
        'marker': '^'
    },
    {
        'name': 'Dueling-DDQN',
        'use_ddqn': 1,
        'use_gat': 0,
        'use_dueling': 1,
        'color': '#ff7f0e',
        'marker': 'D'
    },
    {
        'name': 'GAT-Dueling-DDQN',
        'use_ddqn': 1,
        'use_gat': 1,
        'use_dueling': 1,
        'color': '#9467bd',
        'marker': 'P'
    }
]

def run_algorithm(alg_config):
    """
    运行单个算法并返回结果
    """
    print("\n" + "="*80)
    print(f"开始运行算法: {alg_config['name']}")
    print("="*80 + "\n")
    
    # 用于记录错误信息
    error_log = []
    if alg_config.get('seed') is not None:
        random.seed(alg_config['seed'])
        np.random.seed(alg_config['seed'])
        torch.manual_seed(alg_config['seed'])
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(alg_config['seed'])
    
    # 更新配置并保存到文件
    setting['DQN']['use_ddqn'] = alg_config['use_ddqn']
    setting['DQN']['use_gat'] = alg_config['use_gat']
    setting['DQN']['use_dueling'] = alg_config.get('use_dueling', 0)
    
    # 保存更新后的配置到文件
    with open('Setting.json', 'w', encoding='utf-8') as f:
        json.dump(setting, f, indent='\t', ensure_ascii=False)
    
    # 重新加载模块以读取新配置
    import neural_network
    import our_agent
    import our_env
    importlib.reload(neural_network)
    importlib.reload(our_agent)
    importlib.reload(our_env)
    
    # 重新导入更新后的类
    from our_env import dynetworkEnv
    from our_agent import QAgent
    
    # 路由的轮数rounds
    numEpisode = setting["Simulation"]["training_episodes"]
    # 每轮训练允许的最大时间步长
    time_steps = setting["Simulation"]["max_allowed_time_step_per_episode"]
    # 如果要在训练（learning）时生成统计图表则设为true
    learning_plot = setting["Simulation"]["learning_plot"]
    # 在进行不同网络负载下的测试时如果需要生成图表则设为TRUE
    comparison_plots = False  # 对比模式下不单独生成图表
    plot_opt = setting["Simulation"]["plot_routing_network"]
    # target_update是在更新网络之前需要等待的步骤数
    TARGET_UPDATE = setting["Simulation"]["num_time_step_to_update_target_network"]
    
    # 创建CSV文件用于保存训练结果（使用时间戳命名，精确到分钟）
    import csv
    csv_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_filename = f"{alg_config['name']}_{csv_timestamp}.csv"
    csv_filepath = os.path.join(script_dir, csv_filename)
    
    # 创建CSV文件并写入表头
    with open(csv_filepath, 'w', newline='', encoding='utf-8') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow([
            'Episode', 'Avg_Delivery_Time', 'Avg_Inference_Time', 'Max_Queue_Length', 'Avg_Queue_Length',
            'Node_Congestion_Rate', 'Empty_Node_Percentage', 'Rejection_Rate',
            'Epsilon', 'Reward_Diff', 'Episode_Time', 'Time_Steps',
            'Total_Reward', 'Avg_Reward', 'Reward_Count', 'Delivered_Packets', 'Delivery_Rate'
        ])
    print(f"训练结果将保存到: {csv_filename}")
    
    starting_size = setting["Simulation"]["test_network_load_min"]
    ending_size = setting["Simulation"]["test_network_load_max"] + \
        setting["Simulation"]["test_network_load_step_size"]
    step_size = setting["Simulation"]["test_network_load_step_size"]
    network_load = np.arange(starting_size, ending_size, step_size)
    for i in network_load:
        if i <= 0:
            print("Error: Network load must be positive.")
            sys.exit()
    trials = setting["Simulation"]["test_trials_per_load"]
    
    # 建立环境（使用更新后的配置）
    env = dynetworkEnv(1)
    env.reset(setting['NETWORK']['initial num packets'])
    
    # 创建智能体（使用更新后的配置）
    agent = QAgent(env.dynetwork)
    
    # 如果使用GAT，检查内存使用情况和性能
    if setting['DQN']['use_gat']:
        num_nodes = env.nnodes
        batch_size = agent.config['batch_size']
        print(f"  网络节点数: {num_nodes}")
        print(f"  批次大小: {batch_size}")
        
        # 计算内存估算
        adj_memory_mb = num_nodes * num_nodes * 4 / 1024 / 1024
        print(f"  GAT网络内存估算: ~{adj_memory_mb:.2f} MB (邻接矩阵)")
        
        # 性能估算和警告
        if num_nodes > 300:
            print(f"  ⚠️  警告: 节点数较多 ({num_nodes})，GAT网络计算量很大")
            print(f"      - 每个时间步需要计算 {num_nodes}×{num_nodes} = {num_nodes*num_nodes:,} 个注意力元素")
            print(f"      - 预计每个时间步耗时: {num_nodes*num_nodes/10000:.1f}-{num_nodes*num_nodes/5000:.1f} 秒")
            print(f"  优化建议:")
            print(f"      1. 减少节点数 (当前: {num_nodes})，建议: ≤200")
            print(f"      2. 减少批次大小 (当前: {batch_size})，建议: ≤8")
            print(f"      3. 如果必须使用大网络，考虑使用CPU模式（可能更稳定）")
        elif num_nodes > 200:
            print(f"  ⚠️  注意: 节点数较多 ({num_nodes})，GAT网络可能较慢")
            print(f"      建议批次大小: ≤{min(16, batch_size*2)}")
        
        if batch_size > 16:
            print(f"  ⚠️  警告: 批次大小较大 ({batch_size})，GAT网络可能很慢")
            print(f"      建议: 减少到 8-16 以提高速度")
        
        env.update_adjacency_for_gat()
    if agent.config['update_less'] == False:
        agent.config["update_models"][:, :] = True
    
    # 检查有效的输入配置
    if agent.config["sample_memory"]+agent.config["recent_memory"]+agent.config["priority_memory"] != 1:
        print("Error: Check memory type!")
        sys.exit()
    
    # 需要统计的指标
    avg_deliv_learning = []
    maxNumPkts_learning = []
    avg_q_len_learning = []
    avg_perc_at_capacity_learning = []
    rejectionNums_learning = []
    avg_perc_empty_nodes_learning = []
    
    # 确保GAT网络的邻接矩阵已正确设置
    if setting['DQN']['use_gat']:
        # 再次确保邻接矩阵已更新（防止在reset后丢失）
        env.update_adjacency_for_gat()
        # 验证邻接矩阵是否正确设置
        if env.dqn[0].adjacency_matrix is None:
            print("警告: GAT网络的邻接矩阵未设置，尝试重新设置...")
            env.update_adjacency_for_gat()
        # 验证邻接矩阵维度
        try:
            adj = env.dqn[0].adjacency_matrix
            if adj is not None:
                if isinstance(adj, np.ndarray):
                    print(f"  邻接矩阵形状: {adj.shape}, 节点数: {env.nnodes}")
                    if adj.shape[0] != env.nnodes or adj.shape[1] != env.nnodes:
                        print(f"  警告: 邻接矩阵维度 ({adj.shape}) 与节点数 ({env.nnodes}) 不匹配！")
        except Exception as e:
            print(f"  警告: 检查邻接矩阵时出错: {e}")
    
    # 安全地初始化 past_reward
    try:
        past_reward = env.helper_calc_reward()
        print(f"  初始化奖励计算成功")
    except Exception as e:
        error_msg = f"初始化奖励计算失败: {str(e)}"
        print(f"  错误: {error_msg}")
        print(f"  将使用零向量作为初始奖励")
        error_log.append(error_msg)
        # 创建一个零向量作为初始奖励（维度为节点数）
        # 确保torch已经导入（在文件开头已导入）
        try:
            # 获取神经网络所在的设备
            device = env.dqn[0].device
            past_reward = torch.zeros(env.nnodes, device=device)
        except Exception as e2:
            print(f"  警告: 无法获取设备信息，使用CPU: {e2}")
            # 如果获取设备失败，使用CPU
            past_reward = torch.zeros(env.nnodes, device=torch.device('cpu'))
        import traceback
        traceback.print_exc()
    
    dqn0to1_reward_diff = []
    total_reward_learning, avg_reward_learning, reward_count_learning = [], [], []
    delivery_rate_learning = []
    
    # 训练阶段
    print(f"\n开始训练 {alg_config['name']}...")
    print(f"  配置信息:")
    print(f"    - 训练轮数: {numEpisode}")
    print(f"    - 每轮最大时间步: {time_steps}")
    print(f"    - 网络节点数: {env.nnodes}")
    print(f"    - 批次大小: {agent.config['batch_size']}")
    print(f"    - 使用GAT: {setting['DQN']['use_gat']}")
    if setting['DQN']['use_gat']:
        print(f"    - GAT网络数量: {len(env.dqn)} (每个节点一个)")
        print(f"    - 预计每个时间步耗时: 可能较长（取决于网络规模）")
    # 显示使用的设备（torch已在文件开头导入）
    device_info = "CUDA" if torch.cuda.is_available() else "CPU"
    print(f"    - 计算设备: {device_info}")
    if torch.cuda.is_available():
        print(f"    - GPU名称: {torch.cuda.get_device_name(0)}")
    
    # 如果初始化失败，至少记录错误信息到CSV
    if len(error_log) > 0:
        try:
            with open(csv_filepath, 'a', newline='', encoding='utf-8') as csvfile:
                writer = csv.writer(csvfile)
                writer.writerow(['ERROR', '初始化失败', ', '.join(error_log), '', '', '', '', '', '', '', ''])
            print(f"  已记录错误信息到CSV")
        except Exception as e:
            print(f"  无法写入错误信息到CSV: {e}")
    
    training_steps = 0
    for i_episode in range(numEpisode):
        agent.begin_training_episode(i_episode)
        print(f"---------- {alg_config['name']} Episode: {i_episode+1}/{numEpisode} ----------")
        step = []
        deliveries = []
        start = time.time()
        episode_start_time = datetime.now()
        
        # 初始化决策时间列表（用于记录推理时间，训练阶段通常不测量，所以可能为空）
        if hasattr(env, '_decision_times'):
            env._decision_times = []
        print(f"  Episode {i_episode+1} 开始时间: {episode_start_time.strftime('%H:%M:%S')}")
        
        # 定期清理内存（每5个episode）
        if i_episode > 0 and i_episode % 5 == 0:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print(f"  已清理内存缓存 (Episode {i_episode+1})")
        
        for t in range(time_steps):
            step_start_time = time.time()
            
            # 每5个时间步打印一次进度（GAT网络可能很慢），第一个时间步立即打印
            if (t+1) % 5 == 0 or t == 0:
                elapsed = time.time() - start
                print(f"  Time step {t+1:4d}/{time_steps} | 已用时间: {elapsed:.1f}s | "
                      f"交付: {env.dynetwork._deliveries:5d} | Epsilon: {agent.config['epsilon']:.4f}")
                sys.stdout.flush()  # 强制刷新输出
            
            # 如果第一个时间步超过30秒还没完成，给出警告
            if t == 0:
                print(f"  开始执行第一个时间步的 updateWhole...")
                sys.stdout.flush()
            
            try:
                env.updateWhole(agent)
            except Exception as e:
                print(f"  ❌ 错误: Time step {t+1} 的 updateWhole 失败: {e}")
                import traceback
                traceback.print_exc()
                raise
            
            # 监控updateWhole的执行时间
            update_time = time.time() - step_start_time
            if update_time > 5.0:  # 如果单个时间步超过5秒，警告
                print(f"  ⚠️  警告: Time step {t+1} 的 updateWhole 耗时 {update_time:.2f} 秒（可能较慢）")
            
            learn_start_time = time.time()
            if agent.config['update_less']:
                agent.config["update_models"][:, :] = True
                for destination_node in range(len(agent.config["update_models"][0, :])):
                    agent.learn(env.dqn[destination_node],
                                None, 0, 0, destination_node)
                agent.config["update_models"][:, :] = False
            
            # 监控learn的执行时间
            learn_time = time.time() - learn_start_time
            if learn_time > 10.0:  # 如果学习步骤超过10秒，警告
                print(f"  ⚠️  警告: Time step {t+1} 的 learn 耗时 {learn_time:.2f} 秒（可能较慢）")
                if setting['DQN']['use_gat']:
                    print(f"      GAT网络可能计算较慢，建议检查网络规模或批次大小")
            
            if plot_opt:
                env.render()
            
            step.append(t)
            deliveries.append(copy.deepcopy(env.dynetwork._deliveries))
            training_steps += 1
            if training_steps % TARGET_UPDATE == 0:
                env.update_target_weights()
            
            if (env.dynetwork._deliveries >= (env.npackets + env.dynetwork._max_initializations)):
                print(f"完成！在 {t + 1} 个时间步内完成")
                break
        
        end = time.time()
        episode_time = end - start
        episode_end_time = datetime.now()
        
        # 打印Episode时间信息
        print(f"  Episode {i_episode+1} 完成时间: {episode_end_time.strftime('%H:%M:%S')} | "
              f"耗时: {episode_time:.2f} 秒 ({episode_time/60:.2f} 分钟)")
        
        # 如果单个episode超过30分钟，给出警告
        if episode_time > 1800:
            print(f"  ⚠️  警告: Episode {i_episode+1} 耗时过长 ({episode_time/60:.2f} 分钟)")
            print(f"      GAT-DDQN 可能计算较慢，建议:")
            print(f"      1. 减少网络节点数 (当前: {env.nnodes})")
            print(f"      2. 减少批次大小 (当前: {agent.config['batch_size']})")
            print(f"      3. 减少训练轮数 (当前: {numEpisode})")
        
        # 计算统计数据
        stats = env.episode_reward_stats()
        total_reward_learning.append(stats['total_reward'])
        avg_reward_learning.append(stats['avg_reward'])
        reward_count_learning.append(stats['reward_count'])
        generated = env.npackets + env.dynetwork._initializations
        delivery_rate = env.dynetwork._deliveries / generated if generated else 0.0
        delivery_rate_learning.append(delivery_rate)
        print(f"  回合累计奖励: {stats['total_reward']:.2f} | 平均转发奖励: {stats['avg_reward']:.4f}")
        avg_deliv = env.calc_avg_delivery()
        maxNumPkts = env.dynetwork._max_queue_length
        avg_q_len = np.average(env.dynetwork._avg_q_len_arr) if len(env.dynetwork._avg_q_len_arr) > 0 else 0
        avg_perc_at_capacity = ((np.sum(env.dynetwork._num_capacity_node)/np.sum(env.dynetwork._num_working_node))/t) * 100 if (np.sum(env.dynetwork._num_working_node) > 0 and t > 0) else 0
        avg_perc_empty = (((np.sum(env.dynetwork._num_empty_node))/env.dynetwork.num_nodes)/t) * 100 if (t > 0 and env.dynetwork.num_nodes > 0) else 0
        rejection_rate = env.dynetwork._rejections/(env.dynetwork._initializations + env.npackets) if (env.dynetwork._initializations + env.npackets) > 0 else 0
        
        # 保存到列表
        avg_deliv_learning.append(avg_deliv)
        maxNumPkts_learning.append(maxNumPkts)
        avg_q_len_learning.append(avg_q_len)
        avg_perc_at_capacity_learning.append(avg_perc_at_capacity)
        avg_perc_empty_nodes_learning.append(avg_perc_empty)
        rejectionNums_learning.append(rejection_rate)
        
        # 计算平均推理时间（毫秒）- 从环境中获取决策时间
        avg_inference_time_ms = 0.0
        if hasattr(env, '_decision_times') and len(env._decision_times) > 0:
            avg_inference_time_ms = np.mean(env._decision_times) * 1000  # 转换为毫秒
        
        # 打印 Episode 统计信息
        print(f"Episode {i_episode+1} | 交付: {env.dynetwork._deliveries}/{env.npackets + env.dynetwork._max_initializations} | "
              f"平均交付时间: {avg_deliv:.2f} 步 | Epsilon: {agent.config['epsilon']:.6f}")
        
        # 安全地计算奖励差异
        try:
            reward = env.helper_calc_reward()
            # 确保 past_reward 和 reward 维度匹配
            if past_reward.shape != reward.shape:
                print(f"  警告: 奖励维度不匹配 (past: {past_reward.shape}, current: {reward.shape})")
                # 调整维度
                min_dim = min(past_reward.shape[0], reward.shape[0])
                past_reward = past_reward[:min_dim]
                reward = reward[:min_dim]
            
            # 避免除以零
            past_norm = torch.norm(past_reward)
            if past_norm > 1e-8:
                diff = torch.norm(past_reward - reward) / past_norm
            else:
                diff = torch.norm(past_reward - reward)
            
            past_reward = reward
            diff_value = diff.item() if isinstance(diff, torch.Tensor) else float(diff)
        except Exception as e:
            print(f"  警告: 计算奖励差异时出错: {e}")
            diff_value = 0.0  # 使用默认值
        
        dqn0to1_reward_diff.append(diff_value)
        
        # 保存当前episode的结果到CSV（实时保存，即使中途停止也能保留数据）
        try:
            with open(csv_filepath, 'a', newline='', encoding='utf-8') as csvfile:
                writer = csv.writer(csvfile)
                writer.writerow([
                    i_episode + 1,
                    round(avg_deliv, 4),  # Avg_Delivery_Time
                    round(avg_inference_time_ms, 4),  # Avg_Inference_Time (毫秒)
                    maxNumPkts,
                    round(avg_q_len, 4),
                    round(avg_perc_at_capacity, 4),
                    round(avg_perc_empty, 4),
                    round(rejection_rate, 6),
                    round(agent.config['epsilon'], 6),
                    round(diff_value, 6),
                    round(episode_time, 2),
                    t + 1,
                    stats['total_reward'], stats['avg_reward'], stats['reward_count'],
                    env.dynetwork._deliveries, delivery_rate
                ])
                csvfile.flush()  # 立即刷新到磁盘
                os.fsync(csvfile.fileno())  # 强制写入磁盘
            if (i_episode + 1) % 10 == 0:  # 每10个episode打印一次保存信息
                print(f"  ✓ 结果已保存到CSV: Episode {i_episode+1}")
        except Exception as e:
            print(f"  ⚠️  保存CSV时出错: {e}")
        
        # 每5个episode清理一次内存
        if (i_episode + 1) % 5 == 0:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        
        env.reset(setting['NETWORK']['initial num packets'])
        if setting['DQN']['use_gat']:
            env.update_adjacency_for_gat()
        # reward_slice = np.array(dqn0to1_reward_diff[-5:])
        # if ((reward_slice < 0.05).sum() == 5):
        #     numEpisode = i_episode + 1
        #     break
    
    print(f"\n{alg_config['name']} 训练完成！")
    
    # 测试阶段
    agent.config['epsilon'] = 0.0001
    agent.config['decay_rate'] = 1
    
    print(f"\n开始测试 {alg_config['name']}...")
    test_csv_filepath = os.path.join(script_dir, f"{alg_config['name']}_test_{csv_timestamp}.csv")
    initialize_test_csv(test_csv_filepath)
    print(f"负载测试记录将保存到: {test_csv_filepath}")
    avg_deliv = []
    maxNumPkts = []
    avg_q_len = []
    avg_perc_at_capacity = []
    rejectionNums = []
    avg_perc_empty_nodes = []
    avg_decision_times = []  # 记录平均决策时间（推理时间）
    test_throughput, test_delivery_rate = [], []
    
    for i in range(len(network_load)):
        curLoad = network_load[i]
        print(f"  测试负载: {curLoad}")
        
        for currTrial in range(trials):
            env.reset(curLoad)
            if setting['DQN']['use_gat']:
                env.update_adjacency_for_gat()
            
            # 初始化决策时间列表（每个trial重置）
            if hasattr(env, '_decision_times'):
                env._decision_times = []
            
            for t in range(time_steps):
                env.updateWhole(agent, learn=False)
                
                if (env.dynetwork._deliveries >= (env.npackets + env.dynetwork._max_initializations)):
                    break
            
            # 统计测试结果
            record = make_test_record(env, alg_config['name'], curLoad, currTrial + 1, t + 1)
            append_test_record(test_csv_filepath, record)
            avg_deliv.append(record['Avg_Delivery_Time'])
            test_throughput.append(record['Throughput_Packets_Per_Step'])
            test_delivery_rate.append(record['Delivery_Rate'])
            maxNumPkts.append(env.dynetwork._max_queue_length)
            avg_q_len.append(np.average(env.dynetwork._avg_q_len_arr) if len(env.dynetwork._avg_q_len_arr) > 0 else 0)
            avg_perc_at_capacity.append(
                np.sum(env.dynetwork._num_capacity_node) / np.sum(env.dynetwork._num_working_node) * 100 
                if np.sum(env.dynetwork._num_working_node) > 0 else 0)
            avg_perc_empty_nodes.append(
                (np.sum(env.dynetwork._num_empty_node) / env.dynetwork.num_nodes / t) * 100 
                if (t > 0 and env.dynetwork.num_nodes > 0) else 0)
            rejectionNums.append(env.dynetwork._rejections /
                                 (env.dynetwork._initializations + env.npackets) 
                                 if (env.dynetwork._initializations + env.npackets) > 0 else 0)
            
            # 从环境中获取决策时间（推理时间）
            if hasattr(env, '_decision_times') and len(env._decision_times) > 0:
                avg_decision_time_ms = np.mean(env._decision_times)
            else:
                avg_decision_time_ms = 0.0
            avg_decision_times.append(avg_decision_time_ms)
    
    print(f"{alg_config['name']} 测试完成！\n")
    
    # 返回结果
    return {
        'name': alg_config['name'],
        'color': alg_config['color'],
        'marker': alg_config['marker'],
        # 训练结果
        'train': {
            'avg_deliv': avg_deliv_learning,
            'maxNumPkts': maxNumPkts_learning,
            'avg_q_len': avg_q_len_learning,
            'avg_perc_at_capacity': avg_perc_at_capacity_learning,
            'avg_perc_empty': avg_perc_empty_nodes_learning,
            'rejection_rate': rejectionNums_learning,
            'reward_diff': dqn0to1_reward_diff,
            'total_reward': total_reward_learning,
            'avg_reward': avg_reward_learning,
            'reward_count': reward_count_learning,
            'delivery_rate': delivery_rate_learning
        },
        # 测试结果
        'test': {
            'avg_deliv': avg_deliv,
            'maxNumPkts': maxNumPkts,
            'avg_q_len': avg_q_len,
            'avg_perc_at_capacity': avg_perc_at_capacity,
            'avg_perc_empty': avg_perc_empty_nodes,
            'rejection_rate': rejectionNums,
            'avg_decision_time': avg_decision_times,  # 平均决策时间（毫秒）
            'throughput': test_throughput,
            'delivery_rate': test_delivery_rate
        },
        'network_load': network_load,
        'trials': trials
    }


def plot_comparison(results, output_dir, timestamp=None):
    """
    生成对比图表
    
    参数:
        results: 算法结果列表
        output_dir: 输出目录
        timestamp: 时间戳（用于文件命名，精确到分钟）
    """
    print("\n生成对比图表...")
    
    # 创建对比结果目录
    comparison_dir = os.path.join(output_dir, 'comparison/')
    if not os.path.isdir(comparison_dir):
        os.makedirs(comparison_dir)
    
    # 如果没有提供时间戳，使用当前时间（精确到分钟）
    if timestamp is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    
    network_load_all = results[0]['network_load']
    trials = results[0]['trials']
    
    # 1. 平均交付时间对比（测试阶段）- 按网络负载分组计算平均值
    plt.clf()
    plt.figure(figsize=(10, 6))
    for result in results:
        x_test = np.repeat(network_load_all, trials)
        y_test = np.array(result['test']['avg_deliv'])
        
        # 按网络负载分组计算平均值和标准差
        unique_loads = np.unique(network_load_all)
        means = []
        stds = []
        for load in unique_loads:
            mask = x_test == load
            if np.any(mask):
                means.append(np.mean(y_test[mask]))
                stds.append(np.std(y_test[mask]))
            else:
                means.append(0)
                stds.append(0)
        
        means = np.array(means)
        stds = np.array(stds)
        
        # 绘制折线图，带误差条
        plt.plot(unique_loads, means, marker=result['marker'], markersize=8, 
                linewidth=2, label=result['name'], color=result['color'], alpha=0.8)
        plt.fill_between(unique_loads, means - stds, means + stds, 
                        alpha=0.2, color=result['color'])
    
    plt.title("算法对比：平均交付时间 vs 网络负载", fontsize=14, fontweight='bold')
    plt.xlabel('数据包数量', fontsize=12)
    plt.ylabel('平均交付时间 (时间步)', fontsize=12)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(comparison_dir, f"comparison_avg_deliv_{timestamp}.png"), dpi=300)
    plt.close()
    print(f"  ✓ 平均交付时间对比图已保存: comparison_avg_deliv_{timestamp}.png")
    
    # Older test CSVs do not contain queue statistics; never invent them.
    if all('maxNumPkts' in result['test'] for result in results):
        _plot_saved_max_queue(results, network_load_all, trials, comparison_dir, timestamp)

    _plot_remaining_comparison(results, network_load_all, trials, comparison_dir, timestamp)


def _plot_saved_max_queue(results, network_load_all, trials, comparison_dir, timestamp):
    # 2. 最大队列长度对比（测试阶段）- 按网络负载分组计算平均值
    plt.clf()
    plt.figure(figsize=(10, 6))
    for result in results:
        x_test = np.repeat(network_load_all, trials)
        y_test = np.array(result['test']['maxNumPkts'])
        
        # 按网络负载分组计算平均值和标准差
        unique_loads = np.unique(network_load_all)
        means = []
        stds = []
        for load in unique_loads:
            mask = x_test == load
            if np.any(mask):
                means.append(np.mean(y_test[mask]))
                stds.append(np.std(y_test[mask]))
            else:
                means.append(0)
                stds.append(0)
        
        means = np.array(means)
        stds = np.array(stds)
        
        # 绘制折线图，带误差条
        plt.plot(unique_loads, means, marker=result['marker'], markersize=8, 
                linewidth=2, label=result['name'], color=result['color'], alpha=0.8)
        plt.fill_between(unique_loads, means - stds, means + stds, 
                        alpha=0.2, color=result['color'])
    
    plt.title("算法对比：最大队列长度 vs 网络负载", fontsize=14, fontweight='bold')
    plt.xlabel('数据包数量', fontsize=12)
    plt.ylabel('最大队列长度', fontsize=12)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(comparison_dir, f"comparison_maxNumPkts_{timestamp}.png"), dpi=300)
    plt.close()
    print(f"  ✓ 最大队列长度对比图已保存: comparison_maxNumPkts_{timestamp}.png")
    

def _plot_remaining_comparison(results, network_load_all, trials, comparison_dir, timestamp):
    # 辅助函数：按网络负载分组并绘制
    def plot_grouped_comparison(results, metric_key, title, ylabel, comparison_dir, timestamp):
        if not all(metric_key in result['test'] for result in results):
            print(f"  跳过测试指标 {metric_key}：CSV 未保存该指标")
            return
        plt.clf()
        plt.figure(figsize=(10, 6))
        for result in results:
            x_test = np.repeat(network_load_all, trials)
            y_test = np.array(result['test'][metric_key])
            
            # 按网络负载分组计算平均值和标准差
            unique_loads = np.unique(network_load_all)
            means = []
            stds = []
            for load in unique_loads:
                mask = x_test == load
                if np.any(mask):
                    means.append(np.mean(y_test[mask]))
                    stds.append(np.std(y_test[mask]))
                else:
                    means.append(0)
                    stds.append(0)
            
            means = np.array(means)
            stds = np.array(stds)
            
            # 绘制折线图，带误差条
            plt.plot(unique_loads, means, marker=result['marker'], markersize=8, 
                    linewidth=2, label=result['name'], color=result['color'], alpha=0.8)
            plt.fill_between(unique_loads, means - stds, means + stds, 
                            alpha=0.2, color=result['color'])
        
        plt.title(title, fontsize=14, fontweight='bold')
        plt.xlabel('数据包数量', fontsize=12)
        plt.ylabel(ylabel, fontsize=12)
        plt.legend(fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        filename = f"comparison_{metric_key}_{timestamp}.png"
        plt.savefig(os.path.join(comparison_dir, filename), dpi=300)
        plt.close()
        print(f"  ✓ {title}已保存: {filename}")
    
    # 3. 平均队列长度对比（测试阶段）
    plot_grouped_comparison(results, 'avg_q_len', "算法对比：平均队列长度 vs 网络负载", 
                           '平均队列长度', comparison_dir, timestamp)
    
    # 4. 节点拥塞率对比（测试阶段）
    plot_grouped_comparison(results, 'avg_perc_at_capacity', "算法对比：节点拥塞率 vs 网络负载", 
                           '节点拥塞率 (%)', comparison_dir, timestamp)
    
    # 5. 拒绝率对比（测试阶段）
    plot_grouped_comparison(results, 'rejection_rate', "算法对比：拒绝率 vs 网络负载", 
                           '拒绝率', comparison_dir, timestamp)
    
    # 8. 决策时间对比（测试阶段）- 推理时间
    if all('avg_decision_time' in result['test'] for result in results):
        plt.clf()
        plt.figure(figsize=(10, 6))
        for result in results:
            x_test = np.repeat(network_load_all, trials)
            y_test = np.array(result['test']['avg_decision_time'])
            
            # 按网络负载分组计算平均值和标准差
            unique_loads = np.unique(network_load_all)
            means = []
            stds = []
            for load in unique_loads:
                mask = x_test == load
                if np.any(mask):
                    means.append(np.mean(y_test[mask]))
                    stds.append(np.std(y_test[mask]))
                else:
                    means.append(0)
                    stds.append(0)
            
            means = np.array(means)
            stds = np.array(stds)
            
            # 绘制折线图，带误差条
            plt.plot(unique_loads, means, marker=result['marker'], markersize=8, 
                    linewidth=2, label=result['name'], color=result['color'], alpha=0.8)
            plt.fill_between(unique_loads, means - stds, means + stds, 
                            alpha=0.2, color=result['color'])
        
        plt.title("算法对比：平均决策时间（推理时间） vs 网络负载", fontsize=14, fontweight='bold')
        plt.xlabel('数据包数量', fontsize=12)
        plt.ylabel('平均决策时间 (毫秒)', fontsize=12)
        plt.legend(fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(comparison_dir, f"comparison_decision_time_{timestamp}.png"), dpi=300)
        plt.close()
        print(f"  ✓ 平均决策时间对比图已保存: comparison_decision_time_{timestamp}.png")
    
    # 6. 训练过程对比：平均交付时间
    plt.clf()
    plt.figure(figsize=(10, 6))
    for result in results:
        episodes = list(range(1, len(result['train']['avg_deliv']) + 1))
        plt.plot(episodes, result['train']['avg_deliv'], 
                label=result['name'], color=result['color'], marker=result['marker'], 
                linewidth=2, markersize=6, alpha=0.8)
    plt.title("算法对比：训练过程 - 平均交付时间", fontsize=14, fontweight='bold')
    plt.xlabel('Episode', fontsize=12)
    plt.ylabel('平均交付时间 (时间步)', fontsize=12)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(comparison_dir, f"comparison_train_avg_deliv_{timestamp}.png"), dpi=300)
    plt.close()
    print(f"  ✓ 训练过程平均交付时间对比图已保存: comparison_train_avg_deliv_{timestamp}.png")
    
    # Actual environment rewards; model-output drift is a separate diagnostic.
    for metric, label in [('total_reward', '回合累计奖励'), ('avg_reward', '平均转发奖励')]:
        if all(metric in result['train'] for result in results):
            fig, ax = plt.subplots(figsize=(10, 6))
            for result in results:
                values = result['train'][metric]
                ax.plot(range(1, len(values) + 1), values, marker=result['marker'],
                        color=result['color'], label=result['name'])
            ax.set(xlabel='Episode', ylabel=label, title=f'算法对比：训练过程 - {label}')
            ax.legend()
            ax.grid(True, alpha=0.3)
            fig.tight_layout()
            filename = 'comparison_train_reward' if metric == 'total_reward' else 'comparison_train_avg_reward'
            fig.savefig(os.path.join(comparison_dir, f'{filename}_{timestamp}.png'), dpi=300)
            plt.close(fig)
    # Fixed-state output drift, not earned reward.
    plt.clf()
    plt.figure(figsize=(10, 6))
    for result in results:
        episodes = list(range(2, len(result['train']['reward_diff']) + 1))
        plt.plot(episodes, result['train']['reward_diff'][1:], 
                label=result['name'], color=result['color'], marker=result['marker'], 
                linewidth=2, markersize=6, alpha=0.8)
    plt.title("算法对比：训练过程 - 固定状态模型输出变化", fontsize=14, fontweight='bold')
    plt.xlabel('Episode', fontsize=12)
    plt.ylabel('模型输出相对变化', fontsize=12)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(comparison_dir, f"comparison_train_output_change_{timestamp}.png"), dpi=300)
    plt.close()
    print(f"  ✓ 模型输出变化诊断图已保存: comparison_train_output_change_{timestamp}.png")
    
    print("\n所有对比图表已生成完成！")


def save_data_with_plot(data, filepath, title=None, xlabel='索引', ylabel='值', x_data=None, scatter=False, group_by_x=False):
    """
    保存数据为 .npy 文件，并同时生成对应的图片
    
    参数:
        data: 要保存的数据（numpy array）
        filepath: 保存路径（不含扩展名）
        title: 图片标题
        xlabel: X轴标签
        ylabel: Y轴标签
        x_data: X轴数据（如果为None，则使用索引）
        scatter: 是否使用散点图（True）或折线图（False）
        group_by_x: 如果为True，按x_data分组计算平均值和标准差（用于测试数据）
    """
    # 保存 .npy 文件
    np.save(filepath, data)
    
    # 生成图片
    plt.clf()
    plt.figure(figsize=(10, 6))
    
    if x_data is None:
        x_data = np.arange(len(data)) if data.ndim == 1 else np.arange(data.shape[0])
    
    # 如果group_by_x为True，按x_data分组计算平均值和标准差
    if group_by_x and len(x_data) == len(data):
        unique_x = np.unique(x_data)
        means = []
        stds = []
        for x_val in unique_x:
            mask = x_data == x_val
            if np.any(mask):
                means.append(np.mean(data[mask]))
                stds.append(np.std(data[mask]))
            else:
                means.append(0)
                stds.append(0)
        
        means = np.array(means)
        stds = np.array(stds)
        
        # 绘制折线图，带误差条
        plt.plot(unique_x, means, marker='o', markersize=6, linewidth=2, label='平均值')
        plt.fill_between(unique_x, means - stds, means + stds, alpha=0.2, label='±1标准差')
        plt.legend()
    elif scatter:
        plt.scatter(x_data, data, alpha=0.6, s=30)
    else:
        # 折线图，带标记点
        plt.plot(x_data, data, marker='o', markersize=4, linewidth=2, alpha=0.8)
    
    if title is None:
        title = os.path.basename(filepath)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.xlabel(xlabel, fontsize=12)
    plt.ylabel(ylabel, fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    # 保存图片
    plot_path = filepath + '_plot.png'
    plt.savefig(plot_path, dpi=300)
    plt.close()

def save_comparison_data(results, output_dir, timestamp=None):
    """
    保存对比数据并生成图片
    
    参数:
        results: 算法结果列表
        output_dir: 输出目录
        timestamp: 时间戳（用于文件命名，精确到分钟）
    """
    comparison_dir = os.path.join(output_dir, 'comparison/')
    if not os.path.isdir(comparison_dir):
        os.makedirs(comparison_dir)
    
    # 如果没有提供时间戳，使用当前时间（精确到分钟）
    if timestamp is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    
    network_load_all = results[0]['network_load']
    trials = results[0]['trials']
    
    for result in results:
        alg_name = result['name'].lower().replace('+', '_')
        for metric in ('throughput', 'delivery_rate'):
            if metric in result['test']:
                data = np.asarray(result['test'][metric])
                np.save(os.path.join(output_dir, f'{alg_name}_test_{metric}_{timestamp}.npy'), data)
                np.save(os.path.join(comparison_dir, f'{alg_name}_test_{metric}_{timestamp}.npy'), data)
        for metric in ('total_reward', 'avg_reward', 'reward_count', 'delivery_rate'):
            if metric in result['train']:
                data = np.asarray(result['train'][metric])
                np.save(os.path.join(output_dir, f'{alg_name}_train_{metric}_{timestamp}.npy'), data)
                np.save(os.path.join(comparison_dir, f'{alg_name}_train_{metric}_{timestamp}.npy'), data)
        
        # 测试数据：使用网络负载作为X轴
        x_test = np.repeat(network_load_all, trials)
        
        # 保存测试阶段平均推理时间（按网络负载分组）
        save_data_with_plot(
            np.array(result['test']['avg_deliv']),
            os.path.join(comparison_dir, f"{alg_name}_test_avg_deliv_{timestamp}"),
            title=f"{result['name']} - 测试阶段平均推理时间",
            xlabel='数据包数量',
            ylabel='平均推理时间 (时间步)',
            x_data=x_test,
            scatter=False,
            group_by_x=True
        )
        
        # 保存测试阶段最大队列长度（按网络负载分组）
        save_data_with_plot(
            np.array(result['test']['maxNumPkts']),
            os.path.join(comparison_dir, f"{alg_name}_test_maxNumPkts_{timestamp}"),
            title=f"{result['name']} - 测试阶段最大队列长度",
            xlabel='数据包数量',
            ylabel='最大队列长度',
            x_data=x_test,
            scatter=False,
            group_by_x=True
        )
        
        # 保存测试阶段平均队列长度（按网络负载分组）
        save_data_with_plot(
            np.array(result['test']['avg_q_len']),
            os.path.join(comparison_dir, f"{alg_name}_test_avg_q_len_{timestamp}"),
            title=f"{result['name']} - 测试阶段平均队列长度",
            xlabel='数据包数量',
            ylabel='平均队列长度',
            x_data=x_test,
            scatter=False,
            group_by_x=True
        )
        
        # 保存训练阶段平均推理时间：使用episode编号作为X轴
        x_train = np.arange(1, len(result['train']['avg_deliv']) + 1)
        save_data_with_plot(
            np.array(result['train']['avg_deliv']),
            os.path.join(comparison_dir, f"{alg_name}_train_avg_deliv_{timestamp}"),
            title=f"{result['name']} - 训练过程平均推理时间",
            xlabel='训练轮次 (Episode)',
            ylabel='平均推理时间 (时间步)',
            x_data=x_train,
            scatter=False
        )
        
        # 保存测试阶段决策时间（推理时间）（按网络负载分组）
        if 'avg_decision_time' in result['test']:
            save_data_with_plot(
                np.array(result['test']['avg_decision_time']),
                os.path.join(comparison_dir, f"{alg_name}_test_decision_time_{timestamp}"),
                title=f"{result['name']} - 测试阶段平均决策时间（推理时间）",
                xlabel='数据包数量',
                ylabel='平均决策时间 (毫秒)',
                x_data=x_test,
                scatter=False,
                group_by_x=True
            )
    
    print(f"对比数据已保存到 comparison/ 目录（包含 .npy 和 .png 文件，时间戳: {timestamp}）")


def plot_existing_csv(train_files):
    """Rebuild original comparison figures without training or changing settings."""
    import csv
    from pathlib import Path

    train_columns = {
        'avg_deliv': 'Avg_Delivery_Time', 'reward_diff': 'Reward_Diff',
        'total_reward': 'Total_Reward', 'avg_reward': 'Avg_Reward',
    }
    test_columns = {
        'avg_deliv': 'Avg_Delivery_Time', 'maxNumPkts': 'Max_Queue_Length',
        'avg_q_len': 'Avg_Queue_Length', 'avg_perc_at_capacity': 'Node_Congestion_Rate',
        'rejection_rate': 'Rejection_Rate', 'avg_decision_time': 'Avg_Inference_Time',
    }
    results = []
    seen = set()
    coordinates = None
    for filename in train_files:
        path = Path(filename)
        name, stamp = path.stem.split('_', 1)
        style = next((a for a in algorithms if a['name'] == name), None)
        if style is None or name in seen:
            raise ValueError(f'Unknown or duplicate algorithm: {name}')
        seen.add(name)
        with path.open(encoding='utf-8-sig', newline='') as stream:
            rows = list(csv.DictReader(stream))
        if not rows or [int(r['Episode']) for r in rows] != list(range(1, len(rows) + 1)):
            raise ValueError(f'Invalid episode sequence: {path}')
        train = {key: [float(r[column]) for r in rows]
                 for key, column in train_columns.items() if column in rows[0]}
        if not {'avg_deliv', 'reward_diff'}.issubset(train):
            raise ValueError(f'Missing training columns: {path}')
        test_path = path.with_name(f'{name}_test_{stamp}.csv')
        with test_path.open(encoding='utf-8-sig', newline='') as stream:
            test_rows = list(csv.DictReader(stream))
        test_rows.sort(key=lambda r: (int(r['Network_Load']), int(r['Trial'])))
        if not test_rows:
            raise ValueError(f'Empty test CSV: {test_path}')
        pairs = [(int(r['Network_Load']), int(r['Trial'])) for r in test_rows]
        loads = sorted({load for load, trial in pairs})
        trial_ids = sorted({trial for load, trial in pairs})
        if pairs != [(load, trial) for load in loads for trial in trial_ids]:
            raise ValueError(f'Incomplete or duplicate test trials: {test_path}')
        if coordinates is not None and coordinates != pairs:
            raise ValueError('Test loads and trial IDs must match across algorithms')
        coordinates = pairs
        test = {key: [float(r[column]) for r in test_rows]
                for key, column in test_columns.items() if column in test_rows[0]}
        if 'avg_deliv' not in test:
            raise ValueError(f'Missing test delay: {test_path}')
        for values in list(train.values()) + list(test.values()):
            if not np.isfinite(values).all():
                raise ValueError(f'Non-finite observations: {path}')
        results.append(dict(name=name, color=style['color'], marker=style['marker'],
                            train=train, test=test, network_load=np.array(loads),
                            trials=len(trial_ids)))
        print(f'{name}: {len(rows)} training episodes; {len(test_rows)} test records')
    plot_comparison(results, os.path.join(script_dir, 'plots'),
                    timestamp=datetime.now().strftime('%Y%m%d_%H%M%S_%f'))


def main(argv=None):
    parser = argparse.ArgumentParser(description='DQN / DDQN / GAT-DDQN / Dueling-DDQN / GAT-Dueling-DDQN 路由训练与对比')
    parser.add_argument('--algorithms', nargs='+', choices=['dqn', 'ddqn', 'gat', 'dueling', 'gat-dueling'],
                        default=['dqn', 'ddqn', 'gat', 'dueling', 'gat-dueling'])
    parser.add_argument('--episodes', type=int, help='覆盖本次运行的训练轮数')
    parser.add_argument('--steps', type=int, help='覆盖每轮训练和每次测试的最大时间步')
    parser.add_argument('--trials', type=int, help='覆盖每档负载的测试次数')
    parser.add_argument('--no-render', action='store_true', help='本次运行关闭拓扑快照')
    parser.add_argument('--seed', type=int, help='每种算法开始前设置相同随机种子')
    parser.add_argument('--per', action='store_true', help='本次所有算法启用TD误差优先经验回放')
    parser.add_argument('--plot-from-csv', nargs='+', metavar='TRAIN_CSV',
                        help='读取训练 CSV 及同时间戳的测试 CSV，用原绘图函数重绘，不训练')
    args = parser.parse_args(argv)
    if args.plot_from_csv:
        plot_existing_csv(args.plot_from_csv)
        return
    for value in (args.episodes, args.steps, args.trials):
        if value is not None and value < 1:
            parser.error('episodes, steps and trials must be positive')
    keys = {'dqn': 'DQN', 'ddqn': 'DDQN', 'gat': 'GAT-DDQN',
            'dueling': 'Dueling-DDQN', 'gat-dueling': 'GAT-Dueling-DDQN'}
    selected_algorithms = [dict(next(a for a in algorithms if a['name'] == keys[key]), seed=args.seed)
                           for key in dict.fromkeys(args.algorithms)]
    print("="*80)
    print("算法对比系统")
    print("将依次运行: " + '、'.join(a['name'] for a in selected_algorithms))
    print("="*80)
    
    start_time = datetime.now()
    print(f"开始时间: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    
    # 保存原始配置
    original_setting = copy.deepcopy(setting)
    with open('Setting.json', 'rb') as f:
        original_setting_bytes = f.read()
    for key, value in [('training_episodes', args.episodes),
                       ('max_allowed_time_step_per_episode', args.steps),
                       ('test_trials_per_load', args.trials)]:
        if value is not None:
            setting['Simulation'][key] = value
    if args.no_render:
        setting['Simulation']['plot_routing_network'] = 0
    if args.per:
        setting['AGENT'].update(use_random_sample_memory=0, use_most_recent_memory=0,
                                use_priority_memory=1)
        print('启用优先级经验回放（TD误差采样）')
    
    # 创建输出目录
    script_dir = os.path.dirname(__file__)
    results_dir = os.path.join(script_dir, 'plots/')
    if not os.path.isdir(results_dir):
        os.makedirs(results_dir)
    
    # 运行所有算法
    all_results = []
    # 使用统一的时间戳（精确到分钟）用于所有文件命名
    comparison_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    try:
        for alg in selected_algorithms:
            result = run_algorithm(alg)
            all_results.append(result)
            
            # 保存单个算法的数据（同时生成图片，使用算法名+时间戳）
            alg_name = result['name'].lower().replace('+', '_')
            network_load_all = result['network_load']
            trials = result['trials']
            
            # 从CSV文件名中提取时间戳（如果存在）
            csv_timestamp = comparison_timestamp
            
            # 测试数据：使用网络负载作为X轴
            x_test = np.repeat(network_load_all, trials)
            
            # 保存测试阶段平均交付时间（按网络负载分组）
            save_data_with_plot(
                np.array(result['test']['avg_deliv']),
                os.path.join(results_dir, f"{alg_name}_test_avg_deliv_{csv_timestamp}"),
                title=f"{result['name']} - 测试阶段平均交付时间",
                xlabel='数据包数量',
                ylabel='平均交付时间 (时间步)',
                x_data=x_test,
                scatter=False,
                group_by_x=True
            )
            
            # 保存测试阶段最大队列长度（按网络负载分组）
            save_data_with_plot(
                np.array(result['test']['maxNumPkts']),
                os.path.join(results_dir, f"{alg_name}_test_maxNumPkts_{csv_timestamp}"),
                title=f"{result['name']} - 测试阶段最大队列长度",
                xlabel='数据包数量',
                ylabel='最大队列长度',
                x_data=x_test,
                scatter=False,
                group_by_x=True
            )
            
            # 保存训练阶段平均交付时间：使用episode编号作为X轴
            x_train = np.arange(1, len(result['train']['avg_deliv']) + 1)
            save_data_with_plot(
                np.array(result['train']['avg_deliv']),
                os.path.join(results_dir, f"{alg_name}_train_avg_deliv_{csv_timestamp}"),
                title=f"{result['name']} - 训练过程平均交付时间",
                xlabel='训练轮次 (Episode)',
                ylabel='平均交付时间 (时间步)',
                x_data=x_train,
                scatter=False
            )
        
        # 生成对比图表（使用统一时间戳）
        plot_comparison(all_results, results_dir, timestamp=comparison_timestamp)
        
        # 保存对比数据（使用统一时间戳）
        save_comparison_data(all_results, results_dir, timestamp=comparison_timestamp)
        
    finally:
        # 恢复原始配置
        with open('Setting.json', 'wb') as f:
            f.write(original_setting_bytes)
        setting.clear()
        setting.update(original_setting)
        print("\n已恢复原始配置文件 Setting.json")
    
    # 打印总结
    end_time = datetime.now()
    total_time = (end_time - start_time).total_seconds()
    print("\n" + "="*80)
    print("算法对比完成！")
    print(f"总耗时: {total_time/60:.2f} 分钟 ({total_time:.2f} 秒)")
    print(f"开始时间: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"结束时间: {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*80)
    
    # 打印简要对比结果
    print("\n简要对比结果（测试阶段平均交付时间）:")
    for result in all_results:
        avg_deliv_mean = np.mean(result['test']['avg_deliv'])
        print(f"  {result['name']:12s}: {avg_deliv_mean:.2f} 时间步")
    
    print(f"\n对比图表已保存到: {results_dir}comparison/")
    print("对比数据已保存到: plots/comparison/")


if __name__ == '__main__':
    main()


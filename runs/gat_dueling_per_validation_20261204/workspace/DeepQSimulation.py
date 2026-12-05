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
import torch.nn.functional as F
import time
from our_env import *
import matplotlib.pyplot as plt
import matplotlib
import json
import numpy
import argparse
import importlib
import csv
from routing_metrics import make_test_record, initialize_test_csv, append_test_record
matplotlib.use('Agg')

# 导入设备管理工具
from device_utils import print_device_info, set_device_preferences

# 设置设备偏好并显示设备信息
set_device_preferences()
print_device_info()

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

'''解析命令行参数'''
parser = argparse.ArgumentParser(
    description='DQN网络路由训练和测试',
    formatter_class=argparse.RawDescriptionHelpFormatter,
    epilog='''
示例:
  python DeepQSimulation.py                    # 使用 Setting.json 中的配置
  python DeepQSimulation.py --algorithm dqn    # 使用 DQN 算法
  python DeepQSimulation.py -a ddqn            # 使用 DDQN 算法
  python DeepQSimulation.py -a gat             # 使用 GAT-DDQN 算法
  python DeepQSimulation.py -a dueling         # 使用 Dueling-DDQN 算法
  python DeepQSimulation.py -a gat-dueling     # 使用 GAT-Dueling-DDQN 算法
    '''
)
parser.add_argument(
    '--algorithm', '-a',
    type=str,
    choices=['dqn', 'ddqn', 'gat', 'dueling', 'gat-dueling'],
    default=None,
    help='指定使用的算法: dqn, ddqn, gat, dueling, gat-dueling (GAT-Dueling-DDQN)'
)

parser.add_argument('--per', action='store_true', help='本次运行启用TD误差优先经验回放，覆盖配置中的采样方式')
args = parser.parse_args()

'''打开包含学习参数的文件Setting.json. '''
#main_dir = os.path.dirname(os.path.realpath(__file__))
#main_dir = main_dir + 'start/'
with open('Setting.json') as f:
    setting = json.load(f)

# 如果指定了命令行参数，覆盖配置文件中的设置
if args.algorithm is not None:
    setting['DQN']['use_dueling'] = int(args.algorithm in ('dueling', 'gat-dueling'))
    if args.algorithm == 'dqn':
        setting['DQN']['use_ddqn'] = 0
        setting['DQN']['use_gat'] = 0
        print("="*60)
        print("使用算法: DQN (标准深度Q网络)")
        print("="*60)
    elif args.algorithm == 'ddqn':
        setting['DQN']['use_ddqn'] = 1
        setting['DQN']['use_gat'] = 0
        print("="*60)
        print("使用算法: DDQN (Double DQN)")
        print("="*60)
    elif args.algorithm == 'gat':
        setting['DQN']['use_ddqn'] = 1
        setting['DQN']['use_gat'] = 1
        print("="*60)
        print("使用算法: GAT-DDQN (图注意力网络 + Double DQN)")
        print("="*60)
    elif args.algorithm == 'dueling':
        setting['DQN']['use_ddqn'] = 1
        setting['DQN']['use_gat'] = 0
        print("="*60)
        print("使用算法: Dueling-DDQN (价值/优势双流 + Double DQN)")
        print("="*60)
    elif args.algorithm == 'gat-dueling':
        setting['DQN']['use_ddqn'] = 1
        setting['DQN']['use_gat'] = 1
        print("="*60)
        print("使用算法: GAT-Dueling-DDQN (图注意力网络 + 价值/优势双流 + Double DQN)")
        print("="*60)
    
    # 先重载，再应用命令行选择，防止重载重新读文件覆盖所选算法。
    import neural_network
    import our_agent
    import our_env
    
    # 重新导入相关类
    importlib.reload(neural_network)
    importlib.reload(our_agent)
    importlib.reload(our_env)
    for module in (neural_network, our_agent, our_env):
        module.setting['DQN']['use_ddqn'] = setting['DQN']['use_ddqn']
        module.setting['DQN']['use_gat'] = setting['DQN']['use_gat']
        module.setting['DQN']['use_dueling'] = setting['DQN']['use_dueling']
    from our_env import dynetworkEnv
    from our_agent import QAgent
else:
    # 使用配置文件中的设置
    alg_name = "未知"
    if setting['DQN']['use_gat'] == 1:
        alg_name = "GAT-Dueling-DDQN" if setting['DQN'].get('use_dueling', 0) else "GAT-DDQN"
    elif setting['DQN'].get('use_dueling', 0):
        alg_name = "Dueling-DDQN"
    elif setting['DQN']['use_ddqn'] == 1:
        alg_name = "DDQN"
    else:
        alg_name = "DQN"
    print("="*60)
    print(f"使用算法: {alg_name} (来自 Setting.json 配置)")
    print("="*60)

if args.per:
    import our_agent
    replay_settings = {'use_random_sample_memory': 0, 'use_most_recent_memory': 0,
                       'use_priority_memory': 1}
    setting['AGENT'].update(replay_settings)
    our_agent.setting['AGENT'].update(replay_settings)
    print('启用优先级经验回放（TD误差采样）')

'''
主文件，用于在网络分组路由环境中训练和测试深度强化学习DQNT
'''
now = datetime.now()

start_time = now.strftime("%H:%M:%S")
print("Current Time =", start_time)

''' 路由的轮数rounds '''
numEpisode = setting["Simulation"]["training_episodes"]
''' 每轮训练允许的最大时间步长 '''
time_steps = setting["Simulation"]["max_allowed_time_step_per_episode"]
''' 如果要在训练（learning）时生成统计图表则设为true '''
learning_plot = setting["Simulation"]["learning_plot"]
''' 在进行不同网络负载下的测试时如果需要生成图表则设为TRUE '''
comparison_plots = setting["Simulation"]["test_diff_network_load_plot"]
plot_opt = setting["Simulation"]["plot_routing_network"]
''' target_update是在更新网络之前需要等待的步骤数 '''
TARGET_UPDATE = setting["Simulation"]["num_time_step_to_update_target_network"]

starting_size = setting["Simulation"]["test_network_load_min"]
ending_size = setting["Simulation"]["test_network_load_max"] + \
    setting["Simulation"]["test_network_load_step_size"]
step_size = setting["Simulation"]["test_network_load_step_size"]
network_load = np.arange(starting_size,
                         ending_size, step_size)  # np.arange(500, 5500, 500)
for i in network_load:
    if i <= 0:
        print("Error: Network load must be positive.")
        sys.exit()
trials = setting["Simulation"]["test_trials_per_load"]
# establish enviroment
env = dynetworkEnv(1)
env.reset(setting['NETWORK']['initial num packets'])
'''
update_less :设为TRUE将限制每个神经网络的优化器在每一轮次训练中的每一步中只能调用一次，设为false则允许调用无限次（有多少个数据包需要调用NN来路由就调用多少次）
update_less : setting this to TRUE will restrict the optimizer for each NN to only be called once per time step t within each episode
              setting this to FALSE will allow the optimizer to called an unlimited number of times (will be called as many times as
              there are packets routed associated with a certain neural network

'''
agent = QAgent(env.dynetwork)
if agent.config['update_less'] == False:
    agent.config["update_models"][:, :] = True

''' 检查有效的输入配置check valid input configuration '''
if agent.config["sample_memory"]+agent.config["recent_memory"]+agent.config["priority_memory"] != 1:
    print("Error: Check memory type!")
    sys.exit()


'''需要统计的指标'''
avg_deliv_learning = []
maxNumPkts_learning = []
avg_q_len_learning = []
avg_perc_at_capacity_learning = []
rejectionNums_learning = []
avg_perc_empty_nodes_learning = []


past_reward = env.helper_calc_reward()
dqn0to1_reward_diff = []
total_reward_learning, avg_reward_learning = [], []

# 创建CSV文件用于保存训练结果（使用时间戳命名）
csv_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
# 确定算法名称
alg_name = "未知"
if setting['DQN']['use_gat'] == 1:
    alg_name = "GAT-Dueling-DDQN" if setting['DQN'].get('use_dueling', 0) else "GAT-DDQN"
elif setting['DQN'].get('use_dueling', 0):
    alg_name = "Dueling-DDQN"
elif setting['DQN']['use_ddqn'] == 1:
    alg_name = "DDQN"
else:
    alg_name = "DQN"
csv_filename = f"training_results_{alg_name}_{csv_timestamp}.csv"
result_prefix = f"{alg_name.lower()}_{csv_timestamp}"
csv_filepath = os.path.join(os.path.dirname(os.path.realpath(__file__)), csv_filename)

# 创建CSV文件并写入表头
with open(csv_filepath, 'w', newline='', encoding='utf-8') as csvfile:
    writer = csv.writer(csvfile)
    writer.writerow([
        'Episode', 'Avg_Delivery_Time', 'Avg_Inference_Time', 'Avg_Reward', 'Max_Queue_Length', 'Avg_Queue_Length',
        'Node_Congestion_Rate', 'Empty_Node_Percentage', 'Rejection_Rate',
        'Epsilon', 'Reward_Diff', 'Episode_Time', 'Time_Steps', 'Total_Reward', 'Reward_Count'
    ])
print(f"训练结果将保存到: {csv_filename}")

# 打印训练配置信息
print("\n" + "="*80)
print("训练配置信息:")
print(f"  - 训练轮数: {numEpisode}")
print(f"  - 每轮最大时间步: {time_steps}")
print(f"  - 网络节点数: {env.nnodes}")
print(f"  - 批次大小: {agent.config['batch_size']}")
print(f"  - 使用GAT: {setting['DQN']['use_gat']}")
if setting['DQN']['use_gat']:
    print(f"  - GAT网络数量: {len(env.dqn)} (每个节点一个)")
    print(f"  - 预计每个时间步耗时: 可能较长（取决于网络规模）")
    print(f"  - 建议: 如果运行过慢，可以减少节点数或批次大小")
# 显示使用的设备
device_info = "CUDA" if torch.cuda.is_available() else "CPU"
print(f"  - 计算设备: {device_info}")
if torch.cuda.is_available():
    print(f"  - GPU名称: {torch.cuda.get_device_name(0)}")
print("="*80 + "\n")

f = open("DQN_Times", "a")
''' 模拟了一个有限数据包路由的实例we simulate one instance of finite packet routing numEpisode times '''
training_steps = 0
for i_episode in range(numEpisode):
    agent.begin_training_episode(i_episode)
    episode_start_time = datetime.now()
    print("---------- Episode:", i_episode+1, f"/{numEpisode} | 开始时间: {episode_start_time.strftime('%H:%M:%S')} ----------")
    step = []
    deliveries = []
    start = time.time()
    f.writelines(["Episode " + str(i_episode) + ":\n"])
    
    # 初始化决策时间列表（用于记录推理时间，训练阶段通常不测量，所以可能为空）
    if hasattr(env, '_decision_times'):
        env._decision_times = []
    
    # 注意：奖励会在env.reset()时重置，这里不需要手动重置
    
    # 定期清理内存（每5个episode）
    if i_episode > 0 and i_episode % 5 == 0:
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"  已清理内存缓存 (Episode {i_episode+1})")
    
    ''' 迭代每个时间步骤，尝试在timesteps内完成路由iterate each time step try to finish routing within time_steps '''
    for t in range(time_steps):
        step_start_time = time.time()
        
        # 每5个时间步打印一次进度（GAT网络可能很慢），第一个时间步立即打印
        if (t+1) % 5 == 0 or t == 0:
            elapsed = time.time() - start
            current_deliveries = env.dynetwork._deliveries
            total_packets = env.npackets + env.dynetwork._max_initializations
            delivery_rate = (current_deliveries / total_packets * 100) if total_packets > 0 else 0
            
            print(f"  Time step {t+1:4d}/{time_steps} | 已用时间: {elapsed:.1f}s | "
                  f"交付: {current_deliveries:5d}/{total_packets:5d} ({delivery_rate:5.1f}%) | "
                  f"Epsilon: {agent.config['epsilon']:.4f}")
            sys.stdout.flush()  # 强制刷新输出
        
        # 如果第一个时间步，显示开始信息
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
                ''' We pass None as our current node to avoid pushing into memory '''
                agent.learn(env.dqn[destination_node],
                            None, 0, 0, destination_node)
            agent.config["update_models"][:, :] = False
        
        # 监控learn的执行时间
        learn_time = time.time() - learn_start_time
        if learn_time > 10.0:  # 如果学习步骤超过10秒，警告
            print(f"  ⚠️  警告: Time step {t+1} 的 learn 耗时 {learn_time:.2f} 秒（可能较慢）")
            if setting['DQN']['use_gat']:
                print(f"      GAT网络可能计算较慢，建议检查网络规模或批次大小")
        ''' debugging message, tells us how many times the neural network optimizer
        # print("at time step " + str(t) + " we called optimizer " + str(agent.config["entered"]))
        # agent.config['entered'] = 0
        # Draw the current slice
        '''
        if plot_opt:
            env.render()

        ''' 为需要统计的指标存储属性？store attributes for stats measure'''
        step.append(t)
        deliveries.append(copy.deepcopy(env.dynetwork._deliveries))
        training_steps += 1
        if training_steps % TARGET_UPDATE == 0:
            env.update_target_weights()

        if (env.dynetwork._deliveries >= (env.npackets + env.dynetwork._max_initializations)):
            print("done! Finished in " + str(t + 1) + " time steps")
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
    avg_deliv = env.calc_avg_delivery()
    maxNumPkts = env.dynetwork._max_queue_length
    avg_q_len = np.average(env.dynetwork._avg_q_len_arr) if len(env.dynetwork._avg_q_len_arr) > 0 else 0
    avg_perc_at_capacity = ((np.sum(env.dynetwork._num_capacity_node)/np.sum(env.dynetwork._num_working_node))/t) * 100 if (np.sum(env.dynetwork._num_working_node) > 0 and t > 0) else 0
    avg_perc_empty = (((np.sum(env.dynetwork._num_empty_node))/env.dynetwork.num_nodes)/t) * 100 if (t > 0 and env.dynetwork.num_nodes > 0) else 0
    rejection_rate = env.dynetwork._rejections/(env.dynetwork._initializations + env.npackets) if (env.dynetwork._initializations + env.npackets) > 0 else 0
    
    # 计算平均推理时间（毫秒）- 从环境中获取决策时间
    avg_inference_time_ms = 0.0
    if hasattr(env, '_decision_times') and len(env._decision_times) > 0:
        avg_inference_time_ms = np.mean(env._decision_times) * 1000  # 转换为毫秒
    # 注意：训练阶段通常不测量推理时间（measure_time=False），所以这个值可能为0
    
    # 计算平均奖励
    avg_reward = 0.0
    if hasattr(env, '_episode_rewards') and len(env._episode_rewards) > 0:
        avg_reward = np.mean(env._episode_rewards)
    
    # 打印 Episode 详细统计信息
    print("\n" + "="*80)
    print(f"Episode {i_episode+1} 完成统计:")
    print(f"  总时间步数: {t+1}")
    print(f"  训练时间: {episode_time:.2f} 秒")
    print(f"  数据包交付: {env.dynetwork._deliveries}/{env.npackets + env.dynetwork._max_initializations}")
    print(f"  平均交付时间: {avg_deliv:.2f} 步")
    if avg_inference_time_ms > 0:
        print(f"  平均推理时间: {avg_inference_time_ms:.4f} 毫秒")
    print(f"  平均奖励: {avg_reward:.4f}")
    print(f"  最大队列长度: {maxNumPkts}")
    print(f"  平均队列长度: {avg_q_len:.2f}")
    print(f"  节点拥塞率: {avg_perc_at_capacity:.2f}%")
    print(f"  空节点百分比: {avg_perc_empty:.2f}%")
    print(f"  拒绝率: {rejection_rate:.4f}")
    print(f"  Epsilon: {agent.config['epsilon']:.6f}")
    print("="*80 + "\n")
    
    f.writelines(["Epsilon: " + str(agent.config['epsilon']) + "\n"])
    f.writelines(["pkts delivered: " + str(env.dynetwork._deliveries) + "\n"])
    f.writelines(["Time: " + str(episode_time) + "\n"])
    f.writelines(["Avg delivery time: " + str(avg_deliv) + "\n"])
    f.writelines(["Max queue length: " + str(maxNumPkts) + "\n"])
    f.writelines(["Avg queue length: " + str(avg_q_len) + "\n"])
    f.writelines(["\n"])

    ''' 路由完所有数据包之后的数据指标stats measure after routing all packets '''
    avg_deliv_learning.append(avg_deliv)
    maxNumPkts_learning.append(maxNumPkts)
    avg_q_len_learning.append(avg_q_len)
    avg_perc_at_capacity_learning.append(avg_perc_at_capacity)
    avg_perc_empty_nodes_learning.append(avg_perc_empty)
    rejectionNums_learning.append(rejection_rate)

    reward_stats = env.episode_reward_stats()
    total_reward_learning.append(reward_stats['total_reward'])
    avg_reward_learning.append(reward_stats['avg_reward'])
    reward = env.helper_calc_reward()
    diff = torch.norm(past_reward - reward) / torch.norm(past_reward)
    past_reward = reward
    diff_value = diff.item() if isinstance(diff, torch.Tensor) else float(diff)
    dqn0to1_reward_diff.append(diff_value)
    
    # 保存当前episode的结果到CSV（实时保存，即使中途停止也能保留数据）
    try:
        with open(csv_filepath, 'a', newline='', encoding='utf-8') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow([
                i_episode + 1,
                round(avg_deliv, 4),  # Avg_Delivery_Time
                round(avg_inference_time_ms, 4),  # Avg_Inference_Time (毫秒)
                round(avg_reward, 4),  # Avg_Reward
                maxNumPkts,
                round(avg_q_len, 4),
                round(avg_perc_at_capacity, 4),
                round(avg_perc_empty, 4),
                round(rejection_rate, 6),
                round(agent.config['epsilon'], 6),
                round(diff_value, 6),
                round(episode_time, 2),
                t + 1,
                reward_stats['total_reward'], reward_stats['reward_count']
            ])
        print(f"  ✓ 结果已保存到CSV: Episode {i_episode+1}")
    except Exception as e:
        print(f"  ⚠️  保存CSV时出错: {e}")

    env.reset(setting['NETWORK']['initial num packets'])
    # 如果使用GAT，更新邻接矩阵
    if setting['DQN']['use_gat']:
        env.update_adjacency_for_gat()
    reward_slice = np.array(dqn0to1_reward_diff[-5:])
    if ((reward_slice < 0.05).sum() == 5):
        numEpisode = i_episode + 1
        break
f.close()
print(f"\n训练完成！所有结果已保存到: {csv_filename}")

now = datetime.now()
train_end_time = now.strftime("%H:%M:%S")

agent.config['epsilon'] = 0.0001
agent.config['decay_rate'] = 1
'''stats measures'''
''' 训练完成后，开始在不同负载下进行test测试
After learning, testing begins on different network loads '''
avg_deliv = []
maxNumPkts = []
avg_q_len = []
avg_perc_at_capacity = []
rejectionNums = []
avg_perc_empty_nodes = []
test_csv_filepath = os.path.join(os.path.dirname(os.path.abspath(__file__)), f'{alg_name}_test_{csv_timestamp}.csv')
initialize_test_csv(test_csv_filepath)
print(f'负载测试记录将保存到: {test_csv_filepath}')
for i in range(len(network_load)):
    curLoad = network_load[i]
    print("---------- Testing:", curLoad, " ----------")

    for currTrial in range(trials):
        env.reset(curLoad)
        # 如果使用GAT，更新邻接矩阵
        if setting['DQN']['use_gat']:
            env.update_adjacency_for_gat()
        step = []
        deliveries = []

        ''' iterate each time step try to finish routing within time_steps '''
        for t in range(time_steps):
            env.updateWhole(agent, learn=False)

            if (env.dynetwork._deliveries >= (env.npackets + env.dynetwork._max_initializations)):
                print("Finished trial ", currTrial)
                break

        '''STATS MEASURES'''
        record = make_test_record(env, alg_name, curLoad, currTrial + 1, t + 1)
        append_test_record(test_csv_filepath, record)
        avg_deliv.append(record['Avg_Delivery_Time'])
        maxNumPkts.append(env.dynetwork._max_queue_length)
        avg_q_len.append(np.average(env.dynetwork._avg_q_len_arr))
        avg_perc_at_capacity.append(
            np.sum(env.dynetwork._num_capacity_node) / np.sum(env.dynetwork._num_working_node) * 100)

        avg_perc_empty_nodes.append(
            (np.sum(env.dynetwork._num_empty_node) / env.dynetwork.num_nodes/t) * 100)

        rejectionNums.append(env.dynetwork._rejections /
                             (env.dynetwork._initializations + env.npackets))

'''每次运行单独保存图表，避免不同算法或重复运行互相覆盖。'''
script_dir = os.path.dirname(__file__)
results_dir = os.path.join(script_dir, 'plots', result_prefix, '')
if not os.path.isdir(results_dir):
    os.makedirs(results_dir)
learn_results_dir = os.path.join(results_dir, 'learnRes', '')
if not os.path.isdir(learn_results_dir):
    os.makedirs(learn_results_dir)

'''绘制在不同网络负载下各项指标的变化图
Start creating plots for measures over various network loads '''
if comparison_plots:
    print("Average Inference Time")
    print(np.around(np.array(avg_deliv), 3))
    plt.clf()
    plt.title("Average Inference Time vs Network Load")
    plt.scatter(np.repeat(network_load, trials), avg_deliv)
    plt.xlabel('Number of packets')
    plt.ylabel('Avg Inference Time (in steps)')
    plt.savefig(results_dir + "avg_deliv.png")
    plt.clf()

    print("Max Queue Length")
    print(maxNumPkts)
    plt.clf()
    plt.title("Maximum Num of Pkts a Node Hold vs Network Load")
    plt.scatter(np.repeat(network_load, trials), maxNumPkts)
    plt.xlabel('Number of packets')
    plt.ylabel('Maximum Number of Packets being hold by a Node')
    plt.savefig(results_dir + "maxNumPkts.png")
    plt.clf()

    print("Average Non-Empty Queue Length")
    print(np.around(np.array(avg_q_len), 3))
    plt.clf()
    plt.title("Average Num of Pkts a Node Hold vs Network Load")
    plt.scatter(np.repeat(network_load, trials), avg_q_len)
    plt.xlabel('Number of packets')
    plt.ylabel('Average Number of Packets being hold by a Node')
    plt.savefig(results_dir + "avg_q_len.png")
    plt.clf()

    print("Percent of Nodes at Capacity")
    print(np.around(np.array(avg_perc_at_capacity), 3))
    plt.clf()
    plt.title("Percent of Working Nodes at Capacity vs Network Load")
    plt.scatter(np.repeat(network_load, trials), avg_perc_at_capacity)
    plt.xlabel('Number of packets')
    plt.ylabel('Percent of Working Nodes at Capacity')
    plt.savefig(results_dir + "avg_perc_at_capacity.png")
    plt.clf()

    print("Average Packet Idle Time")
    print(rejectionNums)
    plt.clf()
    plt.title("Average Packet Idle Time vs Network Load")
    plt.scatter(np.repeat(network_load, trials), rejectionNums)
    plt.xlabel('Number of packets')
    plt.ylabel('Packet Idle Time (in steps)')
    plt.savefig(results_dir + "avg_pkt_idle.png")
    plt.clf()

    print("Percent of Empty Nodes")
    print(np.around(np.array(avg_perc_empty_nodes), 3))
    plt.clf()
    plt.title("Percent of Empty Nodes vs Network Load")
    plt.scatter(np.repeat(network_load, trials), avg_perc_empty_nodes)
    plt.xlabel('Number of packets')
    plt.ylabel('Percent of Empty Nodes')
    plt.savefig(results_dir + "avg_perc_empty.png")
    plt.clf()

'''绘制各项指标在学习过程中的变化图
Create plots for metrics over Q-learning while it learns'''
if learning_plot:
    print("Average Inference Time")
    print(avg_deliv_learning)
    plt.clf()
    plt.title("Average Inference Time Per Episode")
    plt.scatter(list(range(1, numEpisode + 1)), avg_deliv_learning)
    plt.xlabel('Episode')
    plt.ylabel('Avg Inference Time (in steps)')
    plt.savefig(learn_results_dir + "avg_deliv_learning.png")
    plt.clf()

    print("Max Queue Length")
    print(maxNumPkts_learning)
    plt.clf()
    plt.title("Maximum Num of Pkts a Node Holds Per Episode")
    plt.scatter(list(range(1, numEpisode + 1)), maxNumPkts_learning)
    plt.xlabel('Episode')
    plt.ylabel('Maximum Number of Packets being hold by a Node')
    plt.savefig(learn_results_dir + "maxNumPkts_learning.png")
    plt.clf()

    print("Average Non-Empty Queue Length")
    print(np.around(np.array(avg_q_len_learning), 3))
    plt.clf()
    plt.title("Average Num of Pkts a Node Hold Per Episode")
    plt.scatter(list(range(1, numEpisode + 1)), avg_q_len_learning)
    plt.xlabel('Episode')
    plt.ylabel('Average Number of Packets being hold by a Node')
    plt.savefig(learn_results_dir + "avg_q_len_learning.png")
    plt.clf()

    print("Percent of Working Nodes at Capacity")
    print(np.around(np.array(avg_perc_at_capacity_learning), 3))
    plt.clf()
    plt.title("Percent of Working Nodes at Capacity Per Episode")
    plt.scatter(list(range(1, numEpisode + 1)), avg_perc_at_capacity_learning)
    plt.xlabel('Episode')
    plt.ylabel('Percent of Working Nodes at Capacity (in percentage)')
    plt.savefig(learn_results_dir + "avg_perc_at_capacity_learning.png")
    plt.clf()

    print("Percent of Empty Nodes")
    print(np.around(np.array(avg_perc_empty_nodes_learning), 3))
    plt.clf()
    plt.title("Percent of Empty Nodes Per Episode")
    plt.scatter(list(range(1, numEpisode + 1)), avg_perc_empty_nodes_learning)
    plt.xlabel('Episode')
    plt.ylabel('Percent of Empty Nodes (in percentage)')
    plt.savefig(learn_results_dir + "avg_perc_empty_learning.png")
    plt.clf()

    print("Average Packet Idle Time Numbers")
    print(rejectionNums_learning)
    plt.clf()
    plt.title("Average Idle Time vs Network Load")
    plt.scatter(list(range(1, numEpisode + 1)), rejectionNums_learning)
    plt.xlabel('Number of packets')
    plt.ylabel('Packet Idle Time (in steps)')
    plt.savefig(learn_results_dir + "avg_pkt_idle_learning.png")
    plt.clf()

    print("Relative change of fixed-state model outputs per episode")
    print(dqn0to1_reward_diff)
    plt.clf()
    plt.title(
        "Fixed-State Model Output Change Per Episode")
    plt.scatter(list(range(2, numEpisode + 1)), dqn0to1_reward_diff[1:])
    plt.xlabel('Episode')
    plt.ylabel('Relative output change')
    plt.savefig(learn_results_dir + "output_change.png")
    plt.close()
    for metric, values, label in [('total_reward', total_reward_learning, '回合累计奖励'),
                                   ('avg_reward', avg_reward_learning, '平均转发奖励')]:
        np.save(learn_results_dir + metric + '.npy', np.asarray(values))
        plt.figure(figsize=(10, 6))
        plt.plot(range(1, len(values) + 1), values)
        plt.xlabel('Episode')
        plt.ylabel(label)
        plt.title(label)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(learn_results_dir + ('reward.png' if metric == 'total_reward' else 'avg_reward.png'))
        plt.close()
    plt.clf()

print("start Time =", start_time)
print("Train End Time =", train_end_time)
now = datetime.now()
current_time = now.strftime("%H:%M:%S")
print("Whole End Time =", current_time)

main_dir = os.path.dirname(os.path.realpath(__file__))

def save_data_with_plot(data, filepath, title=None, xlabel='索引', ylabel='值', x_data=None, scatter=True):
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
    """
    # 保存 .npy 文件
    np.save(filepath, data)
    
    # 生成图片
    plt.clf()
    plt.figure(figsize=(10, 6))
    
    if x_data is None:
        x_data = np.arange(len(data)) if data.ndim == 1 else np.arange(data.shape[0])
    
    if scatter:
        plt.scatter(x_data, data, alpha=0.6, s=30)
    else:
        plt.plot(x_data, data, marker='o', markersize=3, linewidth=1)
    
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
    print(f"数据已保存: {filepath}.npy")
    print(f"图片已保存: {plot_path}")

# 保存测试结果数据并生成图片
save_data_with_plot(
    avg_deliv, 
    os.path.join(main_dir, f"{result_prefix}_avg_deliv"),
    title="平均交付时间 vs 网络负载",
    xlabel='数据包数量',
    ylabel='平均交付时间 (时间步)',
    x_data=np.repeat(network_load, trials)
)

save_data_with_plot(
    maxNumPkts,
    os.path.join(main_dir, f"{result_prefix}_maxNumPkts"),
    title="最大队列长度 vs 网络负载",
    xlabel='数据包数量',
    ylabel='最大队列长度',
    x_data=np.repeat(network_load, trials)
)

save_data_with_plot(
    avg_perc_at_capacity,
    os.path.join(main_dir, f"{result_prefix}_avg_capac"),
    title="节点拥塞率 vs 网络负载",
    xlabel='数据包数量',
    ylabel='节点拥塞率 (%)',
    x_data=np.repeat(network_load, trials)
)

save_data_with_plot(
    rejectionNums,
    os.path.join(main_dir, f"{result_prefix}_avg_idle"),
    title="拒绝率 vs 网络负载",
    xlabel='数据包数量',
    ylabel='拒绝率',
    x_data=np.repeat(network_load, trials)
)

save_data_with_plot(
    avg_perc_empty_nodes,
    os.path.join(main_dir, f"{result_prefix}_avg_empty"),
    title="空节点百分比 vs 网络负载",
    xlabel='数据包数量',
    ylabel='空节点百分比 (%)',
    x_data=np.repeat(network_load, trials)
)

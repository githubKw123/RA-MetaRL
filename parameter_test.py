import copy
import json
import os
import pickle
import multiprocessing
import pandas as pd

import torch
import random
import numpy as np

import util
from agent import Metagent, advagent, PPOagent, AdvCooAgent
from env_config import env_configs
from enviroment import Environment
from config import parse_arguments
from net_model_train import net_model
from randomflow import random_flow, vehicle_type, generate_flow_list
import concurrent.futures
from util import calculate_column_averages, average_weight, average_weight_was, wasserstein_barycenter_iterative


def mkdir(dir_path):
    if not os.path.exists(dir_path):
        os.makedirs(dir_path)

args = parse_arguments()

# 设置随机种子
np.random.seed(args.seed)
torch.manual_seed(args.seed)
random.seed(args.seed)



def process_task(task_net, meta_agent_data, args, process_id):

    # 反序列化环境和 meta_agent
    meta_agent = pickle.loads(meta_agent_data)

    net_mode = task_net['net_mode']
    env = Environment(env_configs,net_mode)


    # 重写车流文件
    rou_path = "sumo_env\\rou" + str(process_id) + ".rou.xml"
    random_flow(car_list=task_net['car_list'], bike_ratio=env.bike_ratio, truck_ratio=env.truck_ratio,
                space_list=task_net['space_list'], rou_path=rou_path)
    # 重写属性文件
    type_path = "sumo_env\\type" + str(process_id) + ".rou.xml"
    vehicle_type(type=task_net["type_list"], type_path=type_path)


    # 深拷贝元学习智能体
    local_task_agent = copy.deepcopy(meta_agent)

    state_list, action_list, reward_list = [], [], []

    for _ in range(args.episode_task_num): # 循环几次收集经验
        # 启动环境
        env.start_env(turn_on_gui=False, process_id=process_id)
        cycle_index = 0

        for task_time in range(args.episode_time):
            if cycle_index == 0:
                state = env.get_agent_state()
                if int(net_mode) <= 3:
                    action = local_task_agent.choose_action(np.array(state))
                    noise = np.random.normal(0, args.max_action * local_task_agent.var, size=args.action_dim - 1)
                    noise = np.append(noise, 0, axis=None)
                    action[-1] = 0
                    action = (action + noise).clip(-args.max_action, args.max_action)
                else:
                    action = np.clip(np.random.normal(local_task_agent.choose_action(np.array(state)), local_task_agent.var),
                                 -1, 1)
                reward = env.get_agent_press_reward()

                timing_strategy = env.process_action(action)
                state_list.append(state)
                action_list.append(action)
                reward_list.append(reward)

                if len(state_list) >= 2:
                    local_task_agent.store_transition(state_list[-2], action_list[-2], reward_list[-1], state_list[-1])

                cycle_index = sum(timing_strategy)

            for i in range(len(timing_strategy) + 1):
                if sum(timing_strategy) - cycle_index < sum(timing_strategy[:i]):
                    if int(net_mode) <= 3: # 三岔口，9相位
                        phase_index = 9
                    else:
                        time_index = 12
                    phase_index = i % time_index - 1 if i % time_index != 0 else (time_index - 1)
                    break

            env.set_traffic_light(env.target_intersection, phase_index, timing_strategy[phase_index])
            env.simstep()
            cycle_index -= 1

        env.end()

    # 本地模型训练
    local_task_agent.task_learn()

    meta_trajectory_task = []  # 存储元学习者训练轨迹（类似于记忆库）
    local_task_agent.actor.eval()  # 根据训练完成后的本地学习者进行新的轨迹采样
    state_list_meta, action_list_meta, reward_list_meta = [], [], []  # 存储状态、动作、奖励信息
    for _ in range(args.episode_task_num):
        env.start_env(turn_on_gui=False, process_id=process_id)  # 重置环境
        cycle_index_collect = 0  # 是否进行重新配时指示符

        for task_time in range(args.episode_time):  # 开启当前任务
            if cycle_index_collect == 0:  # 指示符为0需要进行重新配时
                state_meta = env.get_agent_state()  # 获取当前状态
                if int(net_mode) <= 3:
                    action = local_task_agent.choose_action(np.array(state))
                    noise = np.random.normal(0, args.max_action * local_task_agent.var, size=args.action_dim - 1)
                    noise = np.append(noise, 0, axis=None)
                    action[-1] = 0
                    action = (action + noise).clip(-args.max_action, args.max_action)
                else:
                    action_meta = np.clip(
                    np.random.normal(local_task_agent.choose_action(np.array(state_meta)), local_task_agent.var), -1, 1)

                reward_meta = env.get_agent_press_reward()

                timing_strategy_meta = env.process_action(action_meta)

                state_list_meta.append(state_meta)  # 添加状态信息
                action_list_meta.append(action_meta)  # 添加动作信息
                reward_list_meta.append(reward_meta)  # 添加奖励信息

                if len(state_list_meta) >= 2:  # 开始进行 transition 存储
                    meta_trajectory_task.append([state_list_meta[-2], action_list_meta[-2], reward_list_meta[-1],
                                                 state_list_meta[-1]])  # 存储transition

                cycle_index_collect = sum(timing_strategy_meta)  # 将周期指示符重置为下一周期时长

            for i in range(len(timing_strategy_meta) + 1):
                if sum(timing_strategy_meta) - cycle_index_collect < sum(timing_strategy_meta[: i]):
                    if int(net_mode) <= 3:  # 三岔口，9相位
                        phase_index = 9
                    else:
                        time_index = 12
                    phase_index = i % time_index - 1 if i % time_index != 0 else (time_index - 1)  # 计算当前时刻应该处于哪个相位
                    break

            env.set_traffic_light(env.target_intersection, phase_index, timing_strategy_meta[phase_index])
            env.simstep()  # 当前环境向前运行1秒
            cycle_index_collect -= 1  # 周期指示符-1

        env.end()  # 结束当前回合

    print(f"Process {process_id}: Task {task_net} reward: {sum(reward_list_meta)}")
    # 返回本地智能体的状态（如训练后参数）和奖励
    return meta_trajectory_task


def parameter_test(task_list, meta_agent, args, exp_cfg):

    # 创建模型和数据存储环境
    experiment_name = exp_cfg['experiment_name']
    mkdir('log/' + experiment_name)
    log_dir = 'log/' + experiment_name + '/'


    # 记录训练属性
    data = {
        'train_mode': 'parameter_test',
    }
    with open(log_dir + "config.txt", "w") as file:
        json.dump(data, file)
    # 预训练模型加载
    meta_agent.load(exp_cfg['pretrained_model'])


    # 确定训练任务，这个按道理需要放在循环里面的，但是为了固定环境智能体获取经验的顺序，这里暂时拿出来
    local_tasks = random.sample(task_list, args.task_num)
    # 存储任务信息
    task_feat_list = [[], []]

    # 序列化 meta_agent 和 env，便于在子进程中传递
    meta_agent_data = pickle.dumps(meta_agent)

    mean = 40
    for episode in range(900):

        # 存储元轨迹
        meta_trajectory_list = []
        # 存储每个环境的奖励
        env_reward_list = []

        # 创建进程池
        with multiprocessing.Pool(processes=args.task_num) as pool:
            results = pool.starmap(
                process_task,
                [
                    (task_net, meta_agent_data, args, process_id)
                    for process_id, task_net in enumerate(local_tasks)
                ]
            )
            # 使用 join 确保所有子进程执行完后再继续主程序
            pool.close()  # 不接受更多任务
            pool.join()   # 阻塞直到所有子进程都结束

        # 处理返回结果
        for meta_trajectory_task in results:
            # 反序列化子任务智能体
            meta_trajectory_list.append(meta_trajectory_task)
            # 提取每个环境的奖励
            reward_value = [row[2] for row in meta_trajectory_task]
            env_reward_list.append(sum(reward_value)/len(reward_value))


            # meta_agent.meta_learn(meta_trajectory_list)

        # 先存一下数据
        for _ in range(len(local_tasks)):
            task_feat_list[0].append(local_tasks[_]['car_list'])
            task_feat_list[1].append(env_reward_list[_])
        # 更新下数据
        if episode % 100 == 0:
            mean += 10
        for i in range(args.task_num):
            if episode % 2 == 0:
                std = 10 + i*5
            else:
                std = 35 + i*5
            mu = np.log(mean ** 2 / np.sqrt(std ** 2 + mean ** 2))
            sigma = np.sqrt(np.log(1 + std ** 2 / mean ** 2))
            data = np.random.lognormal(mean=mu, sigma=sigma, size=12)
            local_tasks[i]['car_list'] = data

        print(f'--------- Meta agent trained for {episode} episodes -------------')

        transposed_data = list(zip(*task_feat_list))
        df = pd.DataFrame(transposed_data, columns=["Column1", "Column2"])
        df.to_excel(log_dir + "para_output.xlsx", index=False)

if __name__ == "__main__":

    # 初始化 task_list, meta_agent, env, args, light_id_list
    meta_agent = Metagent(state_dim=args.state_dim, action_dim=args.action_dim, hidden=args.hidden, batch_size=args.batch_size,
                          max_action=args.max_action,
                          gamma=args.reward_gamma, lr_a=args.lr_actor, lr_c=args.lr_critic, memory_capacity=args.memory_capacity,
                          policy_freq=args.policy_freq, var=args.var)

    task_list = generate_flow_list(num_dicts=args.task_num, st_space_list=[0.08,0.04,0.13,0.13,0.04,0.08,0.08,0.04,0.13,0.13,0.08,0.04],st_type_list=[1.0, 0.0, 2.5, 4.5, 0.5, 1, 2.5, 0.1])


    exp_cfg = {
        'experiment_name':'parameter_test2',
        'pretrained_model': 'model/meta401-adv-weigh3/meta600'
    }

    parameter_test(task_list, meta_agent, args, exp_cfg)


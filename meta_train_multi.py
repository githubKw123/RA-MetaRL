import copy
import json
import os
import pickle
import multiprocessing
import pandas as pd
import time
import sys

import torch
import random
import numpy as np

import util
from agent import Metagent, advagent, AdvCooAgent, Metagent_PPO, Metagent_DDPG, Metagent_SAC
from env_config import env_configs
from enviroment import Environment
from config import parse_arguments
from net_model_train import net_model
from randomflow import random_flow, vehicle_type, generate_flow_list
import concurrent.futures
from util import calculate_column_averages, average_weight, average_weight_was, wasserstein_barycenter, git_distanse, save_distances_to_excel
 

def mkdir(dir_path):
    os.makedirs(dir_path, exist_ok=True)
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
    rou_path = os.path.join("sumo_env", f"rou{process_id}.rou.xml")
    random_flow(car_list=task_net['car_list'], bike_ratio=env.bike_ratio, truck_ratio=env.truck_ratio,
                space_list=task_net['space_list'], rou_path=rou_path,net_mode=env.net_mode)
    # 重写属性文件
    type_path = os.path.join("sumo_env", f"type{process_id}.rou.xml")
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
                state = env.get_agent_state(None)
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
                state_meta = env.get_agent_state(None)  # 获取当前状态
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
    return [meta_trajectory_task, reward_list]


def process_task_ppo(task_net, meta_agent_data, args, process_id):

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
                    action = local_task_agent.choose_action(np.array(state))
                reward = env.get_agent_press_reward()

                timing_strategy = env.process_action(action)
                state_list.append(state)
                action_list.append(action)
                reward_list.append(reward)

                if len(state_list) >= 2:
                    done = False
                    local_task_agent.store_transition(state_list[-2], action_list[-2], reward_list[-1], state_list[-1],done)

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
    local_task_agent.policy_old.eval()  # 根据训练完成后的本地学习者进行新的轨迹采样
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
                    action_meta =  local_task_agent.choose_action(np.array(state))

                reward_meta = env.get_agent_press_reward()

                timing_strategy_meta = env.process_action(action_meta)

                state_list_meta.append(state_meta)  # 添加状态信息
                action_list_meta.append(action_meta)  # 添加动作信息
                reward_list_meta.append(reward_meta)  # 添加奖励信息

                if len(state_list_meta) >= 2:  # 开始进行 transition 存储
                    done = False
                    meta_trajectory_task.append([state_list_meta[-2], action_list_meta[-2], reward_list_meta[-1],
                                                 state_list_meta[-1],done])  # 存储transition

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
    return [meta_trajectory_task, reward_list]


def process_task_ddpg(task_net, meta_agent_data, args, process_id):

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
                    action = local_task_agent.choose_action(np.array(state))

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
                    action_meta = local_task_agent.choose_action(np.array(state_meta))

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
    return [meta_trajectory_task, reward_list]


def process_task_sac(task_net, meta_agent_data, args, process_id):

    # 反序列化环境和 meta_agent
    meta_agent = pickle.loads(meta_agent_data)

    net_mode = task_net['net_mode']
    env = Environment(env_configs,net_mode)


    # 重写车流文件
    rou_path = "sumo_env\\rou" + str(process_id) + ".rou.xml"
    random_flow(car_list=task_net['car_list'], bike_ratio=env.bike_ratio, truck_ratio=env.truck_ratio,
                space_list=task_net['space_list'], rou_path=rou_path,net_mode=env.net_mode)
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
                state = env.get_agent_state(env.target_intersection)
                if int(net_mode) <= 3:
                    action = local_task_agent.choose_action(np.array(state))
                    noise = np.random.normal(0, args.max_action * local_task_agent.var, size=args.action_dim - 1)
                    noise = np.append(noise, 0, axis=None)
                    action[-1] = 0
                    action = (action + noise).clip(-args.max_action, args.max_action)
                else:
                    action = local_task_agent.choose_action(np.array(state))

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
                    action_meta = local_task_agent.choose_action(np.array(state_meta))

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
    return [meta_trajectory_task, reward_list]

def run_meta_learning(task_list, meta_agent, args, exp_cfg):

    # 创建模型和数据存储环境
    experiment_name = exp_cfg['experiment_name']
    mkdir('model/' + experiment_name)
    mkdir('log/' + experiment_name)
    model_dir = 'model/' + experiment_name + '/'
    log_dir = 'log/' + experiment_name + '/'

    if args.use_matd3_adv == True:
        args.use_car_adv = False
        args.use_type_adv = False

    # 记录训练属性
    data = {
        'train_mode': 'meta_train',
        'pre_trained': exp_cfg['pretrained_model'] if args.pre_trained else args.pre_trained,
        'use_car_adv': exp_cfg['car_adv_model'] if args.use_car_adv else args.use_car_adv,
        'use_net_adv': exp_cfg['net_adv_model'] if args.use_net_adv else args.use_net_adv,
        'use_type_adv': exp_cfg['type_adv_model'] if args.use_type_adv else args.use_type_adv,
        'use_matd3_adv': exp_cfg['matd3_adv_model'] if args.use_matd3_adv else args.use_matd3_adv,
        'use_weight': args.use_weight,
    }
    with open(log_dir + "config.txt", "w") as file:
        json.dump(data, file)
    # 预训练模型加载
    if args.pre_trained == True:
        meta_agent.load(exp_cfg['pretrained_model'])
    # 加载对抗模型
    if args.use_matd3_adv == True:
        MATD3agent = AdvCooAgent(state_dims=[12, 8], action_dims=[12, 8], hidden=args.hidden, max_actions=[1, 1],
                            memory_capacity=500, gamma=args.reward_gamma, lr_a=args.lr_actor,
                            lr_c=args.lr_critic, var=args.var, batch_size=args.batch_size, policy_freq=args.policy_freq)
        MATD3agent.load(exp_cfg['matd3_adv_model'])
        # 存储环境智能体信息
        adv_state_list = [[] for _ in range(args.task_num)]
        adv_action_list = [[] for _ in range(args.task_num)]
        adv_reward_list = [[] for _ in range(args.task_num)]
        save_reward_list = [[] for _ in range(args.task_num)]
    if args.use_car_adv == True:
        car_adv_agent = advagent(state_dim=12, action_dim=12, hidden=args.hidden, batch_size=args.batch_size,
                             max_action=args.max_action,
                             gamma=args.reward_gamma, lr_a=args.lr_actor, lr_c=args.lr_critic,
                             memory_capacity=500,
                             policy_freq=args.policy_freq, var=args.var)
        car_adv_agent.load(exp_cfg['car_adv_model'])
        # 存储环境智能体信息
        car_adv_state_list = [[] for _ in range(args.task_num)]
        car_adv_action_list = [[] for _ in range(args.task_num)]
        car_adv_reward_list = [[] for _ in range(args.task_num)]

    if args.use_type_adv == True:
        type_adv_agent = advagent(state_dim=8, action_dim=8, hidden=args.hidden, batch_size=args.batch_size,
                                  max_action=args.max_action,
                                  gamma=args.reward_gamma, lr_a=args.lr_actor, lr_c=args.lr_critic,
                                  memory_capacity=500,
                                  policy_freq=args.policy_freq, var=args.var)
        type_adv_agent.load(exp_cfg['type_adv_model'])
        # 存储环境智能体信息
        type_adv_state_list = [[] for _ in range(args.task_num)]
        type_adv_action_list = [[] for _ in range(args.task_num)]
        type_adv_reward_list = [[] for _ in range(args.task_num)]
    if args.use_net_adv == True:
        net_adv = net_model()
        net_adv.load_state_dict(torch.load(exp_cfg['net_adv_model']))
        net_adv.eval()


    # 确定训练任务，这个按道理需要放在循环里面的，但是为了固定环境智能体获取经验的顺序，这里暂时拿出来
    local_tasks = random.sample(task_list, args.task_num)
    # 存储任务信息
    task_feat_list = [[], [], [], []]
    average_feat = np.array([np.zeros(12),np.zeros(8),np.zeros(4), np.zeros(1)], dtype=object)

    # 序列化 meta_agent 和 env，便于在子进程中传递
    meta_agent_data = pickle.dumps(meta_agent)

    for episode in range(args.episode_meta_learn):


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
        for result in results:
            # 反序列化子任务智能体
            meta_trajectory_list.append(result[0])
            # 计算环境的奖励
            pre_reward = result[1]
            reward_value = [row[2] for row in result[0]]

            env_reward = -sum(reward_value)/len(reward_value)
            prc_reward = (sum(pre_reward)/len(pre_reward) - sum(reward_value)/len(reward_value))/ sum(reward_value)/len(reward_value)


            # ae_reward = env_reward + 100 * prc_reward
            ae_reward = env_reward

            env_reward_list.append(ae_reward)

        if args.use_weight == True:
            task_feat = []
            for _ in range(args.task_num):
                task_feat.append([np.array(local_tasks[_]['car_list']), np.array(local_tasks[_]['type_list']), np.array(util.net_mode_dict[local_tasks[_]['net_mode']]), np.array([sum(np.array(local_tasks[_]['car_list']))])])
            task_feat = np.array(task_feat)
            if episode < args.pool_update:
                weight = [1 / args.task_num for _ in range(args.task_num)]
            else:
                if args.was == True:
                    weight = average_weight_was(average_feat, task_feat)
                else:
                    weight = average_weight(average_feat, task_feat)

            # 元学习更新
            meta_agent.meta_learn(meta_trajectory_list, weight=weight)
        else:
            # 元学习更新
            meta_agent.meta_learn(meta_trajectory_list)
            # task_feat = []
            # for _ in range(args.task_num):
            #     task_feat.append([np.array(local_tasks[_]['car_list']), np.array(local_tasks[_]['type_list']),
            #                       np.array(util.net_mode_dict[local_tasks[_]['net_mode']]),
            #                       np.array([sum(np.array(local_tasks[_]['car_list']))])])
            # task_feat = np.array(task_feat)
            # distance = git_distanse(average_feat,task_feat)
            # save_distances_to_excel(distance, filename='distances.xlsx')
            

        # 每隔一段时间更新下任务库
        if (episode+1) % args.pool_update == 0:

            car_total = sum(local_tasks[0]['car_list'])
            new_tasks = generate_flow_list(num_dicts=args.random_task_num,st_car_total=car_total)

            if args.use_car_adv == True:
                for _ in range(len(local_tasks)):
                    state = local_tasks[_]['car_list']
                    if car_adv_agent.pointer < car_adv_agent.memory_capacity:
                        action = np.random.random(car_adv_agent.a_dim) * 2 - 1
                    else:
                        action = np.clip(np.random.normal(car_adv_agent.choose_action(np.array(state)), car_adv_agent.var), -1, 1)
                    reward = - env_reward_list[_]

                    car_adv_state_list[_].append(state)
                    car_adv_action_list[_].append(action)
                    car_adv_reward_list[_].append(reward)

                    new_state = car_adv_agent.process_car_action(state, action)
                    local_tasks[_]['car_list'] = np.int_(new_state)

                    if len(car_adv_state_list[_]) >= 2:  # 智能体训练样本存储
                        car_adv_agent.store_transition(car_adv_state_list[_][-2], car_adv_action_list[_][-2], car_adv_reward_list[_][-1],
                                                   car_adv_state_list[_][-1])

                    if car_adv_agent.pointer > car_adv_agent.memory_capacity:
                        car_adv_agent.var *= 0.995
                        car_adv_agent.var = max(0.01, car_adv_agent.var)
                        car_adv_agent.learn()
                for i in range(args.random_task_num):
                    local_tasks[i+args.adv_task_num]['car_list'] = new_tasks[i]['car_list']
                reward_save = np.array(car_adv_reward_list)
                np.savetxt(log_dir + 'car_adv_reward.txt', reward_save, fmt="%f")
            if args.use_type_adv == True:
                for _ in range(len(local_tasks)):
                    state = local_tasks[_]['type_list']
                    if type_adv_agent.pointer < type_adv_agent.memory_capacity:
                        action = np.random.random(type_adv_agent.a_dim) * 2 - 1
                    else:
                        action = np.clip(
                            np.random.normal(type_adv_agent.choose_action(np.array(state)), type_adv_agent.var), -1, 1)
                    reward = - env_reward_list[_]

                    type_adv_state_list[_].append(state)
                    type_adv_action_list[_].append(action)
                    type_adv_reward_list[_].append(reward)

                    new_state = type_adv_agent.process_type_action(state, action)
                    local_tasks[_]['type_list'] = new_state

                    if len(type_adv_state_list[_]) >= 2:  # 智能体训练样本存储
                        type_adv_agent.store_transition(type_adv_state_list[_][-2], type_adv_action_list[_][-2],
                                                       type_adv_reward_list[_][-1],
                                                       type_adv_state_list[_][-1])

                    if type_adv_agent.pointer > type_adv_agent.memory_capacity:
                        type_adv_agent.var *= 0.995
                        type_adv_agent.var = max(0.01, type_adv_agent.var)
                        type_adv_agent.learn()
                for i in range(args.random_task_num):
                    local_tasks[i+args.adv_task_num]['type_list'] = new_tasks[i]['type_list']
            if args.use_matd3_adv == True:
                for _ in range(len(local_tasks)):
                    state1 = np.array(local_tasks[_]['car_list'])
                    state2 = np.array(local_tasks[_]['type_list'])
                    if MATD3agent.pointer < MATD3agent.memory_capacity:
                        action1 = np.random.random(MATD3agent.action_dims[0]) * 2 - 1
                        action2 = np.random.random(MATD3agent.action_dims[1]) * 2 - 1
                    else:
                        action1 = np.clip(np.random.normal(MATD3agent.choose_action(state1, 0), MATD3agent.var), -1, 1)
                        action2 = np.clip(np.random.normal(MATD3agent.choose_action(state2, 1), MATD3agent.var), -1, 1)
                    reward_s = - env_reward_list[_]

                    state = [state1, state2]
                    action = [action1, action2]
                    reward = [reward_s, reward_s]

                    save_reward_list[_].append(reward_s)
                    adv_state_list[_].append(state)
                    adv_action_list[_].append(action)
                    adv_reward_list[_].append(reward)

                    new_state1 = MATD3agent.process_car_action(state1.tolist(), action1)
                    new_state2 = MATD3agent.process_type_action(state2.tolist(), action2)
                    local_tasks[_]['car_list'] = np.int_(new_state1)
                    local_tasks[_]['type_list'] = new_state2

                    if len(adv_state_list[_]) >= 2:  # 智能体训练样本存储
                        MATD3agent.store_transition(adv_state_list[_][-2], adv_action_list[_][-2],
                                                    adv_reward_list[_][-1], adv_state_list[_][-1])

                    if MATD3agent.pointer > MATD3agent.memory_capacity:
                        MATD3agent.var *= 0.995
                        MATD3agent.var = max(0.01, MATD3agent.var)
                        MATD3agent.learn()
                for i in range(args.random_task_num):
                    local_tasks[i+args.adv_task_num]['car_list'] = new_tasks[i]['car_list']
                    local_tasks[i+args.adv_task_num]['type_list'] = new_tasks[i]['type_list']
                reward_save = np.array(save_reward_list)
                np.savetxt(log_dir + 'adv_reward.txt', reward_save, fmt="%f")
            if args.use_net_adv==True:
                for _ in range(len(local_tasks)):
                    input = np.array(local_tasks[_]['car_list'])
                    input_ = torch.tensor(input, dtype=torch.float32)
                    output =  - net_adv(input_)
                    probs = torch.nn.functional.softmax(output, dim=0)  # 计算 Softmax
                    index = torch.multinomial(probs, 1).item()  # 按概率采样索引
                    local_tasks[_]['net_mode'] = str(index + 4)
            if args.use_car_adv==False and args.use_type_adv==False and args.use_matd3_adv==False and args.use_net_adv==False:
                local_tasks = generate_flow_list(num_dicts=args.task_num,st_space_list=[0.08,0.04,0.13,0.13,0.04,0.08,0.08,0.04,0.13,0.13,0.08,0.04])
            # 更新任务特征库
            for _ in range(len(local_tasks)):
                task_feat_list[0].append(local_tasks[_]['car_list'])
                task_feat_list[1].append(local_tasks[_]['type_list'])
                task_feat_list[2].append(util.net_mode_dict[local_tasks[_]['net_mode']])
                task_feat_list[3].append(sum(np.array(local_tasks[_]['car_list'])))

            for _ in range(len(average_feat)):
                average_feat[_] = np.mean(np.array(task_feat_list[_]), axis=0)
                
        print(f'--------- Meta agent trained for {episode} episodes -------------')
        print(time.strftime("%Y-%m-%d %H:%M:%S"))
        # 定期保存模型
        if episode % 10 == 0:
            filename = model_dir + 'meta' + str(episode)
            meta_agent.save(filename)
        # if (episode) % 200 == 0:
        #    transposed_data = list(zip(*task_feat_list))
        #    df = pd.DataFrame(transposed_data, columns=["Column1", "Column2", "Column3"])
        #    df.to_excel(log_dir + "output.xlsx", index=False)

if __name__ == "__main__":

    multiprocessing.set_start_method('spawn', force=True)

    # 初始化 task_list, meta_agent, env, args, light_id_list
    meta_agent = Metagent(state_dim=args.state_dim, action_dim=args.action_dim, hidden=args.hidden, batch_size=args.batch_size,
                          max_action=args.max_action,
                          gamma=args.reward_gamma, lr_a=args.lr_actor, lr_c=args.lr_critic, memory_capacity=args.memory_capacity,
                          policy_freq=args.policy_freq, var=args.var)

    # meta_agent = Metagent_PPO(state_dim=args.state_dim, action_dim=args.action_dim, hidden=args.hidden,
    #                      batch_size=128,
    #                      max_action=args.max_action,
    #                      gamma=args.reward_gamma, lr=args.lr_actor,
    #                      memory_capacity=400)
    # meta_agent = Metagent_DDPG(state_dim=args.state_dim, action_dim=args.action_dim, hidden=args.hidden,
    #                        batch_size=args.batch_size,
    #                       max_action=args.max_action,
    #                       gamma=args.reward_gamma, lr_a=args.lr_actor, lr_c=args.lr_critic,
    #                       memory_capacity=args.memory_capacity,
    #                       var=args.var)

    # meta_agent = Metagent_SAC(state_dim=args.state_dim, action_dim=args.action_dim, hidden=args.hidden,
    #                      batch_size=args.batch_size,
    #                      max_action=args.max_action,
    #                      gamma=args.reward_gamma, lr_a=args.lr_actor, lr_c=args.lr_critic,
    #                      memory_capacity=100, target_entropy=-5)
    task_list = generate_flow_list(num_dicts=args.task_num, st_space_list=[0.08,0.04,0.13,0.13,0.04,0.08,0.08,0.04,0.13,0.13,0.08,0.04])


    exp_cfg = {
        'experiment_name':'116AEW-3',
        # 'pretrained_model':'model/meta326-adv/meta1200',
        # # 'matd3_adv_model': 'model/adv324-test/adv1000',
        # 'pretrained_model':'model/meta401-adv-weigh2/meta1400',
        'car_adv_model': 'model/adv_time/adv500',
        'type_adv_model': 'model/adv_type/adv500',
        'net_adv_model':'model/net_mode_train/model5000.pth'
    }

    run_meta_learning(task_list, meta_agent, args, exp_cfg)


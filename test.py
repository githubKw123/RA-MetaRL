import json
import time

import numpy as np
from torch.utils.tensorboard import SummaryWriter

from agent import Metagent, Metagent_PPO, Metagent_DDPG, Metagent_SAC
from env_config import env_configs
from enviroment import Environment

from config import parse_arguments
from util import mkdir

args = parse_arguments()


def single_train(exp_cfg):
    '''td3训练'''
    experiment_name = exp_cfg['experiment_name']

    for i in range(20):
        with open('data/real_flow/real_'+ str(i+1) + '.json', 'r', encoding='utf-8') as file:
            data = json.load(file)
        env_configs['car_list'] = data["time_list"]
        env_configs['type_list'] = data["type_list"]
        net_mode = data["net_mode"]

        env = Environment(env_configs, net_mode)

        agent = Metagent(state_dim=args.state_dim, action_dim=args.action_dim, hidden=args.hidden,
                         batch_size=args.batch_size,
                         max_action=args.max_action,
                         gamma=args.reward_gamma, lr_a=args.lr_actor, lr_c=args.lr_critic,
                         memory_capacity=args.memory_capacity,
                         policy_freq=args.policy_freq, var=args.var)

        mkdir('log/' + experiment_name + '/' + str(i+1))
        tf_log_path = 'log/'
        writer = SummaryWriter(tf_log_path + experiment_name + '/' + str(i+1))
        # 记录训练属性

        for episode in range(100):
            print("Ep:", episode, time.strftime("%Y-%m-%d %H:%M:%S"))
            # 开启一回合仿真
            env.start_env(turn_on_gui=False)
            time_index = 0
            state_list = []
            action_list = []
            reward_list = []
            waiting_time, halting_num, emission, fuel_consumption, mean_speed, time_loss = [], [], [], [], [], []
            for t in range(args.episode_time):
                if time_index == 0:
                    state = env.get_agent_state()
                    # if agent.pointer < agent.memory_capacity:
                    #     action = np.random.random(agent.a_dim) * 2 - 1
                    if int(net_mode) <= 3:
                        action = agent.choose_action(np.array(state))
                        noise = np.random.normal(0, args.max_action * agent.var, size=args.action_dim - 1)
                        noise = np.append(noise, 0, axis=None)
                        action[-1] = 0
                        action = (action + noise).clip(-args.max_action, args.max_action)
                    else:
                        action = np.clip(np.random.normal(agent.choose_action(np.array(state)), agent.var), -1, 1)

                    timing_strategy = env.process_action(action)
                    reward = env.get_agent_press_reward()
                    # reward = env.get_light_reward(light_id_list[_])

                    state_list.append(state)
                    action_list.append(action)
                    reward_list.append(reward)

                    if len(state_list) >= 2:  # 智能体训练样本存储
                        agent.store_transition(state_list[-2], action_list[-2], reward_list[-1], state_list[-1])

                    time_index = sum(timing_strategy)

                    if agent.pointer > args.memory_capacity:
                        agent.var *= 0.995
                        agent.var = max(0.01, agent.var)
                        agent.learn()

                for i in range(len(timing_strategy) + 1):
                    if sum(timing_strategy) - time_index < sum(timing_strategy[:i]):
                        if int(net_mode) <= 3:  # 三岔口，9相位
                            phase_index = 9
                        else:
                            phase_index = 12
                        index = i % phase_index - 1 if i % phase_index != 0 else (phase_index - 1)
                        break

                env.set_traffic_light(env.target_intersection, index, timing_strategy)

                env.simstep()

                time_index -= 1

                if t % 10 == 0:  # episode % 10 == 9 and
                    w, h, e, f, v, timeLoss = env.get_performance()
                    waiting_time.append(w)
                    halting_num.append(h)
                    emission.append(e)
                    fuel_consumption.append(f)
                    mean_speed.append(v)
                    time_loss.append(timeLoss)

            ep_reward = sum(reward_list) / len(reward_list)
            ep_wait = sum(waiting_time)
            ep_halt = sum(halting_num)
            ep_emission = sum(emission)
            ep_fuel = sum(fuel_consumption)
            ep_speed = sum(mean_speed) / len(mean_speed)
            ep_timeloss = sum(time_loss)

            writer.add_scalar('reward', ep_reward, episode)
            writer.add_scalar('waiting time', ep_wait, episode)
            writer.add_scalar('halting count', ep_halt, episode)
            writer.add_scalar('carbon emission', ep_emission, episode)
            writer.add_scalar('fuel consumption', ep_fuel, episode)
            writer.add_scalar('average speed', ep_speed, episode)
            writer.add_scalar('time loss', ep_timeloss, episode)

            print('Episode:', episode, agent.var, 'reward:', ep_reward, agent.pointer)

            env.end()

def single_train_multi(exp_cfg):
    '''td3多路口训练'''
    experiment_name = exp_cfg['experiment_name']

    for i in range(20):
        with open('data/sim22_flow/sim22_'+ str(i+1) + '.json', 'r', encoding='utf-8') as file:
            data = json.load(file)
        env_configs['car_list'] = data["time_list"]
        env_configs['space_list'] = data["space_list"]
        env_configs['type_list'] = data["type_list"]
        net_mode = data["net_mode"]

        env = Environment(env_configs, net_mode)
        light_id_list = ['intersection_0','intersection_1','intersection_2','intersection_3']

        agent_list = []

        for _ in range((len(light_id_list))):
            agent_list.append(Metagent(state_dim=args.state_dim, action_dim=args.action_dim, hidden=args.hidden,
                         batch_size=args.batch_size,
                         max_action=args.max_action,
                         gamma=args.reward_gamma, lr_a=args.lr_actor, lr_c=args.lr_critic,
                         memory_capacity=args.memory_capacity,
                         policy_freq=args.policy_freq, var=args.var))

        mkdir('log/' + experiment_name + '/' + str(i+1))
        tf_log_path = 'log/'
        writer = SummaryWriter(tf_log_path + experiment_name + '/' + str(i+1))
        # 记录训练属性

        for episode in range(100):
            print("Ep:", episode, time.strftime("%Y-%m-%d %H:%M:%S"))
            # 开启一回合仿真
            env.start_env(turn_on_gui=False)
            time_index = [0 for _ in range(len(light_id_list))]
            timing_strategy = [[] for _ in range(len(light_id_list))]

            state_list = [[] for _ in range(len(light_id_list))]
            action_list = [[] for _ in range(len(light_id_list))]
            reward_list = [[] for _ in range(len(light_id_list))]
            waiting_time, halting_num, emission, fuel_consumption, mean_speed, time_loss = [], [], [], [], [], []
            for t in range(args.episode_time):
                for _ in range(len(time_index)):
                    if time_index[_] == 0:

                        agent = agent_list[_]
                        intersection = light_id_list[_]
                        state = env.get_agent_state(intersection)


                        action = np.clip(np.random.normal(agent.choose_action(np.array(state)), agent.var), -1, 1)

                        strategy = env.process_action(action)
                        reward = env.get_agent_press_reward(intersection)
                        # reward = env.get_light_reward(light_id_list[_])

                        state_list[_].append(state)
                        action_list[_].append(action)
                        reward_list[_].append(reward)

                        if len(state_list[_]) >= 2:  # 智能体训练样本存储
                            agent.store_transition(state_list[_][-2], action_list[_][-2], reward_list[_][-1], state_list[_][-1])

                        timing_strategy[_] = strategy
                        time_index[_] = sum(timing_strategy[_])

                        if agent.pointer > args.memory_capacity:
                            agent.var *= 0.995
                            agent.var = max(0.01, agent.var)
                            agent.learn()

                    for i in range(len(timing_strategy[_]) + 1):
                        if sum(timing_strategy[_]) - time_index[_] < sum(timing_strategy[_][:i]):
                            phase_index = 12
                            index = i % phase_index - 1 if i % phase_index != 0 else (phase_index - 1)
                            break

                    env.set_traffic_light(light_id_list[_], index, timing_strategy[_])


                env.simstep()

                for _ in range(len(time_index)):
                    time_index[_] -= 1

                if t % 10 == 0:  # episode % 10 == 9 and
                    for _ in range(len(light_id_list)):

                        w, h, e, f, v, timeLoss = env.get_performance(light_id_list[_])
                        waiting_time.append(w)
                        halting_num.append(h)
                        emission.append(e)
                        fuel_consumption.append(f)
                        mean_speed.append(v)
                        time_loss.append(timeLoss)

            total = sum(sum(row) for row in reward_list)
            count = sum(len(row) for row in reward_list)
            ep_reward = total/count
            ep_wait = sum(waiting_time)
            ep_halt = sum(halting_num)
            ep_emission = sum(emission)
            ep_fuel = sum(fuel_consumption)
            ep_speed = sum(mean_speed) / len(mean_speed)
            ep_timeloss = sum(time_loss)

            writer.add_scalar('reward', ep_reward, episode)
            writer.add_scalar('waiting time', ep_wait, episode)
            writer.add_scalar('halting count', ep_halt, episode)
            writer.add_scalar('carbon emission', ep_emission, episode)
            writer.add_scalar('fuel consumption', ep_fuel, episode)
            writer.add_scalar('average speed', ep_speed, episode)
            writer.add_scalar('time loss', ep_timeloss, episode)

            print('Episode:', episode, agent.var, 'reward:', ep_reward, agent.pointer)

            env.end()

def single_train_ppo(exp_cfg):
    '''ppo训练'''
    experiment_name = exp_cfg['experiment_name']

    for i in range(20):
        with open('data/sim_flow/sim_'+ str(i+1) + '.json', 'r', encoding='utf-8') as file:
            data = json.load(file)
        env_configs['car_list'] = data["time_list"]
        env_configs['type_list'] = data["type_list"]
        net_mode = data["net_mode"]

        env = Environment(env_configs, net_mode)


        agent = Metagent_PPO(state_dim=args.state_dim, action_dim=args.action_dim, hidden=args.hidden,
                         batch_size=128,
                         max_action=args.max_action,
                         gamma=args.reward_gamma,lr=args.lr_actor,
                         memory_capacity=400)
        mkdir('log/' + experiment_name + '/' + str(i+1))
        tf_log_path = 'log/'
        writer = SummaryWriter(tf_log_path + experiment_name + '/' + str(i+1))
        # 记录训练属性

        for episode in range(100):
            print("Ep:", episode, time.strftime("%Y-%m-%d %H:%M:%S"))
            # 开启一回合仿真
            env.start_env(turn_on_gui=False)
            time_index = 0
            state_list = []
            action_list = []
            reward_list = []
            log_list = []
            waiting_time, halting_num, emission, fuel_consumption, mean_speed, time_loss = [], [], [], [], [], []
            for t in range(args.episode_time):
                if time_index == 0:
                    state = env.get_agent_state()
                    # if agent.pointer < agent.memory_capacity:
                    #     action = np.random.random(agent.a_dim) * 2 - 1
                    if int(net_mode) <= 3:
                        action = agent.choose_action(np.array(state))
                        noise = np.random.normal(0, args.max_action * agent.var, size=args.action_dim - 1)
                        noise = np.append(noise, 0, axis=None)
                        action[-1] = 0
                        action = (action + noise).clip(-args.max_action, args.max_action)
                    else:
                        action = agent.choose_action(np.array(state))

                    timing_strategy = env.process_action(action)
                    reward = env.get_agent_press_reward()
                    # reward = env.get_light_reward(light_id_list[_])

                    state_list.append(state)
                    action_list.append(action)
                    reward_list.append(reward)


                    if len(state_list) >= 2:  # 智能体训练样本存储
                        # if agent.pointer > 99:
                        #     done = True
                        # else:
                        #     done = False
                        done = False
                        agent.store_transition(state_list[-2], action_list[-2], reward_list[-1], state_list[-1], done)

                    time_index = sum(timing_strategy)

                    if agent.pointer > 200:
                        agent.learn()

                for i in range(len(timing_strategy) + 1):
                    if sum(timing_strategy) - time_index < sum(timing_strategy[:i]):
                        if int(net_mode) <= 3:  # 三岔口，9相位
                            phase_index = 9
                        else:
                            phase_index = 12
                        index = i % phase_index - 1 if i % phase_index != 0 else (phase_index - 1)
                        break

                env.set_traffic_light(env.target_intersection, index, timing_strategy)

                env.simstep()

                time_index -= 1

                if t % 10 == 0:  # episode % 10 == 9 and
                    w, h, e, f, v, timeLoss = env.get_performance()
                    waiting_time.append(w)
                    halting_num.append(h)
                    emission.append(e)
                    fuel_consumption.append(f)
                    mean_speed.append(v)
                    time_loss.append(timeLoss)

            ep_reward = sum(reward_list) / len(reward_list)
            ep_wait = sum(waiting_time)
            ep_halt = sum(halting_num)
            ep_emission = sum(emission)
            ep_fuel = sum(fuel_consumption)
            ep_speed = sum(mean_speed) / len(mean_speed)
            ep_timeloss = sum(time_loss)

            writer.add_scalar('reward', ep_reward, episode)
            writer.add_scalar('waiting time', ep_wait, episode)
            writer.add_scalar('halting count', ep_halt, episode)
            writer.add_scalar('carbon emission', ep_emission, episode)
            writer.add_scalar('fuel consumption', ep_fuel, episode)
            writer.add_scalar('average speed', ep_speed, episode)
            writer.add_scalar('time loss', ep_timeloss, episode)

            print('Episode:', episode, 'reward:', ep_reward, agent.pointer)

            env.end()

def single_train_ddpg(exp_cfg):
    '''td3训练'''
    experiment_name = exp_cfg['experiment_name']

    for i in range(20):
        with open('data/real_flow/real_'+ str(i+1) + '.json', 'r', encoding='utf-8') as file:
            data = json.load(file)
        env_configs['car_list'] = data["time_list"]
        env_configs['type_list'] = data["type_list"]
        net_mode = data["net_mode"]

        env = Environment(env_configs, net_mode)

        agent = Metagent_DDPG(state_dim=args.state_dim, action_dim=args.action_dim, hidden=args.hidden,
                         batch_size=args.batch_size,
                         max_action=args.max_action,
                         gamma=args.reward_gamma, lr_a=args.lr_actor, lr_c=args.lr_critic,
                         memory_capacity= 100,
                         var=args.var)

        mkdir('log/' + experiment_name + '/' + str(i+1))
        tf_log_path = 'log/'
        writer = SummaryWriter(tf_log_path + experiment_name + '/' + str(i+1))
        # 记录训练属性

        for episode in range(100):
            print("Ep:", episode, time.strftime("%Y-%m-%d %H:%M:%S"))
            # 开启一回合仿真
            env.start_env(turn_on_gui=False)
            time_index = 0
            state_list = []
            action_list = []
            reward_list = []
            waiting_time, halting_num, emission, fuel_consumption, mean_speed, time_loss = [], [], [], [], [], []
            for t in range(args.episode_time):
                if time_index == 0:
                    state = env.get_agent_state()
                    # if agent.pointer < agent.memory_capacity:
                    #     action = np.random.random(agent.a_dim) * 2 - 1
                    if int(net_mode) <= 3:
                        action = agent.choose_action(np.array(state))
                        noise = np.random.normal(0, args.max_action * agent.var, size=args.action_dim - 1)
                        noise = np.append(noise, 0, axis=None)
                        action[-1] = 0
                        action = (action + noise).clip(-args.max_action, args.max_action)
                    else:
                        action = agent.choose_action(np.array(state))

                    timing_strategy = env.process_action(action)
                    reward = env.get_agent_press_reward()
                    # reward = env.get_light_reward(light_id_list[_])

                    state_list.append(state)
                    action_list.append(action)
                    reward_list.append(reward)

                    if len(state_list) >= 2:  # 智能体训练样本存储
                        agent.store_transition(state_list[-2], action_list[-2], reward_list[-1], state_list[-1])

                    time_index = sum(timing_strategy)

                    if agent.pointer > args.memory_capacity:
                        agent.var *= 0.995
                        agent.var = max(0.01, agent.var)
                        agent.learn()

                for i in range(len(timing_strategy) + 1):
                    if sum(timing_strategy) - time_index < sum(timing_strategy[:i]):
                        if int(net_mode) <= 3:  # 三岔口，9相位
                            phase_index = 9
                        else:
                            phase_index = 12
                        index = i % phase_index - 1 if i % phase_index != 0 else (phase_index - 1)
                        break

                env.set_traffic_light(env.target_intersection, index, timing_strategy)

                env.simstep()

                time_index -= 1

                if t % 10 == 0:  # episode % 10 == 9 and
                    w, h, e, f, v, timeLoss = env.get_performance()
                    waiting_time.append(w)
                    halting_num.append(h)
                    emission.append(e)
                    fuel_consumption.append(f)
                    mean_speed.append(v)
                    time_loss.append(timeLoss)

            ep_reward = sum(reward_list) / len(reward_list)
            ep_wait = sum(waiting_time)
            ep_halt = sum(halting_num)
            ep_emission = sum(emission)
            ep_fuel = sum(fuel_consumption)
            ep_speed = sum(mean_speed) / len(mean_speed)
            ep_timeloss = sum(time_loss)

            writer.add_scalar('reward', ep_reward, episode)
            writer.add_scalar('waiting time', ep_wait, episode)
            writer.add_scalar('halting count', ep_halt, episode)
            writer.add_scalar('carbon emission', ep_emission, episode)
            writer.add_scalar('fuel consumption', ep_fuel, episode)
            writer.add_scalar('average speed', ep_speed, episode)
            writer.add_scalar('time loss', ep_timeloss, episode)

            print('Episode:', episode, agent.var, 'reward:', ep_reward, agent.pointer)

            env.end()

def single_train_sac(exp_cfg):
    '''td3训练'''
    experiment_name = exp_cfg['experiment_name']

    for i in range(20):
        with open('data/real_flow/real_'+ str(i+1) + '.json', 'r', encoding='utf-8') as file:
            data = json.load(file)
        env_configs['car_list'] = data["time_list"]
        env_configs['type_list'] = data["type_list"]
        net_mode = data["net_mode"]

        env = Environment(env_configs, net_mode)

        agent = Metagent_SAC(state_dim=args.state_dim, action_dim=args.action_dim, hidden=args.hidden,
                         batch_size=args.batch_size,
                         max_action=args.max_action,
                         gamma=args.reward_gamma, lr_a=args.lr_actor, lr_c=args.lr_critic,
                         memory_capacity= 100,target_entropy=-5)

        mkdir('log/' + experiment_name + '/' + str(i+1))
        tf_log_path = 'log/'
        writer = SummaryWriter(tf_log_path + experiment_name + '/' + str(i+1))
        # 记录训练属性

        for episode in range(100):
            print("Ep:", episode, time.strftime("%Y-%m-%d %H:%M:%S"))
            # 开启一回合仿真
            env.start_env(turn_on_gui=False)
            time_index = 0
            state_list = []
            action_list = []
            reward_list = []
            waiting_time, halting_num, emission, fuel_consumption, mean_speed, time_loss = [], [], [], [], [], []
            for t in range(args.episode_time):
                if time_index == 0:
                    state = env.get_agent_state()
                    # if agent.pointer < agent.memory_capacity:
                    #     action = np.random.random(agent.a_dim) * 2 - 1
                    if int(net_mode) <= 3:
                        action = agent.choose_action(np.array(state))
                        noise = np.random.normal(0, args.max_action * agent.var, size=args.action_dim - 1)
                        noise = np.append(noise, 0, axis=None)
                        action[-1] = 0
                        action = (action + noise).clip(-args.max_action, args.max_action)
                    else:
                        action = agent.choose_action(np.array(state))

                    timing_strategy = env.process_action(action)
                    reward = env.get_agent_press_reward()
                    # reward = env.get_light_reward(light_id_list[_])

                    state_list.append(state)
                    action_list.append(action)
                    reward_list.append(reward)

                    if len(state_list) >= 2:  # 智能体训练样本存储
                        agent.store_transition(state_list[-2], action_list[-2], reward_list[-1], state_list[-1])

                    time_index = sum(timing_strategy)

                    if agent.pointer > args.memory_capacity:
                        agent.learn()

                for i in range(len(timing_strategy) + 1):
                    if sum(timing_strategy) - time_index < sum(timing_strategy[:i]):
                        if int(net_mode) <= 3:  # 三岔口，9相位
                            phase_index = 9
                        else:
                            phase_index = 12
                        index = i % phase_index - 1 if i % phase_index != 0 else (phase_index - 1)
                        break

                env.set_traffic_light(env.target_intersection, index, timing_strategy)

                env.simstep()

                time_index -= 1

                if t % 10 == 0:  # episode % 10 == 9 and
                    w, h, e, f, v, timeLoss = env.get_performance()
                    waiting_time.append(w)
                    halting_num.append(h)
                    emission.append(e)
                    fuel_consumption.append(f)
                    mean_speed.append(v)
                    time_loss.append(timeLoss)

            ep_reward = sum(reward_list) / len(reward_list)
            ep_wait = sum(waiting_time)
            ep_halt = sum(halting_num)
            ep_emission = sum(emission)
            ep_fuel = sum(fuel_consumption)
            ep_speed = sum(mean_speed) / len(mean_speed)
            ep_timeloss = sum(time_loss)

            writer.add_scalar('reward', ep_reward, episode)
            writer.add_scalar('waiting time', ep_wait, episode)
            writer.add_scalar('halting count', ep_halt, episode)
            writer.add_scalar('carbon emission', ep_emission, episode)
            writer.add_scalar('fuel consumption', ep_fuel, episode)
            writer.add_scalar('average speed', ep_speed, episode)
            writer.add_scalar('time loss', ep_timeloss, episode)

            print('Episode:', episode,  'reward:', ep_reward, agent.pointer)

            env.end()

def sim_test(exp_cfg):
    '''仿真生成环境小样本迁移'''
    experiment_name = exp_cfg['experiment_name']
    test_model = exp_cfg['test_model']

    for i in range(20):
        with open('data/sim_flow/sim_'+ str(i+1) + '.json', 'r', encoding='utf-8') as file:
            data = json.load(file)
        env_configs['car_list'] = data["time_list"]
        env_configs['type_list'] = data["type_list"]
        net_mode = data["net_mode"]

        env = Environment(env_configs, net_mode)


        agent = Metagent(state_dim=args.state_dim, action_dim=args.action_dim, hidden=args.hidden,
                         batch_size=args.batch_size,
                         max_action=args.max_action,
                         gamma=args.reward_gamma, lr_a=args.lr_actor, lr_c=args.lr_critic,
                         memory_capacity=args.memory_capacity,
                         policy_freq=args.policy_freq, var=args.var)
        # agent = Metagent_DDPG(state_dim=args.state_dim, action_dim=args.action_dim, hidden=args.hidden,
        #                  batch_size=args.batch_size,
        #                  max_action=args.max_action,
        #                  gamma=args.reward_gamma, lr_a=args.lr_actor, lr_c=args.lr_critic,
        #                  memory_capacity= 100,
        #                  var=args.var)
        # agent = Metagent_SAC(state_dim=args.state_dim, action_dim=args.action_dim, hidden=args.hidden,
        #                  batch_size=args.batch_size,
        #                  max_action=args.max_action,
        #                  gamma=args.reward_gamma, lr_a=args.lr_actor, lr_c=args.lr_critic,
        #                  memory_capacity= 100,target_entropy=-5)
        # agent = Metagent_PPO(state_dim=args.state_dim, action_dim=args.action_dim, hidden=args.hidden,
        #                  batch_size=128,
        #                  max_action=args.max_action,
        #                  gamma=args.reward_gamma,lr=args.lr_actor,
        #                  memory_capacity=400)
        agent.load(test_model)
        mkdir('log/' + experiment_name + '/' + str(i+1))
        tf_log_path = 'log/'
        writer = SummaryWriter(tf_log_path + experiment_name + '/' + str(i+1))
        # 记录训练属性
        data = {
            'train_mode': 'sim_test',
        }
        with open(tf_log_path + experiment_name + "/config.txt", "w") as file:
            json.dump(data, file)

        for episode in range(50):
            print("Ep:", episode, time.strftime("%Y-%m-%d %H:%M:%S"))
            # 开启一回合仿真
            env.start_env(turn_on_gui=False)
            time_index = 0
            state_list = []
            action_list = []
            reward_list = []
            waiting_time, halting_num, emission, fuel_consumption, mean_speed, time_loss = [], [], [], [], [], []
            for t in range(args.episode_time):
                if time_index == 0:
                    state = env.get_agent_state(None)
                    # if agent.pointer < agent.memory_capacity:
                    #     action = np.random.random(agent.a_dim) * 2 - 1
                    if int(net_mode) <= 3:
                        action = agent.choose_action(np.array(state))
                        noise = np.random.normal(0, args.max_action * agent.var, size=args.action_dim - 1)
                        noise = np.append(noise, 0, axis=None)
                        action[-1] = 0
                        action = (action + noise).clip(-args.max_action, args.max_action)
                    else:
                        action = np.clip(np.random.normal(agent.choose_action(np.array(state)), agent.var), -1, 1)

                    timing_strategy = env.process_action(action)
                    reward = env.get_agent_press_reward()
                    # reward = env.get_light_reward(light_id_list[_])

                    state_list.append(state)
                    action_list.append(action)
                    reward_list.append(reward)

                    if len(state_list) >= 2:  # 智能体训练样本存储
                        agent.store_transition(state_list[-2], action_list[-2], reward_list[-1], state_list[-1])

                    time_index = sum(timing_strategy)

                    if agent.pointer > args.memory_capacity:
                        agent.var *= 0.995
                        agent.var = max(0.01, agent.var)


                for i in range(len(timing_strategy) + 1):
                    if sum(timing_strategy) - time_index < sum(timing_strategy[:i]):
                        if int(net_mode) <= 3:  # 三岔口，9相位
                            phase_index = 9
                        else:
                            phase_index = 12
                        index = i % phase_index - 1 if i % phase_index != 0 else (phase_index - 1)
                        break

                env.set_traffic_light(env.target_intersection, index, timing_strategy)

                env.simstep()

                time_index -= 1

                if t % 10 == 0:  # episode % 10 == 9 and
                    w, h, e, f, v, timeLoss = env.get_performance()
                    waiting_time.append(w)
                    halting_num.append(h)
                    emission.append(e)
                    fuel_consumption.append(f)
                    mean_speed.append(v)
                    time_loss.append(timeLoss)

            ep_reward = sum(reward_list) / len(reward_list)
            ep_wait = sum(waiting_time)
            ep_halt = sum(halting_num)
            ep_emission = sum(emission)
            ep_fuel = sum(fuel_consumption)
            ep_speed = sum(mean_speed) / len(mean_speed)
            ep_timeloss = sum(time_loss)

            writer.add_scalar('reward', ep_reward, episode)
            writer.add_scalar('waiting time', ep_wait, episode)
            writer.add_scalar('halting count', ep_halt, episode)
            writer.add_scalar('carbon emission', ep_emission, episode)
            writer.add_scalar('fuel consumption', ep_fuel, episode)
            writer.add_scalar('average speed', ep_speed, episode)
            writer.add_scalar('time loss', ep_timeloss, episode)

            print('Episode:', episode,  'reward:', ep_reward, agent.pointer)

            env.end()

def sim_test_multi(exp_cfg):
    '''仿真生成环境小样本迁移'''
    experiment_name = exp_cfg['experiment_name']
    test_model = exp_cfg['test_model']

    for i in range(20):
        with open('data/sim22_flow/sim22_' + str(i + 1) + '.json', 'r', encoding='utf-8') as file:
            data = json.load(file)
        env_configs['car_list'] = data["time_list"]
        env_configs['space_list'] = data["space_list"]
        env_configs['type_list'] = data["type_list"]
        net_mode = data["net_mode"]

        env = Environment(env_configs, net_mode)
        light_id_list = ['intersection_0', 'intersection_1', 'intersection_2', 'intersection_3']

        agent_list = []

        for _ in range((len(light_id_list))):
            agent_list.append(Metagent(state_dim=args.state_dim, action_dim=args.action_dim, hidden=args.hidden,
                                       batch_size=args.batch_size,
                                       max_action=args.max_action,
                                       gamma=args.reward_gamma, lr_a=args.lr_actor, lr_c=args.lr_critic,
                                       memory_capacity=args.memory_capacity,
                                       policy_freq=args.policy_freq, var=args.var))
            agent_list[_].load(test_model)



        mkdir('log/' + experiment_name + '/' + str(i + 1))
        tf_log_path = 'log/'
        writer = SummaryWriter(tf_log_path + experiment_name + '/' + str(i + 1))
        # 记录训练属性

        for episode in range(100):
            print("Ep:", episode, time.strftime("%Y-%m-%d %H:%M:%S"))
            # 开启一回合仿真
            env.start_env(turn_on_gui=False)
            time_index = [0 for _ in range(len(light_id_list))]
            timing_strategy = [[] for _ in range(len(light_id_list))]

            state_list = [[] for _ in range(len(light_id_list))]
            action_list = [[] for _ in range(len(light_id_list))]
            reward_list = [[] for _ in range(len(light_id_list))]
            waiting_time, halting_num, emission, fuel_consumption, mean_speed, time_loss = [], [], [], [], [], []
            for t in range(args.episode_time):
                for _ in range(len(time_index)):
                    if time_index[_] == 0:

                        agent = agent_list[_]
                        intersection = light_id_list[_]
                        state = env.get_agent_state(intersection)

                        action = np.clip(np.random.normal(agent.choose_action(np.array(state)), agent.var), -1, 1)

                        strategy = env.process_action(action)
                        reward = env.get_agent_press_reward(intersection)
                        # reward = env.get_light_reward(light_id_list[_])

                        state_list[_].append(state)
                        action_list[_].append(action)
                        reward_list[_].append(reward)

                        if len(state_list[_]) >= 2:  # 智能体训练样本存储
                            agent.store_transition(state_list[_][-2], action_list[_][-2], reward_list[_][-1],
                                                   state_list[_][-1])

                        timing_strategy[_] = strategy
                        time_index[_] = sum(timing_strategy[_])

                        if agent.pointer > args.memory_capacity:
                            agent.var *= 0.995
                            agent.var = max(0.01, agent.var)
                            agent.learn()

                    for i in range(len(timing_strategy[_]) + 1):
                        if sum(timing_strategy[_]) - time_index[_] < sum(timing_strategy[_][:i]):
                            phase_index = 12
                            index = i % phase_index - 1 if i % phase_index != 0 else (phase_index - 1)
                            break

                    env.set_traffic_light(light_id_list[_], index, timing_strategy[_])

                env.simstep()

                for _ in range(len(time_index)):
                    time_index[_] -= 1

                if t % 10 == 0:  # episode % 10 == 9 and
                    for _ in range(len(light_id_list)):
                        w, h, e, f, v, timeLoss = env.get_performance(light_id_list[_])
                        waiting_time.append(w)
                        halting_num.append(h)
                        emission.append(e)
                        fuel_consumption.append(f)
                        mean_speed.append(v)
                        time_loss.append(timeLoss)

            total = sum(sum(row) for row in reward_list)
            count = sum(len(row) for row in reward_list)
            ep_reward = total / count
            ep_wait = sum(waiting_time)
            ep_halt = sum(halting_num)
            ep_emission = sum(emission)
            ep_fuel = sum(fuel_consumption)
            ep_speed = sum(mean_speed) / len(mean_speed)
            ep_timeloss = sum(time_loss)

            writer.add_scalar('reward', ep_reward, episode)
            writer.add_scalar('waiting time', ep_wait, episode)
            writer.add_scalar('halting count', ep_halt, episode)
            writer.add_scalar('carbon emission', ep_emission, episode)
            writer.add_scalar('fuel consumption', ep_fuel, episode)
            writer.add_scalar('average speed', ep_speed, episode)
            writer.add_scalar('time loss', ep_timeloss, episode)

            print('Episode:', episode, agent.var, 'reward:', ep_reward, agent.pointer)

            env.end()

def sim_test_0(exp_cfg):
    '''仿真随机环境零样本迁移'''
    experiment_name = exp_cfg['experiment_name']
    test_model = exp_cfg['test_model']
    mkdir('log/' + experiment_name)
    tf_log_path = 'log/'
    writer = SummaryWriter(tf_log_path + experiment_name)
    # 记录训练属性
    data = {
        'train_mode': 'sim_test_0',
    }
    with open(tf_log_path + experiment_name + "/config.txt", "w") as file:
        json.dump(data, file)

    for episode in range(20):
        with open('data/sim_flow/sim_'+ str(episode+1) + '.json', 'r', encoding='utf-8') as file:
            data = json.load(file)
        env_configs['car_list'] = data["time_list"]
        env_configs['type_list'] = data["type_list"]
        net_mode = data["net_mode"]

        env = Environment(env_configs, net_mode)


        agent = Metagent(state_dim=args.state_dim, action_dim=args.action_dim, hidden=args.hidden,
                         batch_size=args.batch_size,
                         max_action=args.max_action,
                         gamma=args.reward_gamma, lr_a=args.lr_actor, lr_c=args.lr_critic,
                         memory_capacity=args.memory_capacity,
                         policy_freq=args.policy_freq, var=args.var)
        agent.load(test_model)


        # 开启一回合仿真
        env.start_env(turn_on_gui=False)
        time_index = 0

        reward_list = []
        waiting_time, halting_num, emission, fuel_consumption, mean_speed, time_loss = [], [], [], [], [], []
        for t in range(args.episode_time):
            if time_index == 0:
                state = env.get_agent_state()
                # if agent.pointer < agent.memory_capacity:
                #     action = np.random.random(agent.a_dim) * 2 - 1
                if int(net_mode) <= 3:
                    action = agent.choose_action(np.array(state))
                    noise = np.random.normal(0, args.max_action * agent.var, size=args.action_dim - 1)
                    noise = np.append(noise, 0, axis=None)
                    action[-1] = 0
                    action = (action + noise).clip(-args.max_action, args.max_action)
                else:
                    action = np.clip(np.random.normal(agent.choose_action(np.array(state)), 0.01), -1, 1)

                timing_strategy = env.process_action(action)
                reward = env.get_agent_press_reward()
                # reward = env.get_light_reward(light_id_list[_])


                time_index = sum(timing_strategy)


            for i in range(len(timing_strategy) + 1):
                if sum(timing_strategy) - time_index < sum(timing_strategy[:i]):
                    if int(net_mode) <= 3:  # 三岔口，9相位
                        phase_index = 9
                    else:
                        phase_index = 12
                    index = i % phase_index - 1 if i % phase_index != 0 else (phase_index - 1)
                    break

            env.set_traffic_light(env.target_intersection, index, timing_strategy)

            env.simstep()

            time_index -= 1

            if t % 10 == 0:  # episode % 10 == 9 and
                w, h, e, f, v, timeLoss = env.get_performance()
                waiting_time.append(w)
                halting_num.append(h)
                emission.append(e)
                fuel_consumption.append(f)
                mean_speed.append(v)
                time_loss.append(timeLoss)


        ep_wait = sum(waiting_time)
        ep_halt = sum(halting_num)
        ep_emission = sum(emission)
        ep_fuel = sum(fuel_consumption)
        ep_speed = sum(mean_speed) / len(mean_speed)
        ep_timeloss = sum(time_loss)


        writer.add_scalar('waiting time', ep_wait, episode)
        writer.add_scalar('halting count', ep_halt, episode)
        writer.add_scalar('carbon emission', ep_emission, episode)
        writer.add_scalar('fuel consumption', ep_fuel, episode)
        writer.add_scalar('average speed', ep_speed, episode)
        writer.add_scalar('time loss', ep_timeloss, episode)

        print('Episode:', episode, agent.var, 'reward:', agent.pointer)

        env.end()

def real_test(exp_cfg):
    '''真实环境小样本迁移'''
    experiment_name = exp_cfg['experiment_name']
    test_model = exp_cfg['test_model']

    for i in range(20):
        with open('data/real_flow/real_' + str(i + 1) + '.json', 'r', encoding='utf-8') as file:
            data = json.load(file)
        env_configs['car_list'] = data["time_list"]
        env_configs['type_list'] = data["type_list"]
        net_mode = data["net_mode"]

        env = Environment(env_configs, net_mode)

        agent = Metagent(state_dim=args.state_dim, action_dim=args.action_dim, hidden=args.hidden,
                         batch_size=args.batch_size,
                         max_action=args.max_action,
                         gamma=args.reward_gamma, lr_a=args.lr_actor, lr_c=args.lr_critic,
                         memory_capacity=args.memory_capacity,
                         policy_freq=args.policy_freq, var=args.var)
        # agent = Metagent_DDPG(state_dim=args.state_dim, action_dim=args.action_dim, hidden=args.hidden,
        #                  batch_size=args.batch_size,
        #                  max_action=args.max_action,
        #                  gamma=args.reward_gamma, lr_a=args.lr_actor, lr_c=args.lr_critic,
        #                  memory_capacity= 100,
        #                  var=args.var)
        # agent = Metagent_SAC(state_dim=args.state_dim, action_dim=args.action_dim, hidden=args.hidden,
        #                  batch_size=args.batch_size,
        #                  max_action=args.max_action,
        #                  gamma=args.reward_gamma, lr_a=args.lr_actor, lr_c=args.lr_critic,
        #                  memory_capacity= 100,target_entropy=-5)
        # agent = Metagent_PPO(state_dim=args.state_dim, action_dim=args.action_dim, hidden=args.hidden,
        #                  batch_size=128,
        #                  max_action=args.max_action,
        #                  gamma=args.reward_gamma,lr=args.lr_actor,
        #                  memory_capacity=400)


        agent.load(test_model)
        mkdir('log/' + experiment_name + '/' + str(i + 1))
        tf_log_path = 'log/'
        writer = SummaryWriter(tf_log_path + experiment_name + '/' + str(i + 1))
        # 记录训练属性
        data = {
            'train_mode': 'real_test',
        }
        with open(tf_log_path + experiment_name + "/config.txt", "w") as file:
            json.dump(data, file)

        for episode in range(50):
            print("Ep:", episode, time.strftime("%Y-%m-%d %H:%M:%S"))
            # 开启一回合仿真
            env.start_env(turn_on_gui=False)
            time_index = 0
            state_list = []
            action_list = []
            reward_list = []
            waiting_time, halting_num, emission, fuel_consumption, mean_speed, time_loss = [], [], [], [], [], []
            for t in range(args.episode_time):
                if time_index == 0:
                    state = env.get_agent_state(None)
                    # if agent.pointer < agent.memory_capacity:
                    #     action = np.random.random(agent.a_dim) * 2 - 1
                    if int(net_mode) <= 3:
                        action = agent.choose_action(np.array(state))
                        noise = np.random.normal(0, args.max_action * agent.var, size=args.action_dim - 1)
                        noise = np.append(noise, 0, axis=None)
                        action[-1] = 0
                        action = (action + noise).clip(-args.max_action, args.max_action)
                    else:
                        # action = np.clip(np.random.normal(agent.choose_action(np.array(state)), agent.var), -1, 1)
                        action = agent.choose_action(np.array(state))

                    timing_strategy = env.process_action(action)
                    reward = env.get_agent_press_reward()
                    # reward = env.get_light_reward(light_id_list[_])

                    state_list.append(state)
                    action_list.append(action)
                    reward_list.append(reward)

                    if len(state_list) >= 2:  # 智能体训练样本存储

                        agent.store_transition(state_list[-2], action_list[-2], reward_list[-1], state_list[-1])

                    time_index = sum(timing_strategy)

                    if agent.pointer > args.memory_capacity:
                        agent.var *= 0.995
                        agent.var = max(0.01, agent.var)
                        agent.learn()

                for i in range(len(timing_strategy) + 1):
                    if sum(timing_strategy) - time_index < sum(timing_strategy[:i]):
                        if int(net_mode) <= 3:  # 三岔口，9相位
                            phase_index = 9
                        else:
                            phase_index = 12
                        index = i % phase_index - 1 if i % phase_index != 0 else (phase_index - 1)
                        break

                env.set_traffic_light(env.target_intersection, index, timing_strategy)

                env.simstep()

                time_index -= 1

                if t % 10 == 0:  # episode % 10 == 9 and
                    w, h, e, f, v, timeLoss = env.get_performance()
                    waiting_time.append(w)
                    halting_num.append(h)
                    emission.append(e)
                    fuel_consumption.append(f)
                    mean_speed.append(v)
                    time_loss.append(timeLoss)

            ep_reward = sum(reward_list) / len(reward_list)
            ep_wait = sum(waiting_time)
            ep_halt = sum(halting_num)
            ep_emission = sum(emission)
            ep_fuel = sum(fuel_consumption)
            ep_speed = sum(mean_speed) / len(mean_speed)
            ep_timeloss = sum(time_loss)

            writer.add_scalar('reward', ep_reward, episode)
            writer.add_scalar('waiting time', ep_wait, episode)
            writer.add_scalar('halting count', ep_halt, episode)
            writer.add_scalar('carbon emission', ep_emission, episode)
            writer.add_scalar('fuel consumption', ep_fuel, episode)
            writer.add_scalar('average speed', ep_speed, episode)
            writer.add_scalar('time loss', ep_timeloss, episode)

            print('Episode:', episode,  'reward:', ep_reward, agent.pointer)

            env.end()


def real_test_0(exp_cfg):
    '''真实环境零样本迁移'''
    experiment_name = exp_cfg['experiment_name']
    test_model = exp_cfg['test_model']
    mkdir('log/' + experiment_name)
    tf_log_path = 'log/'
    writer = SummaryWriter(tf_log_path + experiment_name)
    # 记录训练属性
    data = {
        'train_mode': 'real_test_0',
    }
    with open(tf_log_path + experiment_name + "/config.txt", "w") as file:
        json.dump(data, file)

    for episode in range(20):
        with open('data/real_flow/real_' + str(episode + 1) + '.json', 'r', encoding='utf-8') as file:
            data = json.load(file)
        env_configs['car_list'] = data["time_list"]
        env_configs['type_list'] = data["type_list"]
        net_mode = data["net_mode"]

        env = Environment(env_configs, net_mode)

        agent = Metagent(state_dim=args.state_dim, action_dim=args.action_dim, hidden=args.hidden,
                         batch_size=args.batch_size,
                         max_action=args.max_action,
                         gamma=args.reward_gamma, lr_a=args.lr_actor, lr_c=args.lr_critic,
                         memory_capacity=args.memory_capacity,
                         policy_freq=args.policy_freq, var=args.var)
        agent.load(test_model)

        # 开启一回合仿真
        env.start_env(turn_on_gui=False)
        time_index = 0

        reward_list = []
        waiting_time, halting_num, emission, fuel_consumption, mean_speed, time_loss = [], [], [], [], [], []
        for t in range(args.episode_time):
            if time_index == 0:
                state = env.get_agent_state()
                # if agent.pointer < agent.memory_capacity:
                #     action = np.random.random(agent.a_dim) * 2 - 1
                if int(net_mode) <= 3:
                    action = agent.choose_action(np.array(state))
                    noise = np.random.normal(0, args.max_action * agent.var, size=args.action_dim - 1)
                    noise = np.append(noise, 0, axis=None)
                    action[-1] = 0
                    action = (action + noise).clip(-args.max_action, args.max_action)
                else:
                    action = np.clip(np.random.normal(agent.choose_action(np.array(state)), 0.01), -1, 1)

                timing_strategy = env.process_action(action)
                reward = env.get_agent_press_reward()
                # reward = env.get_light_reward(light_id_list[_])

                time_index = sum(timing_strategy)

            for i in range(len(timing_strategy) + 1):
                if sum(timing_strategy) - time_index < sum(timing_strategy[:i]):
                    if int(net_mode) <= 3:  # 三岔口，9相位
                        phase_index = 9
                    else:
                        phase_index = 12
                    index = i % phase_index - 1 if i % phase_index != 0 else (phase_index - 1)
                    break

            env.set_traffic_light(env.target_intersection, index, timing_strategy)

            env.simstep()

            time_index -= 1

            if t % 10 == 0:  # episode % 10 == 9 and
                w, h, e, f, v, timeLoss = env.get_performance()
                waiting_time.append(w)
                halting_num.append(h)
                emission.append(e)
                fuel_consumption.append(f)
                mean_speed.append(v)
                time_loss.append(timeLoss)


        ep_wait = sum(waiting_time)
        ep_halt = sum(halting_num)
        ep_emission = sum(emission)
        ep_fuel = sum(fuel_consumption)
        ep_speed = sum(mean_speed) / len(mean_speed)
        ep_timeloss = sum(time_loss)


        writer.add_scalar('waiting time', ep_wait, episode)
        writer.add_scalar('halting count', ep_halt, episode)
        writer.add_scalar('carbon emission', ep_emission, episode)
        writer.add_scalar('fuel consumption', ep_fuel, episode)
        writer.add_scalar('average speed', ep_speed, episode)
        writer.add_scalar('time loss', ep_timeloss, episode)

        print('Episode:', episode, agent.var, 'reward:', agent.pointer)

        env.end()

def test(exp_cfg):
    '''单环境测试'''
    experiment_name = exp_cfg['experiment_name']

    # env_configs['type_list'] = [0.65, 2.5, 3.5, 2.5]
    # env_configs['car_list'] = [92, 84, 68, 76, 92, 62, 60, 97, 61, 94, 93, 53]
    # env_configs['type_list'] = [0.7, 2.5, 3.5, 2.5]

    net_mode = '9'

    env = Environment(env_configs,net_mode)

    agent = Metagent_PPO(state_dim=args.state_dim, action_dim=args.action_dim, hidden=args.hidden, batch_size=args.batch_size,
                           max_action=args.max_action,
                           gamma=args.reward_gamma, lr_a=args.lr_actor, lr_c=args.lr_critic, memory_capacity=args.memory_capacity,
                           policy_freq=args.policy_freq, var=args.var)
    agent.load(exp_cfg['model'])



    mkdir('log/' + experiment_name)
    tf_log_path = 'log/'
    writer = SummaryWriter(tf_log_path + experiment_name)




    for episode in range(100):
        print("Ep:", episode, time.strftime("%Y-%m-%d %H:%M:%S"))
        # 开启一回合仿真
        env.start_env(turn_on_gui=False)
        time_index = 0
        reward_list = []
        waiting_time, halting_num, emission, fuel_consumption, mean_speed, time_loss = [], [], [], [], [], []
        for t in range(args.episode_time):
            if time_index == 0:
                state = env.get_agent_state()
                # if agent.pointer < agent.memory_capacity:
                #     action = np.random.random(agent.a_dim) * 2 - 1
                if int(net_mode) <= 3:
                    action = agent.choose_action(np.array(state))
                    noise = np.random.normal(0, args.max_action * agent.var, size=args.action_dim - 1)
                    noise = np.append(noise, 0, axis=None)
                    action[-1] = 0
                    action = (action + noise).clip(-args.max_action, args.max_action)
                else:
                    action = np.clip(agent.choose_action(np.array(state)),-1, 1)

                timing_strategy = env.process_action(action)
                reward = env.get_agent_press_reward()

                reward_list.append(reward)


                time_index = sum(timing_strategy)

            for i in range(len(timing_strategy) + 1):
                if sum(timing_strategy) - time_index < sum(timing_strategy[:i]):
                    if int(net_mode) <= 3: # 三岔口，9相位
                        phase_index = 9
                    else:
                        phase_index = 12
                    index = i % phase_index - 1 if i % phase_index != 0 else (phase_index - 1)
                    break

            env.set_traffic_light(env.target_intersection, index, timing_strategy)

            env.simstep()

            time_index -= 1

            if t % 10 == 0:  # episode % 10 == 9 and
                w, h, e, f, v, timeLoss = env.get_performance()
                # waiting_time.append(w)
                halting_num.append(h)
                # emission.append(e)
                # fuel_consumption.append(f)
                # mean_speed.append(v)
                # time_loss.append(timeLoss)

        ep_reward = sum(reward_list) / len(reward_list)
        # ep_wait = sum(waiting_time)
        ep_halt = sum(halting_num)
        # ep_emission = sum(emission)
        # ep_fuel = sum(fuel_consumption)
        # ep_speed = sum(mean_speed) / len(mean_speed)
        # ep_timeloss = sum(time_loss)


        writer.add_scalar('reward', ep_reward,episode)
       # writer.add_scalar('waiting time', ep_wait, episode)
        writer.add_scalar('halting count', ep_halt, episode)
        # writer.add_scalar('carbon emission', ep_emission, episode)
        # writer.add_scalar('fuel consumption', ep_fuel, episode)
        # writer.add_scalar('average speed', ep_speed, episode)
        # writer.add_scalar('time loss', ep_timeloss, episode)

        print('Episode:', episode, agent.var, 'reward:', ep_reward, agent.pointer)

        env.end()

def meta_test(exp_cfg):
    '''元测试'''

    experiment_name = exp_cfg['experiment_name']
    test_model = exp_cfg['test_model']

    # env_configs['car_list'] = [22, 44, 124, 68, 96, 96, 68, 44, 22, 124, 96, 96]
    # env_configs['car_list'] = [0, 0, 0, 179, 0, 180, 0, 0, 181, 179, 0, 178]
    # env_configs['car_list'] = [0,89,0,142,0,173,121,0,167,101,0,103]
    # env_configs['car_list'] = [67, 56, 147, 88, 84, 81, 70, 147, 66, 139, 147, 62]
    # env_configs['car_list'] = [100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100]
    env_configs['car_list'] = [160, 160, 160, 160, 20, 20, 20, 20, 160, 20, 20, 160]
    # env_configs['car_list'] = [157, 157, 157, 157, 19, 19, 19, 157, 157, 19, 19, 157]
    env_configs['type_list'] = [0.8, 2.0, 3.0, 3.5, 0.75, 1.5, 3.5, 0.4]

    # env_configs['car_list'] = [18, 126, 18, 126, 126, 127, 127, 127, 18, 127, 128, 126]
    # env_configs['type_list'] = [0.8, 0.0, 1.5, 5.0, 0.75, 0.8, 1.5, 0.4]
    net_mode = '9'



    env = Environment(env_configs, net_mode)
    light_id_list = env.get_light_id()

    agent = Metagent(state_dim=args.state_dim, action_dim=args.action_dim, hidden=args.hidden, batch_size=args.batch_size,
                           max_action=args.max_action,
                           gamma=args.reward_gamma, lr_a=args.lr_actor, lr_c=args.lr_critic, memory_capacity=args.memory_capacity,
                           policy_freq=args.policy_freq, var=args.var)
    agent.load(test_model)
    mkdir('log/' + experiment_name)
    tf_log_path = 'log/'
    writer = SummaryWriter(tf_log_path + experiment_name)
    # 记录训练属性
    data = {
        'train_mode':'meta_test',
        'test_mode':test_model,
        'time_list': env_configs['car_list'],
        'type_list': env_configs['type_list'],
        'net_mode': net_mode
    }
    with open(tf_log_path + experiment_name + "/config.txt", "w") as file:
        json.dump(data, file)


    for episode in range(100):
        print("Ep:", episode, time.strftime("%Y-%m-%d %H:%M:%S"))
        # 开启一回合仿真
        env.start_env(turn_on_gui=False)
        time_index = 0
        state_list = []
        action_list = []
        reward_list = []
        waiting_time, halting_num, emission, fuel_consumption, mean_speed, time_loss = [], [], [], [], [], []
        for t in range(args.episode_time):
            if time_index == 0:
                state = env.get_agent_state()
                # if agent.pointer < agent.memory_capacity:
                #     action = np.random.random(agent.a_dim) * 2 - 1
                if int(net_mode) <= 3:
                    action = agent.choose_action(np.array(state))
                    noise = np.random.normal(0, args.max_action * agent.var, size=args.action_dim - 1)
                    noise = np.append(noise, 0, axis=None)
                    action[-1] = 0
                    action = (action + noise).clip(-args.max_action, args.max_action)
                else:
                    action = np.clip(np.random.normal(agent.choose_action(np.array(state)), agent.var),-1, 1)

                timing_strategy = env.process_action(action)
                reward = env.get_agent_press_reward()
                # reward = env.get_light_reward(light_id_list[_])

                state_list.append(state)
                action_list.append(action)
                reward_list.append(reward)

                if len(state_list) >= 2:                  # 智能体训练样本存储
                    agent.store_transition(state_list[-2], action_list[-2],reward_list[-1], state_list[-1])

                time_index = sum(timing_strategy)

                if agent.pointer > args.memory_capacity:
                    agent.var *= 0.995
                    agent.var = max(0.01, agent.var)
                    agent.learn()


            for i in range(len(timing_strategy) + 1):
                if sum(timing_strategy) - time_index < sum(timing_strategy[:i]):
                    if int(net_mode) <= 3: # 三岔口，9相位
                        phase_index = 9
                    else:
                        phase_index = 12
                    index = i % phase_index - 1 if i % phase_index != 0 else (phase_index - 1)
                    break

            env.set_traffic_light(env.target_intersection, index, timing_strategy)

            env.simstep()

            time_index -= 1

            if t % 10 == 0:  # episode % 10 == 9 and
                w, h, e, f, v, timeLoss = env.get_performance()
                waiting_time.append(w)
                halting_num.append(h)
                emission.append(e)
                fuel_consumption.append(f)
                mean_speed.append(v)
                time_loss.append(timeLoss)



        ep_reward = sum(reward_list) / len(reward_list)
        ep_wait = sum(waiting_time)
        ep_halt = sum(halting_num)
        ep_emission = sum(emission)
        ep_fuel = sum(fuel_consumption)
        ep_speed = sum(mean_speed) / len(mean_speed)
        ep_timeloss = sum(time_loss)

        writer.add_scalar('reward', ep_reward, episode)
        writer.add_scalar('waiting time', ep_wait, episode)
        writer.add_scalar('halting count', ep_halt, episode)
        writer.add_scalar('carbon emission', ep_emission, episode)
        writer.add_scalar('fuel consumption', ep_fuel, episode)
        writer.add_scalar('average speed', ep_speed, episode)
        writer.add_scalar('time loss', ep_timeloss, episode)

        print('Episode:', episode, agent.var, 'reward:', ep_reward, agent.pointer)


        env.end()

if __name__ == "__main__":
    # exp_cfg = {
    #     'experiment_name':'ppo_test1020'
    # }
    # single_train_ppo(exp_cfg)

    # exp_cfg = {
    #     'experiment_name': 'td_multi_1020'
    # }
    # single_train_multi(exp_cfg)

    # exp_cfg = {
    #     'experiment_name':'sactest1015'
    # }
    # single_train_sac(exp_cfg)

    # exp_cfg = {
    #     'experiment_name':'sim_22_general',
    #     'test_model':'C:\githubcode\DR_Meta_com\genralight\model\meta417\meta1800'
    # }
    # sim_test_multi(exp_cfg)

    # exp_cfg = {
    #     'experiment_name':'real-ppo1020',
    #     'test_model':'model/meta_ppo_1017/meta1800'
    # }
    # real_test(exp_cfg)
    #
    # exp_cfg = {
    #     'experiment_name':'com_1',
    #     'test_model':'model/meta_com_1/meta1800'
    # }
    # real_test(exp_cfg)
    # exp_cfg = {
    #     'experiment_name':'com_3',
    #     'test_model':'model/meta_com_3/meta1800'
    # }
    # real_test(exp_cfg)
    # exp_cfg = {
    #     'experiment_name':'com_7',
    #     'test_model':'model/meta_com_7/meta1700'
    # }
    # real_test(exp_cfg)
    #
    # exp_cfg = {
    #     'experiment_name':'com_9',
    #     'test_model':'model/meta_com_9/meta1200'
    # }
    # real_test(exp_cfg)
    #
    # exp_cfg = {
    #     'experiment_name':'sim22_weight_1023',
    #     'test_model':'model/meta401-adv-weigh3/meta600'
    # }
    # sim_test_multi(exp_cfg)
    
    exp_cfg = {
        'experiment_name':'AEW-sim',
        'test_model':'model/116AEW-3/meta1800'
    }
    sim_test(exp_cfg)
    
    exp_cfg = {
        'experiment_name':'AEW-real',
        'test_model':'model/116AEW-3/meta1800'
    }
    real_test(exp_cfg)
    
    exp_cfg = {
        'experiment_name':'AE-sim',
        'test_model':'model/115AE/meta1800'
    }
    sim_test(exp_cfg)
    
    exp_cfg = {
        'experiment_name':'AE-real',
        'test_model':'model/115AE/meta1800'
    }
    real_test(exp_cfg)
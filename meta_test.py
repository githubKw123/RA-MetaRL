import copy
import os
import time
import json
import torch
import random
import numpy as np

from agent import Metagent
from env_config import env_configs
from enviroment import Environment
from torch.utils.tensorboard import SummaryWriter
from config import parse_arguments
from randomflow import random_flow, vehicle_type, generate_flow_list

def mkdir(dir_path):
    if not os.path.exists(dir_path):
        os.makedirs(dir_path)

args = parse_arguments()

# 设置随机种子
np.random.seed(args.seed)
torch.manual_seed(args.seed)
random.seed(args.seed)


def meta_test(exp_cfg):

    experiment_name = exp_cfg['experiment_name']
    test_model = exp_cfg['test_model']

    # env_configs['car_list'] = [22, 44, 124, 68, 96, 96, 68, 44, 22, 124, 96, 96]
    # env_configs['car_list'] = [0, 0, 0, 179, 0, 180, 0, 0, 181, 179, 0, 178]
    # env_configs['car_list'] = [0,89,0,142,0,173,121,0,167,101,0,103]
    # env_configs['car_list'] = [67, 56, 147, 88, 84, 81, 70, 147, 66, 139, 147, 62]

    # env_configs['car_list'] = [160, 160, 160, 160, 20, 20, 20, 20, 160, 20, 20, 160]
    # env_configs['type_list'] = [0.8, 2.0, 3.0, 3.5, 0.75, 1.5, 3.5, 0.4]
    env_configs['car_list'] = [71, 82, 95, 100, 97, 89, 82, 82, 99, 89, 77, 97]
    env_configs['type_list'] = [0.8, 0.0, 2.5, 4.5, 0.5, 1, 2.5, 0.1]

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


    for episode in range(200):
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
    #     'experiment_name':'com-n-37',
    #     'test_model':'model/meta401-rand2/meta1800'
    # }
    # meta_test(exp_cfg)

    exp_cfg = {
        'experiment_name':'com-n-37',
        'test_model':'model/meta401-adv-2/meta500'
    }
    meta_test(exp_cfg)


    exp_cfg = {
        'experiment_name':'com-n-37',
        'test_model':'model/meta401-adv-weigh3/meta600'
    }
    meta_test(exp_cfg)


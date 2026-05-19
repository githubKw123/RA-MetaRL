import json
import multiprocessing
import os
import pandas as pd
import numpy as np
import torch
import torch.nn.functional as F

from agent import advagent
from config import parse_arguments
args = parse_arguments()

net_mode_dict = {'4':[2,2,2,2], '5':[3,2,2,2], '6':[2,3,3,2], '7':[3,2,3,2], '8':[3,3,3,2],
                 '9':[3,3,3,3], '10':[4,3,3,3], '11':[3,4,4,3], '12':[4,3,4,3], '13':[4,4,4,4]}

def mkdir(dir_path):
    if not os.path.exists(dir_path):
        os.makedirs(dir_path)

def normalize(data):
    """归一化到 [0, 1] 范围"""
    min_val = np.min(data)
    max_val = np.max(data)
    return (data - min_val) / (max_val - min_val)

def standardize(data):
    """标准化为均值为 0，标准差为 1"""
    mean = np.mean(data)
    std = np.std(data)
    return (data - mean) / std

def calculate_column_averages(matrix):
    '''求平均特征'''
    # 获取行数和列数
    rows = len(matrix)
    cols = len(matrix[0]) if rows > 0 else 0
    # 初始化一个列表来存储每列的平均值
    averages = [0] * cols
    # 计算每列的总和
    for row in matrix:
        for i in range(cols):
            averages[i] += row[i]
    # 计算每列的平均值
    for i in range(cols):
        averages[i] /= rows
    return averages


def wasserstein_barycenter(p, q):
    # 确保输入是归一化的
    p = np.array(p, dtype=float)
    q = np.array(q, dtype=float)
    assert abs(sum(p) - 1.0) < 1e-10 and abs(sum(q) - 1.0) < 1e-10, "Distributions must be normalized"

    # 计算累积分布
    F_p = np.cumsum(p)
    F_q = np.cumsum(q)

    # 计算平均累积分布
    F_r = (F_p + F_q) / 2

    # 恢复概率分布
    r = np.zeros_like(p)
    r[0] = F_r[0]
    r[1:] = F_r[1:] - F_r[:-1]

    return r


def earth_movers_distance(p, q):
    '''计算推土距离'''
    # 归一化处理
    p = np.array(p, dtype=float)
    q = np.array(q, dtype=float)
    p /= p.sum()
    q /= q.sum()

    # 计算CDF
    cdf_p = np.cumsum(p)
    cdf_q = np.cumsum(q)

    # 计算EMD
    emd = np.sum(np.abs(cdf_p - cdf_q))
    return emd


def average_weight(feat, task):
    '''依照欧氏距离求算新域与现有域平均特征相似度'''
    weight = []

    feat_list = [standardize(sublist) for sublist in feat]
    # feat_list = np.concatenate(feat_list)
    for _ in range(len(task)):
        # 标准化归一化统一
        task_list = [standardize(sublist) for sublist in task[_]]
        # task_list = np.concatenate(task_list)

        # 计算欧氏距离
        distance = np.sqrt(np.sum((feat_list[0] - task_list[0]) ** 2)) * 4 + np.sqrt(np.sum((feat_list[1] - task_list[1]) ** 2)) * 2 + np.sqrt(np.sum(((feat[2] - task[_][2])) ** 2)) * 2

        weight.append(distance)

    weights = [x / sum(weight) for x in weight]
    return weights

def average_weight_was(feat, task):
    '''
    依照推土距离和欧氏距离求算新域与现有域平均特征相似度
    '''
    weight = []
    stats={'feature_0': {'mean': 0.361, 'std': 0.155}, 'feature_1': {'mean': 1.255, 'std': 0.451}, 'feature_2': {'mean': 0.712, 'std': 0.408}, 'feature_3': {'mean': 165.6, 'std': 122.2}}
    
    for _ in range(len(task)):
        # 计算各个特征的原始距离
        dist_0 = earth_movers_distance(feat[0], task[_][0])
        dist_1 = np.sqrt(np.sum((feat[1] - task[_][1]) ** 2))
        dist_2 = np.sqrt(np.sum((feat[2] - task[_][2]) ** 2))
        dist_3 = np.sqrt(np.sum((feat[3] - task[_][3]) ** 2))
        
        # z-score 标准化每个距离
        z_0 = (dist_0 - stats['feature_0']['mean']) / (stats['feature_0']['std'] + 1e-8)
        z_1 = (dist_1 - stats['feature_1']['mean']) / (stats['feature_1']['std'] + 1e-8)
        z_2 = (dist_2 - stats['feature_2']['mean']) / (stats['feature_2']['std'] + 1e-8)
        z_3 = (dist_3 - stats['feature_3']['mean']) / (stats['feature_3']['std'] + 1e-8)
        
        # 加权计算总距离
        distance = abs(z_0) * 3 + abs(z_1) * 2 + abs(z_2) * 1 + abs(z_3) * 4
        

        
        weight.append(distance)
    
    # 归一化权重
    weights = [x / sum(weight) for x in weight]
    
    return weights



def process_net_action(action, net_mode):
    """将网络输出动作转换为实际的配时方案"""
    if int(net_mode) <= 3:
        action = [(action[_] + 1) / 2 for _ in range(len(action) - 1)]  # 从[-1,1]区间映射到[0,1]区间
        phase = [max(int(action[i] * args.GREEN_BASE), args.MIN_GREEN) for i in range(len(action))]  # 计算每个相位的持续时间
        phase_execute = []
        for _ in range(len(phase)):
            phase_execute.extend([phase[_], args.YELLOW_TIME, args.RED_TIME])  # 添加绿灯结束后的黄灯和红灯时间
    else:
        action = [(action[_] + 1) / 2 for _ in range(len(action))]  # 从[-1,1]区间映射到[0,1]区间
        phase = [max(int(action[i] * args.GREEN_BASE), args.MIN_GREEN) for i in range(len(action))]  # 计算每个相位的持续时间
        phase_execute = []
        for _ in range(len(phase)):
            phase_execute.extend([phase[_], args.YELLOW_TIME, args.RED_TIME])  # 添加绿灯结束后的黄灯和红灯时间
    return phase_execute



def print_cpu_count():
    # 获取逻辑 CPU 核心数（线程数）
    logical_cores = os.cpu_count()
    print(f"逻辑 CPU 核心数（线程数）: {logical_cores}")

    # 获取物理 CPU 核心数
    physical_cores = multiprocessing.cpu_count()
    print(f"物理 CPU 核心数: {physical_cores}")

def read_json(json_file_path):
    # 初始化计数器列表，共12个区间，每个区间初始值为0
    time_intervals = [0] * 12
    # 读取JSON文件
    with open(json_file_path, 'r') as file:
        # 假设文件包含一个JSON数组
        data = json.load(file)
        # 遍历每个车辆单元
        for unit in data:
            start_time = unit.get("startTime", 0)
            # 确定属于哪个区间
            if 0 < start_time < 300:
                time_intervals[0] += 1
            elif 300 <= start_time < 600:
                time_intervals[1] += 1
            elif 600 <= start_time < 900:
                time_intervals[2] += 1
            elif 900 <= start_time < 1200:
                time_intervals[3] += 1
            elif 1200 <= start_time < 1500:
                time_intervals[4] += 1
            elif 1500 <= start_time < 1800:
                time_intervals[5] += 1
            elif 1800 <= start_time < 2100:
                time_intervals[6] += 1
            elif 2100 <= start_time < 2400:
                time_intervals[7] += 1
            elif 2400 <= start_time < 2700:
                time_intervals[8] += 1
            elif 2700 <= start_time < 3000:
                time_intervals[9] += 1
            elif 3000 <= start_time < 3300:
                time_intervals[10] += 1
            elif 3300 <= start_time < 3600:
                time_intervals[11] += 1

    return time_intervals


def git_distanse(feat, task):

    distances = []

    for i in range(len(task)):
        task_distances = {}

        # 特征0的推土距离
        task_distances['feature_0_emd'] = earth_movers_distance(feat[0], task[i][0])

        # 特征1的欧氏距离
        task_distances['feature_1_euclidean'] = np.sqrt(np.sum((feat[1] - task[i][1]) ** 2))

        # 特征2的欧氏距离
        task_distances['feature_2_euclidean'] = np.sqrt(np.sum((feat[2] - task[i][2]) ** 2))

        # 特征3的欧氏距离
        task_distances['feature_3_euclidean'] = np.sqrt(np.sum((feat[3] - task[i][3]) ** 2))

        distances.append(task_distances)

    return distances

def save_distances_to_excel(distances, filename='feature_distances.xlsx', experiment_name=None):
    '''
    将特征距离保存到Excel文件

    参数:
    - distances: feature_distances_array函数返回的距离数组
    - filename: Excel文件名
    - experiment_name: 实验名称(可选),用于标识不同的实验
    '''
    # 准备数据
    data = []
    for i, task_dist in enumerate(distances):
        row = {
            'Experiment': experiment_name if experiment_name else 'K',
            'Task': i,
            'Feature_0_EMD': task_dist.get('feature_0_emd', np.nan),
            'Feature_1_Euclidean': task_dist.get('feature_1_euclidean', np.nan),
            'Feature_2_Euclidean': task_dist.get('feature_2_euclidean', np.nan),
            'Feature_3_Euclidean': task_dist.get('feature_3_euclidean', np.nan)
        }
        data.append(row)

    new_df = pd.DataFrame(data)

    # 如果文件已存在,追加数据;否则创建新文件
    if os.path.exists(filename):
        existing_df = pd.read_excel(filename)
        combined_df = pd.concat([existing_df, new_df], ignore_index=True)
    else:
        combined_df = new_df

    # 保存到Excel
    combined_df.to_excel(filename, index=False)


if __name__ == "__main__":
    # 重构真实数据
    # json_path = 'data/scenario/real-3701126122-1h-1990/flow.json'
    # time_intr = read_json(json_path)
    #
    # time_list = [round(count * 0.6)  for count in time_intr]
    # # 构建要保存的JSON数据
    # output_data = {
    #     "time_list": time_list,
    #     "space_list": [0.08,0.04,0.13,0.13,0.04,0.08,0.08,0.04,0.13,0.13,0.08,0.04],
    #     "type_list": [0.8, 0.0, 2.5, 4.5, 0.5, 1, 2.5, 0.1],
    #     "net_mode": '9'
    # }
    #
    # output_file_path = 'data/real_flow/jn_1990.json'
    # # 写入新的JSON文件
    # with open(output_file_path, 'w') as outfile:
    #     json.dump(output_data, outfile, indent=4)  # indent=4 使JSON格式化更美观


    # 生成仿真数据
    # from randomflow import generate_flow_list
    # ret = generate_flow_list(num_dicts=20,st_space_list=[0.08,0.04,0.13,0.13,0.04,0.08,0.08,0.04,0.13,0.13,0.08,0.04],st_car_total=1000)
    # for i in range(len(ret)):
    #     output_file_path = 'data/sim_flow/train_'+str(i+1)+'.json'
    #     output_data = {
    #         "time_list": ret[i]['car_list'],
    #         "space_list": [0.08,0.04,0.13,0.13,0.04,0.08,0.08,0.04,0.13,0.13,0.08,0.04],
    #         "type_list": ret[i]['type_list'],
    #         "net_mode": ret[i]['net_mode']
    #     }
    #     with open(output_file_path, 'w') as outfile:
    #         json.dump(output_data, outfile, indent=4)  # indent=4 使JSON格式化更美观



    # 生成多路口流量

    for i in range(20):
        output_file_path = 'data/sim22_flow/sim22_'+str(i+1)+'.json'

        # 依照高斯分布生成的路线比例
        mean = 200
        std = 60
        gaussian_array_time = np.random.normal(mean, std, 12)
        time_list = gaussian_array_time.tolist()


        # 依照高斯分布生成的路线比例
        mean = 1
        std = 0.1
        gaussian_array = np.random.normal(mean, std, (8, 8))

        np.fill_diagonal(gaussian_array, 0)
        total_sum = np.sum(gaussian_array)
        normalized_array = gaussian_array / total_sum
        space_list = normalized_array.tolist()

        output_data = {
            "time_list": time_list,
            "space_list": space_list,
            "type_list": [0.8,0.0,2.5,4.5,0.5,1,2.5,0.1],
            "net_mode": '22'
        }
        with open(output_file_path, 'w') as outfile:
            json.dump(output_data, outfile, indent=4)  # indent=4 使JSON格式化更美观
    # 仿真数据增广
    # with open('data/sim_flow/sim_19.json', 'r', encoding='utf-8') as file:
    #     data = json.load(file)
    # car_adv_agent = advagent(state_dim=12, action_dim=12, hidden=args.hidden, batch_size=args.batch_size,
    #                      max_action=args.max_action,
    #                      gamma=args.reward_gamma, lr_a=args.lr_actor, lr_c=args.lr_critic,
    #                      memory_capacity=500,
    #                      policy_freq=args.policy_freq, var=args.var)
    # car_adv_agent.load('model/adv_time/adv500')
    # state = data["time_list"]
    # for _ in range(3):
    #     action = car_adv_agent.choose_action(np.array(state))
    #     state = car_adv_agent.process_car_action(state, action)
    # print(state)
    #
    # type_adv_agent = advagent(state_dim=8, action_dim=8, hidden=args.hidden, batch_size=args.batch_size,
    #                      max_action=args.max_action,
    #                      gamma=args.reward_gamma, lr_a=args.lr_actor, lr_c=args.lr_critic,
    #                      memory_capacity=500,
    #                      policy_freq=args.policy_freq, var=args.var)
    # type_adv_agent.load('model/adv_type/adv500')
    # state = data["type_list"]
    # for _ in range(2):
    #     action = type_adv_agent.choose_action(np.array(state))
    #     state = type_adv_agent.process_type_action(state, action)
    # print(state)




















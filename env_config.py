env_configs = {
    # 信号灯时长设置
    'yellow': 3,  # 全红灯时长可以设为0，但黄灯不能为0
    'red': 2, # 全红相位
    'min_green': 5,
    'max_green': 35,

    'mode': 'switch', # 'switch' or 'time' 配时或转换两种模式
    'reward': 'pressure', # 'pressure' or 'throughput' 压力值奖励和吞吐量奖励两种

    # 'net_mode': '9',  # 路网类型
    'intersection': 'intersection_0', # 交叉口名称

    #'car_list': [22, 44, 124, 68, 96, 96, 68, 44, 22, 124, 96, 96], # 车辆时间分布，每个时间段车辆数
    'car_list': [44, 44, 124, 68, 96, 120, 68, 44, 88, 124, 96, 96], # 车辆时间分布，每个时间段车辆数
    'space_list': [0.08,0.04,0.13,0.13,0.04,0.08,0.08,0.04,0.13,0.13,0.08,0.04], # 每个车流空间分布概率 直行三倍左右转
    #'space_list' = [0.05,0.05,0.15,0.15,0.05,0.05,0.05,0.05,0.15,0.15,0.05,0.05]
    'space_list_3': [0.23, 0.23, 0.04, 0.23, 0.23, 0.04], # 每个车流空间分布概率 直行三倍左右转
    'type_list': [0.8, 0.0, 2.5, 4.5, 0.5, 1, 2.5, 0.1],
    'bike_ratio': 0, # 非机动车占比
    'truck_ratio': 0.1, # 大型车占比
    'weather': 'sunny', # 天气标识

    'rou_path':'sumo_env/rou.rou.xml',
    'type_path':'sumo_env/type.rou.xml',
    'sumocfg_path':'sumo_env/env.sumocfg',
    'net_path':'sumo_env/single_3.net.xml'
}
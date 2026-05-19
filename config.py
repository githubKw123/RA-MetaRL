import argparse


def parse_arguments():
    parser = argparse.ArgumentParser()

    parser.add_argument('--use_car_adv', type=bool, default=True, help='是否使用车辆生成智能体')
    parser.add_argument('--use_net_adv', type=bool, default=False, help='是否使用空间分布智能体')
    parser.add_argument('--use_type_adv', type=bool, default=True, help='是否使用状态智能体')
    parser.add_argument('--use_matd3_adv', type=bool, default=False, help='是否使用matd3智能体')
    parser.add_argument('--use_weight', type=bool, default=True, help='是否使用权重模块')
    # parser.add_argument('--use_meta', type=bool, default=True, help='是否使用元智能体')
    parser.add_argument('--pre_trained', type=bool, default=False, help='元智能体是否预训练')
    parser.add_argument('--was', type=bool, default=True, help='是否使用推土距离')

    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    parser.add_argument('--sumo_gui', type=int, default=0, help="是否显示SUMO图形界面")



    parser.add_argument('--state_dim', type=int, default=4, help="输入维度")
    parser.add_argument('--action_dim', type=int, default=5, help="输出动作维度")
    parser.add_argument('--hidden', type=list, default=[512, 256], help="隐藏层")
    parser.add_argument('--max_action', type=int, default=1, help="动作边界")
    parser.add_argument('--memory_capacity', type=int, default=1000, help="记忆库大小")
    parser.add_argument('--batch_size', type=int, default=128, help="批处理大小")                            # 128

    parser.add_argument('--lr_actor', type=float, default=0.0001, help="actor网络学习率")
    parser.add_argument('--lr_critic', type=float, default=0.0001, help="critic网络学习率")

    parser.add_argument('--step_size_actor', type=int, default=100, help="actor网络学习率衰减步数")   # 100
    parser.add_argument('--step_size_critic', type=int, default=100, help="critic网络学习率衰减步数")  # 100
    parser.add_argument('--gamma_actor', type=float, default=0.5, help="actor网络学习率衰减大小")
    parser.add_argument('--gamma_critic', type=float, default=0.5, help="critic网络学习率衰减大小")

    parser.add_argument('--policy_freq', type=int, default=2, help="actor网络延迟更新参数")
    parser.add_argument('--reward_gamma', type=float, default=0.99, help="Q函数的折扣因子")
    parser.add_argument('--tau', type=float, default=0.005, help="目标网络的软交换系数")

    parser.add_argument('--noise_sigma', type=float, default=0.2, help='目标网络噪声探索因子')
    parser.add_argument('--noise_c', type=float, default=0.5, help='目标网络噪声探索边界')
    parser.add_argument('--var', type=float, default=0.5, help='智能体的动作探索因子')      # 0.5

    parser.add_argument('--kappa', type=float, default=0.15, help='奖励函数系数1')
    parser.add_argument('--rho', type=int, default=2, help='奖励函数系数2')
    parser.add_argument('--varsigma', type=int, default=60, help='奖励参考等待时长')

    parser.add_argument('--max_episodes', type=int, default=300, help='仿真回合数')
    parser.add_argument('--test_episodes', type=int, default=200, help='测试集仿真回合数')
    parser.add_argument('--episode_time', type=int, default=3600, help='每回合持续时间')
    parser.add_argument('--start_learn', type=int, default=256, help='智能体开始训练时的指示符')               # 256



    parser.add_argument('--min_num', type=float, default=1e-5, help='一个很小的数')
    parser.add_argument('--MIN_GREEN', type=int, default=5, help='最短绿灯时间')
    parser.add_argument('--PHASE', type=int, default=4, help='规定相位数')
    parser.add_argument('--GREEN_BASE', type=int, default=25, help='最长绿灯时间')
    parser.add_argument('--YELLOW_TIME', type=int, default=3, help='黄灯持续时间')
    parser.add_argument('--RED_TIME', type=int, default=2, help='红灯持续时间')



    parser.add_argument('--task_num', type=int, default=4, help='元训练过程中每次采样的子任务数') # 多线程任务时这个也是线程数，注意不要超过CPU核心数
    parser.add_argument('--random_task_num', type=int, default=2, help='元训练过程中保持随机的任务数')
    parser.add_argument('--adv_task_num', type=int, default=2, help='元训练过程中adv控制的任务数')
    parser.add_argument('--episode_task_num', type=int, default=7, help='元训练时每个子任务的采集经验回合数')
    parser.add_argument('--pool_update', type=int, default=2, help='环境池更新频率')
    parser.add_argument('--ppo_update', type=int, default=12, help='PPO更新频率')
    parser.add_argument('--trajectory_len', type=int, default=64, help='元训练时每个任务的轨迹长度')
    parser.add_argument('--episode_meta_learn', type=int, default=2000, help='元训练过程回合数')
    parser.add_argument('--episode_adv_learn', type=int, default=1000, help='adv训练过程回合数')

    return parser.parse_args()
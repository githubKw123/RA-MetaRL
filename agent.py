import copy
from collections import deque
from operator import itemgetter

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch import optim

from config import parse_arguments
from torch.distributions import MultivariateNormal
from torch.distributions import Normal
from torch.distributions import Categorical
import random

args = parse_arguments()


if(torch.cuda.is_available()):
    device = torch.device('cuda:0')
    torch.cuda.empty_cache()
else:
    device = torch.device('cpu')
device = torch.device('cpu')
class Actor(nn.Module):           # 定义 actor 网络结构 TD3用
    def __init__(self, state_dim, action_dim, hidden, max_action):
        super(Actor, self).__init__()
        self.state_dim = state_dim
        self.l1 = nn.Linear(state_dim , hidden[0])
        self.l2 = nn.Linear(hidden[0], hidden[1])
        self.l3 = nn.Linear(hidden[1], action_dim)
        self.max_action = max_action

    def forward(self, x):
        x = F.relu(self.l1(x))
        x = F.relu(self.l2(x))
        x = self.max_action * torch.tanh(self.l3(x))
        return x

class Critic(nn.Module):          # 定义 critic 网络结构 TD3用
    def __init__(self, state_dim, action_dim, hidden):
        super(Critic, self).__init__()
        self.state_dim = state_dim

        # Q1 architecture   计算 Q1
        self.l1 = nn.Linear(state_dim + action_dim, hidden[0])
        self.l2 = nn.Linear(hidden[0], hidden[1])
        self.l3 = nn.Linear(hidden[1], 1)

        # Q2 architecture   计算 Q2
        self.l4 = nn.Linear(state_dim + action_dim, hidden[0])
        self.l5 = nn.Linear(hidden[0], hidden[1])
        self.l6 = nn.Linear(hidden[1], 1)

    def forward(self, x, u):

        xu = torch.cat([x, u], 1)

        x1 = F.relu(self.l1(xu))
        x1 = F.relu(self.l2(x1))
        x1 = self.l3(x1)

        x2 = F.relu(self.l4(xu))
        x2 = F.relu(self.l5(x2))
        x2 = self.l6(x2)
        return x1, x2

    def Q1(self, x, u):  # 新增一个Q值输出的方法，只使用其中一个网络的结果作为输出，避免重复计算

        xu = torch.cat([x, u], 1)

        x1 = F.relu(self.l1(xu))
        x1 = F.relu(self.l2(x1))
        x1 = self.l3(x1)
        return x1

class critic(nn.Module):          # 定义 critic 网络结构 ddpg用
    def __init__(self, state_dim, action_dim, hidden):
        super(critic, self).__init__()
        self.state_dim = state_dim

        # Q architecture   计算 Q
        self.l1 = nn.Linear(state_dim + action_dim, hidden[0])
        self.l2 = nn.Linear(hidden[0], hidden[1])
        self.l3 = nn.Linear(hidden[1], 1)



    def forward(self, x , u):

        xu = torch.cat([x, u], 1)

        x1 = F.relu(self.l1(xu))
        x1 = F.relu(self.l2(x1))
        x1 = self.l3(x1)

        return x1



class ActorCritic(nn.Module):
    """PPO的Actor-Critic网络"""

    def __init__(self, state_dim, action_dim, hidden, max_action):
        super(ActorCritic, self).__init__()
        self.max_action = max_action

        # Actor网络：输出动作均值
        self.actor_fc1 = nn.Linear(state_dim, hidden[0])
        self.actor_fc2 = nn.Linear(hidden[0], hidden[1])
        self.actor_mean = nn.Linear(hidden[1], action_dim)

        # 可学习的log std（也可以设为固定值）
        self.actor_log_std = nn.Parameter(torch.zeros(1, action_dim))

        # Critic网络：输出状态值V(s)
        self.critic_fc1 = nn.Linear(state_dim, hidden[0])
        self.critic_fc2 = nn.Linear(hidden[0], hidden[1])
        self.critic_value = nn.Linear(hidden[1], 1)

        self._initialize_weights()

    def _initialize_weights(self):
        """初始化网络权重"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.constant_(m.bias, 0)

        # Actor输出层使用小的初始化
        nn.init.orthogonal_(self.actor_mean.weight, gain=0.01)
        nn.init.constant_(self.actor_mean.bias, 0)

    def forward(self, state):
        """同时返回动作分布和状态值"""
        # Actor前向传播
        x = F.relu(self.actor_fc1(state))
        x = F.relu(self.actor_fc2(x))
        mean = torch.tanh(self.actor_mean(x)) * self.max_action
        std = torch.exp(self.actor_log_std).expand_as(mean)

        # Critic前向传播
        v = F.relu(self.critic_fc1(state))
        v = F.relu(self.critic_fc2(v))
        value = self.critic_value(v)

        return mean, std, value

    def get_action(self, state, deterministic=False):
        """采样动作"""
        mean, std, _ = self.forward(state)

        if deterministic:
            return mean, None

        dist = Normal(mean, std)
        action = dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1, keepdim=True)

        # 限制动作范围
        action = torch.clamp(action, -self.max_action, self.max_action)

        return action, log_prob

    def evaluate_actions(self, state, action):
        """评估给定状态和动作，返回log_prob、熵和状态值"""
        mean, std, value = self.forward(state)

        dist = Normal(mean, std)
        log_prob = dist.log_prob(action).sum(dim=-1, keepdim=True)
        entropy = dist.entropy().sum(dim=-1, keepdim=True)

        return log_prob, entropy, value


class GaussianActor(nn.Module):
    '''SAC用'''
    def __init__(self, state_dim, action_dim, hidden, max_action, log_std_min=-20, log_std_max=2):
        super(GaussianActor, self).__init__()
        self.max_action = max_action
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max

        self.fc1 = nn.Linear(state_dim, hidden[0])
        self.fc2 = nn.Linear(hidden[0], hidden[1])
        self.mean = nn.Linear(hidden[1], action_dim)
        self.log_std = nn.Linear(hidden[1], action_dim)

    def forward(self, state):
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        mean = self.mean(x)
        log_std = self.log_std(x)
        log_std = torch.clamp(log_std, self.log_std_min, self.log_std_max)
        return mean, log_std

    def sample(self, state):
        """采样动作并返回log_prob"""
        mean, log_std = self.forward(state)
        std = log_std.exp()

        # 重参数化技巧
        normal = Normal(mean, std)
        x_t = normal.rsample()  # 带梯度的采样
        y_t = torch.tanh(x_t)
        action = y_t * self.max_action

        # 计算log_prob（需要修正tanh的雅可比行列式）
        log_prob = normal.log_prob(x_t)
        log_prob -= torch.log(self.max_action * (1 - y_t.pow(2)) + 1e-6)
        log_prob = log_prob.sum(dim=-1, keepdim=True)

        mean = torch.tanh(mean) * self.max_action
        return action, log_prob, mean


class Metagent(object):
    def __init__(self, state_dim, action_dim, hidden, max_action, memory_capacity, gamma, lr_a, lr_c, var, batch_size, policy_freq,):
        self.s_dim = state_dim      # 状态维度
        self.a_dim = action_dim      # 动作维度
        self.hidden = hidden         # 隐藏层
        self.lr_a = lr_a             # 学习率
        self.lr_c = lr_c            #
        self.memory_capacity = memory_capacity      # 记忆库大小
        self.memory = dict()                        # 记忆库
        self.pointer = 0                            # 记忆库存储数据指针
        self.gamma = gamma
        self.max_action = max_action
        self.var = var
        self.batch_size = batch_size  # 批处理大小

        # 创建对应的四个网络
        self.actor = Actor(state_dim, action_dim, hidden, max_action)
        self.actor_target = Actor(state_dim, action_dim, hidden, max_action)
        self.actor_target.load_state_dict(self.actor.state_dict())    # 存储网络名字和对应参数
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=self.lr_a)  # actor 优化器
        self.scheduler_actor = torch.optim.lr_scheduler.StepLR(self.actor_optimizer, step_size=args.step_size_actor, gamma=args.gamma_actor)#500

        self.critic = Critic(state_dim, action_dim, hidden)
        self.critic_target = Critic(state_dim, action_dim, hidden)
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=self.lr_c)
        self.scheduler_critic = torch.optim.lr_scheduler.StepLR(self.critic_optimizer, step_size=args.step_size_critic, gamma=args.gamma_critic)#300


        self.policy_freq = policy_freq              # 策略网络延迟更新参数
        self.total_it = 0

    def store_transition(self, s, a, r, s_):
        # transition = np.hstack((s, a, [r], s_))
        # index = self.pointer % self.memory_capacity
        # self.memory[index, :] = transition
        index = self.pointer % self.memory_capacity
        self.memory[index] = [s, a, r, s_]
        self.pointer += 1

    #  Todo
    def choose_action(self, state):
        state = torch.FloatTensor(state.reshape(1, -1))
        return self.actor(state).cpu().data.numpy().flatten()

    # Todo
    def learn(self):
        """智能体训练"""
        self.total_it += 1
        batch_size = min(len(self.memory), self.batch_size)
        if batch_size >= 2:
            # 抽样
            indices = np.random.choice(self.memory_capacity, size = batch_size)
            # batch_trans = self.memory[indices, :]
            batch_trans = itemgetter(*indices)(self.memory)

            # state = torch.FloatTensor(batch_trans[:, :self.s_dim])
            # action = torch.FloatTensor(batch_trans[:, self.s_dim:self.s_dim + self.a_dim])
            # reward = torch.FloatTensor(batch_trans[:, -self.s_dim - 1: -self.s_dim])
            # next_state = torch.FloatTensor(batch_trans[:, -self.s_dim:])

            state = torch.torch.from_numpy((np.array([x[0] for x in batch_trans]))).float().squeeze(1)
            action = torch.from_numpy((np.array([x[1] for x in batch_trans]))).float()  # 该批次样本中的动作信息
            reward = torch.FloatTensor([x[2] for x in batch_trans])                     # 该批次样本中的奖励信息
            next_state = torch.torch.from_numpy((np.array([x[3] for x in batch_trans]))).float().squeeze(1)

            with torch.no_grad():
                noise = (torch.randn_like(action) * args.noise_sigma).clamp(-args.noise_c, args.noise_c)
                next_action = (self.actor_target(next_state) + noise).clamp(-self.max_action, self.max_action)

                # 计算Q值
                target_Q1, target_Q2 = self.critic_target(next_state, next_action)
                target_Q = torch.min(target_Q1, target_Q2)
                target_Q = reward.reshape(-1, 1) + (self.gamma * target_Q).detach()

            current_Q1, current_Q2 = self.critic(state, action)
            # 计算损失
            critic_loss = F.mse_loss(current_Q1, target_Q) + F.mse_loss(current_Q2, target_Q)

            # 更新critic
            self.critic_optimizer.zero_grad()
            critic_loss.backward()
            self.critic_optimizer.step()
            self.scheduler_critic.step()

            # 各时间更新
            if self.total_it % self.policy_freq == 0:
                # 计算actor损失
                actor_loss = -self.critic.Q1(state, self.actor(state)).mean()
                # 更新actor
                self.actor_optimizer.zero_grad()
                actor_loss.backward()
                self.actor_optimizer.step()

                # 软更新目标网络
                for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
                    target_param.data.copy_(args.tau * param.data + (1 - args.tau) * target_param.data)

                for param, target_param in zip(self.actor.parameters(), self.actor_target.parameters()):
                    target_param.data.copy_(args.tau * param.data + (1 - args.tau) * target_param.data)

                self.scheduler_actor.step()

    # 元更新
    def meta_learn(self, meta_trajectory_list, weight=None):
        """元智能体训练"""
        self.total_it += 1
        critic_loss_sum, actor_loss_sum = 0, 0
        b_size = len(meta_trajectory_list)
        for task in range(len(meta_trajectory_list)):
            batch_trans = meta_trajectory_list[task]

            state = torch.torch.from_numpy((np.array([x[0] for x in batch_trans]))).float().squeeze(1)
            action = torch.from_numpy((np.array([x[1] for x in batch_trans]))).float()  # 该批次样本中的动作信息
            reward = torch.FloatTensor([x[2] for x in batch_trans])                     # 该批次样本中的奖励信息
            next_state = torch.torch.from_numpy((np.array([x[3] for x in batch_trans]))).float().squeeze(1)

            with torch.no_grad():
                noise = (torch.randn_like(action) * args.noise_sigma).clamp(-args.noise_c, args.noise_c)
                next_action = (self.actor_target(next_state) + noise).clamp(-self.max_action, self.max_action)

                # 计算目标Q值
                target_Q1, target_Q2 = self.critic_target(next_state, next_action)
                target_Q = torch.min(target_Q1, target_Q2)
                target_Q = reward.reshape(-1, 1) + (self.gamma * target_Q).detach()

            # 计算critic的loss和
            current_Q1, current_Q2 = self.critic(state, action)
            critic_loss = F.mse_loss(current_Q1, target_Q) + F.mse_loss(current_Q2, target_Q)
            if weight == None:
                critic_loss_sum += critic_loss / b_size
            else:
                critic_loss_sum += critic_loss * weight[task]

        # 更新loss和

        self.critic_optimizer.zero_grad()
        critic_loss_sum.backward()
        self.critic_optimizer.step()
        self.scheduler_critic.step()



        # 间隔更新actor网络
        if self.total_it % self.policy_freq == 0:
            for task in range(len(meta_trajectory_list)):
                batch_trans = meta_trajectory_list[task]
                state = torch.torch.from_numpy((np.array([x[0] for x in batch_trans]))).float().squeeze(1)
                # 计算actor的loss和
                actor_loss = -self.critic.Q1(state, self.actor(state)).mean()
                if weight == None:
                    actor_loss_sum += actor_loss / b_size
                else:
                    actor_loss_sum += actor_loss * weight[task]

                # Optimize the actor

            self.actor_optimizer.zero_grad()
            actor_loss_sum.backward()
            self.actor_optimizer.step()
            self.scheduler_actor.step()
            # Update the frozen target models
            for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
                target_param.data.copy_(args.tau * param.data + (1 - args.tau) * target_param.data)

            for param, target_param in zip(self.actor.parameters(), self.actor_target.parameters()):
                target_param.data.copy_(args.tau * param.data + (1 - args.tau) * target_param.data)

    # 本地更新
    def task_learn(self):
        batch_size = min(len(self.memory), self.batch_size)
        # 抽样
        indices = np.random.choice(min(self.pointer, self.memory_capacity), size=batch_size)
        batch_trans = itemgetter(*indices)(self.memory)

        state = torch.torch.from_numpy((np.array([x[0] for x in batch_trans]))).float().squeeze(1)
        action = torch.from_numpy((np.array([x[1] for x in batch_trans]))).float()  # 该批次样本中的动作信息
        reward = torch.FloatTensor([x[2] for x in batch_trans])  # 该批次样本中的奖励信息
        next_state = torch.torch.from_numpy((np.array([x[3] for x in batch_trans]))).float().squeeze(1)

        with torch.no_grad():
            noise = (torch.randn_like(action) * args.noise_sigma).clamp(-args.noise_c, args.noise_c)
            next_action = (self.actor_target(next_state) + noise).clamp(-self.max_action, self.max_action)

            # 计算Q值
            target_Q1, target_Q2 = self.critic_target(next_state, next_action)
            target_Q = torch.min(target_Q1, target_Q2)
            target_Q = reward.reshape(-1, 1) + (self.gamma * target_Q).detach()

        current_Q1, current_Q2 = self.critic(state, action)
        critic_loss = F.mse_loss(current_Q1, target_Q) + F.mse_loss(current_Q2, target_Q)

        # 更新critic
        self.critic_optimizer.zero_grad()
        critic_loss.backward(retain_graph=True)
        self.critic_optimizer.step()
        # self.scheduler_critic.step()


        actor_loss = -self.critic.Q1(state, self.actor(state)).mean()
        # 更新actor
        self.actor_optimizer.zero_grad()
        actor_loss.backward(retain_graph=True)
        self.actor_optimizer.step()


    def save(self, filename):
        # 保存模型
        torch.save(self.critic.state_dict(), filename + "_critic")
        # torch.save(self.critic_optimizer.state_dict(), filename + "_critic_optimizer")

        torch.save(self.actor.state_dict(), filename + "_actor")
        # torch.save(self.actor_optimizer.state_dict(), filename + "_actor_optimizer")

    def load(self, filename):
        # 加载模型
        self.critic.load_state_dict(torch.load(filename + "_critic"))
        # self.critic_optimizer.load_state_dict(torch.load(filename + "_critic_optimizer"))
        # self.critic_target = copy.deepcopy(self.critic)

        self.actor.load_state_dict(torch.load(filename + "_actor"))
        # self.actor_optimizer.load_state_dict(torch.load(filename + "_actor_optimizer"))
        # self.actor_target = copy.deepcopy(self.actor)



class Metagent_PPO(object):
    def __init__(self, state_dim, action_dim, hidden, max_action, memory_capacity,
                 gamma, lr, batch_size, clip_epsilon=0.2, k_epochs=10, lamda=0.95):
        self.s_dim = state_dim
        self.a_dim = action_dim
        self.hidden = hidden
        self.max_action = max_action
        self.memory_capacity = memory_capacity
        self.memory = []
        self.gamma = gamma
        self.batch_size = batch_size
        self.clip_epsilon = clip_epsilon
        self.k_epochs = k_epochs
        self.lamda = lamda
        self.pointer = 0
        # 当前策略网络
        self.policy = ActorCritic(state_dim, action_dim, hidden, max_action)
        # 旧策略网络（用于存储采样时的策略）
        self.policy_old = ActorCritic(state_dim, action_dim, hidden, max_action)
        self.policy_old.load_state_dict(self.policy.state_dict())

        # 优化器
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=lr)
        self.scheduler = torch.optim.lr_scheduler.StepLR(
            self.optimizer, step_size=args.step_size_actor, gamma=args.gamma_actor)

    def store_transition(self, s, a, r, s_, done):
        """存储经验"""
        self.memory.append([s, a, r, s_, done])
        self.pointer += 1

    def choose_action(self, state, deterministic=False):
        """选择动作（使用旧策略）"""
        state = torch.FloatTensor(state.reshape(1, -1))
        with torch.no_grad():
            action, _ = self.policy_old.get_action(state, deterministic)
        return action.cpu().numpy().flatten()

    def compute_gae(self, rewards, values, next_values, dones):
        """计算广义优势估计(GAE)"""
        advantages = []
        gae = 0

        for i in reversed(range(len(rewards))):
            delta = rewards[i] + self.gamma * next_values[i] * (1 - dones[i]) - values[i]
            gae = delta + self.gamma * self.lamda * (1 - dones[i]) * gae
            advantages.insert(0, gae)

        return torch.FloatTensor(advantages).unsqueeze(1)

    def learn(self):
        """
        智能体训练(PPO算法)
        关键：使用policy_old作为行为策略，policy作为目标策略
        """
        if len(self.memory) < 2:
            return

        # 1. 从memory中提取所有数据
        states = torch.from_numpy(np.array([x[0] for x in self.memory])).float()
        if states.dim() == 3:
            states = states.squeeze(1)
        actions = torch.from_numpy(np.array([x[1] for x in self.memory])).float()
        rewards = torch.FloatTensor([x[2] for x in self.memory])
        next_states = torch.from_numpy(np.array([x[3] for x in self.memory])).float()
        if next_states.dim() == 3:
            next_states = next_states.squeeze(1)
        dones = torch.FloatTensor([x[4] for x in self.memory])

        # 2. 使用policy_old计算old_log_probs和GAE
        with torch.no_grad():
            old_log_probs, _, old_values = self.policy_old.evaluate_actions(states, actions)
            _, _, next_values = self.policy_old.evaluate_actions(next_states, actions)

            # 计算GAE和returns
            advantages = self.compute_gae(rewards, old_values.squeeze(),
                                          next_values.squeeze(), dones)
            returns = advantages + old_values

            # 标准化优势函数
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # 3. PPO多epoch更新（更新policy，保持policy_old不变）
        dataset_size = len(self.memory)
        for epoch in range(self.k_epochs):
            # 打乱数据顺序
            indices = np.random.permutation(dataset_size)

            # Mini-batch更新
            for start_idx in range(0, dataset_size, self.batch_size):
                end_idx = min(start_idx + self.batch_size, dataset_size)
                batch_indices = indices[start_idx:end_idx]

                batch_states = states[batch_indices]
                batch_actions = actions[batch_indices]
                batch_old_log_probs = old_log_probs[batch_indices]
                batch_advantages = advantages[batch_indices]
                batch_returns = returns[batch_indices]

                # 使用当前policy评估
                new_log_probs, entropy, values = self.policy.evaluate_actions(
                    batch_states, batch_actions)

                # 计算PPO损失
                ratio = torch.exp(new_log_probs - batch_old_log_probs)
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(ratio, 1 - self.clip_epsilon,
                                    1 + self.clip_epsilon) * batch_advantages

                actor_loss = -torch.min(surr1, surr2).mean()
                critic_loss = F.mse_loss(values, batch_returns)
                entropy_loss = -entropy.mean()

                # 总损失
                loss = actor_loss + 0.5 * critic_loss + 0.01 * entropy_loss

                # 更新网络
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)
                self.optimizer.step()

        # 4. 更新完成后，将当前policy复制给policy_old
        self.policy_old.load_state_dict(self.policy.state_dict())

        # 5. 清空memory
        self.memory.clear()
        self.pointer = 0

        self.scheduler.step()

    def meta_learn(self, meta_trajectory_list, weight=None):
        """
        元智能体训练(PPO算法)
        每个任务的轨迹都是用policy_old采样的
        """
        b_size = len(meta_trajectory_list)

        # 1. 为所有任务预计算old_log_probs和GAE
        all_task_data = []

        for task_idx, batch_trans in enumerate(meta_trajectory_list):
            states = torch.from_numpy(np.array([x[0] for x in batch_trans])).float()
            if states.dim() == 3:
                states = states.squeeze(1)
            actions = torch.from_numpy(np.array([x[1] for x in batch_trans])).float()
            rewards = torch.FloatTensor([x[2] for x in batch_trans])
            next_states = torch.from_numpy(np.array([x[3] for x in batch_trans])).float()
            if next_states.dim() == 3:
                next_states = next_states.squeeze(1)
            dones = torch.FloatTensor([x[4] for x in batch_trans])

            # 用policy_old计算
            with torch.no_grad():
                old_log_probs, _, old_values = self.policy_old.evaluate_actions(states, actions)
                _, _, next_values = self.policy_old.evaluate_actions(next_states, actions)

                advantages = self.compute_gae(rewards, old_values.squeeze(),
                                              next_values.squeeze(), dones)
                returns = advantages + old_values
                advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

            all_task_data.append({
                'states': states,
                'actions': actions,
                'old_log_probs': old_log_probs,
                'advantages': advantages,
                'returns': returns,
                'weight': 1.0 / b_size if weight is None else weight[task_idx]
            })

        # 2. PPO多epoch更新
        for epoch in range(self.k_epochs):
            total_loss = 0

            for task_data in all_task_data:
                states = task_data['states']
                actions = task_data['actions']
                old_log_probs = task_data['old_log_probs']
                advantages = task_data['advantages']
                returns = task_data['returns']
                w = task_data['weight']

                # 用当前policy评估
                new_log_probs, entropy, values = self.policy.evaluate_actions(states, actions)

                # 计算损失
                ratio = torch.exp(new_log_probs - old_log_probs)
                surr1 = ratio * advantages
                surr2 = torch.clamp(ratio, 1 - self.clip_epsilon,
                                    1 + self.clip_epsilon) * advantages

                actor_loss = -torch.min(surr1, surr2).mean()
                critic_loss = F.mse_loss(values, returns)
                entropy_loss = -entropy.mean()

                loss = (actor_loss + 0.5 * critic_loss + 0.01 * entropy_loss) * w
                total_loss += loss

            # 更新
            self.optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)
            self.optimizer.step()

        # 更新policy_old
        self.policy_old.load_state_dict(self.policy.state_dict())

        self.scheduler.step()

    def task_learn(self, n_epochs=10):
        """
        任务特定学习（快速适应）
        使用较少的epoch数进行快速适应
        """
        if len(self.memory) < 2:
            return

        states = torch.from_numpy(np.array([x[0] for x in self.memory])).float()
        if states.dim() == 3:
            states = states.squeeze(1)
        actions = torch.from_numpy(np.array([x[1] for x in self.memory])).float()
        rewards = torch.FloatTensor([x[2] for x in self.memory])
        next_states = torch.from_numpy(np.array([x[3] for x in self.memory])).float()
        if next_states.dim() == 3:
            next_states = next_states.squeeze(1)
        dones = torch.FloatTensor([x[4] for x in self.memory])

        # 计算old_log_probs和GAE
        with torch.no_grad():
            old_log_probs, _, old_values = self.policy_old.evaluate_actions(states, actions)
            _, _, next_values = self.policy_old.evaluate_actions(next_states, actions)

            advantages = self.compute_gae(rewards, old_values.squeeze(),
                                          next_values.squeeze(), dones)
            returns = advantages + old_values
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # 少量epoch更新（快速适应）
        for epoch in range(n_epochs):
            new_log_probs, entropy, values = self.policy.evaluate_actions(states, actions)

            ratio = torch.exp(new_log_probs - old_log_probs)
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1 - self.clip_epsilon,
                                1 + self.clip_epsilon) * advantages

            actor_loss = -torch.min(surr1, surr2).mean()
            critic_loss = F.mse_loss(values, returns)

            loss = actor_loss + 0.5 * critic_loss

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

        # 更新policy_old
        self.policy_old.load_state_dict(self.policy.state_dict())

    def save(self, filename):
        """保存模型"""
        torch.save(self.policy.state_dict(), filename + "_policy")
        torch.save(self.optimizer.state_dict(), filename + "_optimizer")

    def load(self, filename):
        """加载模型"""
        self.policy.load_state_dict(torch.load(filename + "_policy"))
        self.policy_old.load_state_dict(torch.load(filename + "_policy"))
        self.optimizer.load_state_dict(torch.load(filename + "_optimizer"))


class Metagent_DDPG(object):
    def __init__(self, state_dim, action_dim, hidden, max_action, memory_capacity, gamma, lr_a, lr_c, var, batch_size):
        self.s_dim = state_dim  # 状态维度
        self.a_dim = action_dim  # 动作维度
        self.hidden = hidden  # 隐藏层
        self.lr_a = lr_a  # actor学习率
        self.lr_c = lr_c  # critic学习率
        self.memory_capacity = memory_capacity  # 记忆库大小
        self.memory = dict()  # 记忆库
        self.pointer = 0  # 记忆库存储数据指针
        self.gamma = gamma
        self.max_action = max_action
        self.var = var  # 探索噪声
        self.batch_size = batch_size  # 批处理大小

        # 创建对应的四个网络（DDPG：Actor, Actor_target, Critic, Critic_target）
        self.actor = Actor(state_dim, action_dim, hidden, max_action)
        self.actor_target = Actor(state_dim, action_dim, hidden, max_action)
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=self.lr_a)
        self.scheduler_actor = torch.optim.lr_scheduler.StepLR(
            self.actor_optimizer, step_size=args.step_size_actor, gamma=args.gamma_actor)

        self.critic = critic(state_dim, action_dim, hidden)  # DDPG只有单个Q网络
        self.critic_target = critic(state_dim, action_dim, hidden)
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=self.lr_c)
        self.scheduler_critic = torch.optim.lr_scheduler.StepLR(
            self.critic_optimizer, step_size=args.step_size_critic, gamma=args.gamma_critic)

    def store_transition(self, s, a, r, s_):
        """存储经验"""
        index = self.pointer % self.memory_capacity
        self.memory[index] = [s, a, r, s_]
        self.pointer += 1

    def choose_action(self, state):
        """选择动作（带探索噪声）"""
        state = torch.FloatTensor(state.reshape(1, -1))
        action = self.actor(state).cpu().data.numpy().flatten()
        # 添加高斯噪声进行探索
        action = action + np.random.normal(0, self.var, size=self.a_dim)
        return np.clip(action, -self.max_action, self.max_action)

    def learn(self):
        """智能体训练（DDPG算法）"""
        batch_size = min(len(self.memory), self.batch_size)
        if batch_size >= 2:
            # 抽样
            indices = np.random.choice(self.memory_capacity, size=batch_size)
            batch_trans = itemgetter(*indices)(self.memory)

            state = torch.from_numpy((np.array([x[0] for x in batch_trans]))).float().squeeze(1)
            action = torch.from_numpy((np.array([x[1] for x in batch_trans]))).float()
            reward = torch.FloatTensor([x[2] for x in batch_trans])
            next_state = torch.from_numpy((np.array([x[3] for x in batch_trans]))).float().squeeze(1)

            # 计算目标Q值（DDPG：不添加噪声）
            with torch.no_grad():
                next_action = self.actor_target(next_state)
                target_Q = self.critic_target(next_state, next_action)
                target_Q = reward.reshape(-1, 1) + (self.gamma * target_Q).detach()

            # 计算当前Q值
            current_Q = self.critic(state, action)

            # 计算Critic损失
            critic_loss = F.mse_loss(current_Q, target_Q)

            # 更新Critic
            self.critic_optimizer.zero_grad()
            critic_loss.backward()
            self.critic_optimizer.step()
            self.scheduler_critic.step()

            # 计算Actor损失（DDPG：每次都更新）
            actor_loss = -self.critic(state, self.actor(state)).mean()

            # 更新Actor
            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            self.actor_optimizer.step()
            self.scheduler_actor.step()

            # 软更新目标网络
            for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
                target_param.data.copy_(args.tau * param.data + (1 - args.tau) * target_param.data)

            for param, target_param in zip(self.actor.parameters(), self.actor_target.parameters()):
                target_param.data.copy_(args.tau * param.data + (1 - args.tau) * target_param.data)

    def meta_learn(self, meta_trajectory_list, weight=None):
        """元智能体训练（DDPG算法）"""
        critic_loss_sum, actor_loss_sum = 0, 0
        b_size = len(meta_trajectory_list)

        for task in range(len(meta_trajectory_list)):
            batch_trans = meta_trajectory_list[task]

            state = torch.from_numpy((np.array([x[0] for x in batch_trans]))).float().squeeze(1)
            action = torch.from_numpy((np.array([x[1] for x in batch_trans]))).float()
            reward = torch.FloatTensor([x[2] for x in batch_trans])
            next_state = torch.from_numpy((np.array([x[3] for x in batch_trans]))).float().squeeze(1)

            with torch.no_grad():
                # DDPG：不添加目标策略噪声
                next_action = self.actor_target(next_state)
                target_Q = self.critic_target(next_state, next_action)
                target_Q = reward.reshape(-1, 1) + (self.gamma * target_Q).detach()

            # 计算Critic的loss和
            current_Q = self.critic(state, action)
            critic_loss = F.mse_loss(current_Q, target_Q)

            if weight == None:
                critic_loss_sum += critic_loss / b_size
            else:
                critic_loss_sum += critic_loss * weight[task]

        # 更新Critic
        self.critic_optimizer.zero_grad()
        critic_loss_sum.backward()
        self.critic_optimizer.step()
        self.scheduler_critic.step()

        # DDPG：每次都更新Actor（不延迟）
        for task in range(len(meta_trajectory_list)):
            batch_trans = meta_trajectory_list[task]
            state = torch.from_numpy((np.array([x[0] for x in batch_trans]))).float().squeeze(1)

            # 计算Actor的loss和
            actor_loss = -self.critic(state, self.actor(state)).mean()

            if weight == None:
                actor_loss_sum += actor_loss / b_size
            else:
                actor_loss_sum += actor_loss * weight[task]

        # 更新Actor
        self.actor_optimizer.zero_grad()
        actor_loss_sum.backward()
        self.actor_optimizer.step()
        self.scheduler_actor.step()

        # 软更新目标网络
        for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
            target_param.data.copy_(args.tau * param.data + (1 - args.tau) * target_param.data)

        for param, target_param in zip(self.actor.parameters(), self.actor_target.parameters()):
            target_param.data.copy_(args.tau * param.data + (1 - args.tau) * target_param.data)

    def task_learn(self):
        """本地更新（DDPG算法）"""
        batch_size = min(len(self.memory), self.batch_size)
        # 抽样
        indices = np.random.choice(min(self.pointer, self.memory_capacity), size=batch_size)
        batch_trans = itemgetter(*indices)(self.memory)

        state = torch.from_numpy((np.array([x[0] for x in batch_trans]))).float().squeeze(1)
        action = torch.from_numpy((np.array([x[1] for x in batch_trans]))).float()
        reward = torch.FloatTensor([x[2] for x in batch_trans])
        next_state = torch.from_numpy((np.array([x[3] for x in batch_trans]))).float().squeeze(1)

        with torch.no_grad():
            next_action = self.actor_target(next_state)
            target_Q = self.critic_target(next_state, next_action)
            target_Q = reward.reshape(-1, 1) + (self.gamma * target_Q).detach()

        current_Q = self.critic(state, action)
        critic_loss = F.mse_loss(current_Q, target_Q)

        # 更新Critic
        self.critic_optimizer.zero_grad()
        critic_loss.backward(retain_graph=True)
        self.critic_optimizer.step()

        # 更新Actor
        actor_loss = -self.critic(state, self.actor(state)).mean()
        self.actor_optimizer.zero_grad()
        actor_loss.backward(retain_graph=True)
        self.actor_optimizer.step()

    def save(self, filename):
        """保存模型"""
        torch.save(self.critic.state_dict(), filename + "_critic")
        torch.save(self.actor.state_dict(), filename + "_actor")

    def load(self, filename):
        """加载模型"""
        self.critic.load_state_dict(torch.load(filename + "_critic"))
        self.actor.load_state_dict(torch.load(filename + "_actor"))


class Metagent_SAC(object):
    def __init__(self, state_dim, action_dim, hidden, max_action, memory_capacity, gamma,
                 lr_a, lr_c, batch_size, alpha=0.2, auto_entropy=False, target_entropy=None):
        self.s_dim = state_dim  # 状态维度
        self.a_dim = action_dim  # 动作维度
        self.hidden = hidden  # 隐藏层
        self.lr_a = lr_a  # actor学习率
        self.lr_c = lr_c  # critic学习率
        self.memory_capacity = memory_capacity  # 记忆库大小
        self.memory = dict()  # 记忆库
        self.pointer = 0  # 记忆库存储数据指针
        self.gamma = gamma
        self.max_action = max_action
        self.batch_size = batch_size
        self.auto_entropy = auto_entropy  # 是否自动调整温度参数

        # SAC使用高斯策略Actor
        self.actor = GaussianActor(state_dim, action_dim, hidden, max_action)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=self.lr_a)
        self.scheduler_actor = torch.optim.lr_scheduler.StepLR(
            self.actor_optimizer, step_size=args.step_size_actor, gamma=args.gamma_actor)

        # SAC使用双Q网络（和TD3一样）
        self.critic = Critic(state_dim, action_dim, hidden)  # 输出Q1, Q2
        self.critic_target = Critic(state_dim, action_dim, hidden)
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=self.lr_c)
        self.scheduler_critic = torch.optim.lr_scheduler.StepLR(
            self.critic_optimizer, step_size=args.step_size_critic, gamma=args.gamma_critic)

        # 温度参数alpha（控制探索-利用权衡）
        if auto_entropy:
            # 自动调整alpha
            self.target_entropy = target_entropy if target_entropy else -action_dim
            self.log_alpha = torch.zeros(1, requires_grad=True)
            self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=lr_a)
            self.alpha = self.log_alpha.exp()
        else:
            # 固定alpha
            self.alpha = alpha
            self.log_alpha = None

    def store_transition(self, s, a, r, s_):
        """存储经验"""
        index = self.pointer % self.memory_capacity
        self.memory[index] = [s, a, r, s_]
        self.pointer += 1

    def choose_action(self, state, deterministic=False):
        """选择动作"""
        state = torch.FloatTensor(state.reshape(1, -1))
        with torch.no_grad():
            if deterministic:
                _, _, action = self.actor.sample(state)  # 使用mean
            else:
                action, _, _ = self.actor.sample(state)  # 采样
        return action.cpu().numpy().flatten()

    def learn(self):
        """智能体训练（SAC算法）"""
        batch_size = min(len(self.memory), self.batch_size)
        if batch_size >= 2:
            # 抽样
            indices = np.random.choice(self.memory_capacity, size=batch_size)
            batch_trans = itemgetter(*indices)(self.memory)

            state = torch.from_numpy((np.array([x[0] for x in batch_trans]))).float().squeeze(1)
            action = torch.from_numpy((np.array([x[1] for x in batch_trans]))).float()
            reward = torch.FloatTensor([x[2] for x in batch_trans])
            next_state = torch.from_numpy((np.array([x[3] for x in batch_trans]))).float().squeeze(1)

            # ========== 更新Critic ==========
            with torch.no_grad():
                # 采样下一个动作
                next_action, next_log_prob, _ = self.actor.sample(next_state)

                # 计算目标Q值（双Q网络取最小值）
                target_Q1, target_Q2 = self.critic_target(next_state, next_action)
                target_Q = torch.min(target_Q1, target_Q2)

                # SAC的关键：减去熵项
                if self.auto_entropy:
                    alpha = self.log_alpha.exp().detach()
                else:
                    alpha = self.alpha
                target_Q = reward.reshape(-1, 1) + self.gamma * (target_Q - alpha * next_log_prob)

            # 当前Q值
            current_Q1, current_Q2 = self.critic(state, action)

            # Critic损失
            critic_loss = F.mse_loss(current_Q1, target_Q) + F.mse_loss(current_Q2, target_Q)

            # 更新Critic
            self.critic_optimizer.zero_grad()
            critic_loss.backward()
            self.critic_optimizer.step()
            self.scheduler_critic.step()

            # ========== 更新Actor ==========
            # 重新采样动作（需要梯度）
            new_action, log_prob, _ = self.actor.sample(state)

            # 计算Q值
            Q1, Q2 = self.critic(state, new_action)
            Q = torch.min(Q1, Q2)

            # Actor损失（最大化 Q - alpha * log_prob）
            if self.auto_entropy:
                alpha = self.log_alpha.exp().detach()
            else:
                alpha = self.alpha
            actor_loss = (alpha * log_prob - Q).mean()

            # 更新Actor
            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            self.actor_optimizer.step()
            self.scheduler_actor.step()

            # ========== 更新温度参数alpha ==========
            if self.auto_entropy:
                alpha_loss = -(self.log_alpha.exp() * (log_prob + self.target_entropy).detach()).mean()

                self.alpha_optimizer.zero_grad()
                alpha_loss.backward()
                self.alpha_optimizer.step()

                self.alpha = self.log_alpha.exp()

            # 软更新目标网络
            for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
                target_param.data.copy_(args.tau * param.data + (1 - args.tau) * target_param.data)

    def meta_learn(self, meta_trajectory_list, weight=None):
        """元智能体训练（SAC算法）"""
        critic_loss_sum, actor_loss_sum, alpha_loss_sum = 0, 0, 0
        b_size = len(meta_trajectory_list)

        # ========== 更新Critic ==========
        for task in range(len(meta_trajectory_list)):
            batch_trans = meta_trajectory_list[task]

            state = torch.from_numpy((np.array([x[0] for x in batch_trans]))).float().squeeze(1)
            action = torch.from_numpy((np.array([x[1] for x in batch_trans]))).float()
            reward = torch.FloatTensor([x[2] for x in batch_trans])
            next_state = torch.from_numpy((np.array([x[3] for x in batch_trans]))).float().squeeze(1)

            with torch.no_grad():
                next_action, next_log_prob, _ = self.actor.sample(next_state)
                target_Q1, target_Q2 = self.critic_target(next_state, next_action)
                target_Q = torch.min(target_Q1, target_Q2)

                if self.auto_entropy:
                    alpha = self.log_alpha.exp().detach()
                else:
                    alpha = self.alpha
                target_Q = reward.reshape(-1, 1) + self.gamma * (target_Q - alpha * next_log_prob)

            current_Q1, current_Q2 = self.critic(state, action)
            critic_loss = F.mse_loss(current_Q1, target_Q) + F.mse_loss(current_Q2, target_Q)

            if weight == None:
                critic_loss_sum += critic_loss / b_size
            else:
                critic_loss_sum += critic_loss * weight[task]

        # 更新Critic
        self.critic_optimizer.zero_grad()
        critic_loss_sum.backward()
        self.critic_optimizer.step()
        self.scheduler_critic.step()

        # ========== 更新Actor ==========
        for task in range(len(meta_trajectory_list)):
            batch_trans = meta_trajectory_list[task]
            state = torch.from_numpy((np.array([x[0] for x in batch_trans]))).float().squeeze(1)

            new_action, log_prob, _ = self.actor.sample(state)
            Q1, Q2 = self.critic(state, new_action)
            Q = torch.min(Q1, Q2)

            if self.auto_entropy:
                alpha = self.log_alpha.exp().detach()
            else:
                alpha = self.alpha
            actor_loss = (alpha * log_prob - Q).mean()

            if weight == None:
                actor_loss_sum += actor_loss / b_size
            else:
                actor_loss_sum += actor_loss * weight[task]

        # 更新Actor
        self.actor_optimizer.zero_grad()
        actor_loss_sum.backward()
        self.actor_optimizer.step()
        self.scheduler_actor.step()

        # ========== 更新温度参数 ==========
        if self.auto_entropy:
            for task in range(len(meta_trajectory_list)):
                batch_trans = meta_trajectory_list[task]
                state = torch.from_numpy((np.array([x[0] for x in batch_trans]))).float().squeeze(1)

                with torch.no_grad():
                    _, log_prob, _ = self.actor.sample(state)

                alpha_loss = -(self.log_alpha.exp() * (log_prob + self.target_entropy).detach()).mean()

                if weight == None:
                    alpha_loss_sum += alpha_loss / b_size
                else:
                    alpha_loss_sum += alpha_loss * weight[task]

            self.alpha_optimizer.zero_grad()
            alpha_loss_sum.backward()
            self.alpha_optimizer.step()
            self.alpha = self.log_alpha.exp()

        # 软更新目标网络
        for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
            target_param.data.copy_(args.tau * param.data + (1 - args.tau) * target_param.data)

    def task_learn(self):
        """本地更新（SAC算法）"""
        batch_size = min(len(self.memory), self.batch_size)
        indices = np.random.choice(min(self.pointer, self.memory_capacity), size=batch_size)
        batch_trans = itemgetter(*indices)(self.memory)

        state = torch.from_numpy((np.array([x[0] for x in batch_trans]))).float().squeeze(1)
        action = torch.from_numpy((np.array([x[1] for x in batch_trans]))).float()
        reward = torch.FloatTensor([x[2] for x in batch_trans])
        next_state = torch.from_numpy((np.array([x[3] for x in batch_trans]))).float().squeeze(1)

        # 更新Critic
        with torch.no_grad():
            next_action, next_log_prob, _ = self.actor.sample(next_state)
            target_Q1, target_Q2 = self.critic_target(next_state, next_action)
            target_Q = torch.min(target_Q1, target_Q2)

            if self.auto_entropy:
                alpha = self.log_alpha.exp().detach()
            else:
                alpha = self.alpha
            target_Q = reward.reshape(-1, 1) + self.gamma * (target_Q - alpha * next_log_prob)

        current_Q1, current_Q2 = self.critic(state, action)
        critic_loss = F.mse_loss(current_Q1, target_Q) + F.mse_loss(current_Q2, target_Q)

        self.critic_optimizer.zero_grad()
        critic_loss.backward(retain_graph=True)
        self.critic_optimizer.step()

        # 更新Actor
        new_action, log_prob, _ = self.actor.sample(state)
        Q1, Q2 = self.critic(state, new_action)
        Q = torch.min(Q1, Q2)

        if self.auto_entropy:
            alpha = self.log_alpha.exp().detach()
        else:
            alpha = self.alpha
        actor_loss = (alpha * log_prob - Q).mean()

        self.actor_optimizer.zero_grad()
        actor_loss.backward(retain_graph=True)
        self.actor_optimizer.step()

    def save(self, filename):
        """保存模型"""
        torch.save(self.critic.state_dict(), filename + "_critic")
        torch.save(self.actor.state_dict(), filename + "_actor")
        if self.auto_entropy:
            torch.save(self.log_alpha, filename + "_alpha")

    def load(self, filename):
        """加载模型"""
        self.critic.load_state_dict(torch.load(filename + "_critic"))
        self.actor.load_state_dict(torch.load(filename + "_actor"))
        if self.auto_entropy:
            self.log_alpha = torch.load(filename + "_alpha")
            self.alpha = self.log_alpha.exp()


class advagent(object):
    def __init__(self, state_dim, action_dim, hidden, max_action, memory_capacity, gamma, lr_a, lr_c, var, batch_size, policy_freq,):
        self.s_dim = state_dim      # 状态维度
        self.a_dim = action_dim      # 动作维度
        self.hidden = hidden         # 隐藏层
        self.lr_a = lr_a             # 学习率
        self.lr_c = lr_c            #
        self.memory_capacity = memory_capacity      # 记忆库大小
        self.memory = dict()                        # 记忆库
        self.pointer = 0                            # 记忆库存储数据指针
        self.gamma = gamma
        self.max_action = max_action
        self.var = var
        self.batch_size = batch_size  # 批处理大小

        # 创建对应的四个网络
        self.actor = Actor(state_dim, action_dim, hidden, max_action)
        self.actor_target = Actor(state_dim, action_dim, hidden, max_action)
        self.actor_target.load_state_dict(self.actor.state_dict())    # 存储网络名字和对应参数
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=self.lr_a)  # actor 优化器
        self.scheduler_actor = torch.optim.lr_scheduler.StepLR(self.actor_optimizer, step_size=args.step_size_actor, gamma=args.gamma_actor)#500

        self.critic = Critic(state_dim, action_dim, hidden)
        self.critic_target = Critic(state_dim, action_dim, hidden)
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=self.lr_c)
        self.scheduler_critic = torch.optim.lr_scheduler.StepLR(self.critic_optimizer, step_size=args.step_size_critic, gamma=args.gamma_critic)#300


        self.policy_freq = policy_freq              # 策略网络延迟更新参数
        self.total_it = 0

    def store_transition(self, s, a, r, s_):
        # transition = np.hstack((s, a, [r], s_))
        # index = self.pointer % self.memory_capacity
        # self.memory[index, :] = transition
        index = self.pointer % self.memory_capacity
        self.memory[index] = [s, a, r, s_]
        self.pointer += 1

    def choose_action(self, state):
        state = torch.FloatTensor(state.reshape(1, -1))
        return self.actor(state).cpu().data.numpy().flatten()

    def process_car_action(self, state, action):
        action_to = action * sum(state)/100
        new_state = []
        for _ in range(len(state)):
            if state[_] + action_to[_] < 20:
                new_state.append(20)
            elif state[_] + action_to[_] > 160:
                new_state.append(160)
            else:
                new_state.append(state[_] + action_to[_])
        new_state = np.array(new_state)
        if sum(new_state) < 600:
            new_state = new_state * (600/sum(new_state))
        elif sum(new_state) > 1200:
            new_state = new_state * (1200/sum(new_state))
        return new_state

    def process_space_action(self, state, action):
        # action_to = action * 0.1
        action_to = action * 0.02
        new_state = []
        for _ in range(len(state)):
            if state[_] + action_to[_] < 0.02:
                new_state.append(0.02)
            elif state[_] + action_to[_] > 0.4:
                new_state.append(0.4)
            else:
                new_state.append(state[_] + action_to[_])
        new_state = np.array(new_state)
        new_state = new_state * (1/sum(new_state))
        return new_state

    def process_type_action(self, state, action):
        new_state = []
        new_state.append(np.clip((state[0] + action[0] * 0.1), 0.8, 1.5))
        new_state.append(np.clip((state[1] + action[1] * 0.05), 0, 2))
        new_state.append(np.clip((state[2] + action[2] * 0.1), 1.5, 3))
        new_state.append(np.clip((state[3] + action[3] * 0.1), 3.5, 5))
        new_state.append(np.clip((state[4] + action[4] * 0.1), 0.25, 0.75))
        new_state.append(np.clip((state[5] + action[5] * 0.1), 0.8, 1.5))
        new_state.append(np.clip((state[6] + action[6] * 0.1), 1.5, 3.5))
        new_state.append(np.clip((state[7] + action[7] * 0.1), 0.1, 0.4))
        return new_state





    def learn(self):
        """智能体训练"""
        self.total_it += 1
        batch_size = min(len(self.memory), self.batch_size)
        if batch_size >= 2:
            # 抽样
            indices = np.random.choice(self.memory_capacity, size = batch_size)
            # batch_trans = self.memory[indices, :]
            batch_trans = itemgetter(*indices)(self.memory)

            state = torch.torch.from_numpy((np.array([x[0] for x in batch_trans]))).float().squeeze(1)
            action = torch.from_numpy((np.array([x[1] for x in batch_trans]))).float()  # 该批次样本中的动作信息
            reward = torch.FloatTensor([x[2] for x in batch_trans])                     # 该批次样本中的奖励信息
            next_state = torch.torch.from_numpy((np.array([x[3] for x in batch_trans]))).float().squeeze(1)

            with torch.no_grad():
                noise = (torch.randn_like(action) * args.noise_sigma).clamp(-args.noise_c, args.noise_c)
                next_action = (self.actor_target(next_state) + noise).clamp(-self.max_action, self.max_action)
                # 计算Q值
                target_Q1, target_Q2 = self.critic_target(next_state, next_action)
                target_Q = torch.min(target_Q1, target_Q2)
                target_Q = reward.reshape(-1, 1) + (self.gamma * target_Q).detach()

            current_Q1, current_Q2 = self.critic(state, action)
            # 计算损失
            critic_loss = F.mse_loss(current_Q1, target_Q) + F.mse_loss(current_Q2, target_Q)

            # 更新critic
            self.critic_optimizer.zero_grad()
            critic_loss.backward()
            self.critic_optimizer.step()
            self.scheduler_critic.step()

            # 各时间更新
            if self.total_it % self.policy_freq == 0:
                # 计算actor损失
                actor_loss = -self.critic.Q1(state, self.actor(state)).mean()
                # 更新actor
                self.actor_optimizer.zero_grad()
                actor_loss.backward()
                self.actor_optimizer.step()

                # 软更新目标网络
                for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
                    target_param.data.copy_(args.tau * param.data + (1 - args.tau) * target_param.data)

                for param, target_param in zip(self.actor.parameters(), self.actor_target.parameters()):
                    target_param.data.copy_(args.tau * param.data + (1 - args.tau) * target_param.data)

                self.scheduler_actor.step()

    def save(self, filename):
        # 保存模型
        torch.save(self.critic.state_dict(), filename + "_critic")
        torch.save(self.actor.state_dict(), filename + "_actor")

    def load(self, filename):
        # 加载模型
        self.critic.load_state_dict(torch.load(filename + "_critic"))
        self.actor.load_state_dict(torch.load(filename + "_actor"))

class AdvCooAgent:
    def __init__(self, state_dims, action_dims, hidden, max_actions, memory_capacity, gamma, lr_a, lr_c, var,
                 batch_size, policy_freq):
        """
        state_dims: list，每个智能体的状态维度
        action_dims: list，每个智能体的动作维度
        max_actions: list，每个智能体的最大动作范围
        """
        self.num_agents = len(state_dims)  # 代理数量
        self.state_dims = state_dims
        self.action_dims = action_dims
        self.memory_capacity = memory_capacity
        self.memory = deque(maxlen=memory_capacity)
        self.gamma = gamma
        self.var = var
        self.batch_size = batch_size
        self.policy_freq = policy_freq
        self.total_it = 0
        self.pointer = 0

        # 初始化 Actor
        self.actors = [Actor(state_dims[i], action_dims[i], hidden, max_actions[i]) for i in range(self.num_agents)]
        self.actors_target = [Actor(state_dims[i], action_dims[i], hidden, max_actions[i]) for i in
                              range(self.num_agents)]
        self.actors_optimizer = [torch.optim.Adam(self.actors[i].parameters(), lr=lr_a) for i in range(self.num_agents)]

        for i in range(self.num_agents):
            self.actors_target[i].load_state_dict(self.actors[i].state_dict())

        # 初始化 Critic
        total_state_dim = sum(state_dims)  # 总状态维度
        total_action_dim = sum(action_dims)  # 总动作维度
        self.critic = Critic(total_state_dim, total_action_dim, hidden)
        self.critic_target = Critic(total_state_dim, total_action_dim, hidden)
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=lr_c)

    def store_transition(self, states, actions, rewards, next_states):
        """ 存储所有智能体的经验 (变长数据用列表) """
        self.memory.append((states, actions, rewards, next_states))
        self.pointer += 1

    def choose_action(self, state, agent_index):
        """ 选择动作 """
        state = torch.FloatTensor(state.reshape(1, -1))
        return self.actors[agent_index](state).cpu().data.numpy().flatten()

    def process_car_action(self, state, action):
        action_to = action * sum(state)/100
        new_state = []
        for _ in range(len(state)):
            if state[_] + action_to[_] < 20:
                new_state.append(20)
            elif state[_] + action_to[_] > 160:
                new_state.append(160)
            else:
                new_state.append(state[_] + action_to[_])
        new_state = np.array(new_state)
        if sum(new_state) < 800:
            new_state = new_state * (800/sum(new_state))
        elif sum(new_state) > 1200:
            new_state = new_state * (1200/sum(new_state))
        return new_state


    def process_type_action(self, state, action):
        new_state = []
        new_state.append(np.clip((state[0] + action[0] * 0.1), 0.8, 1.5))
        new_state.append(np.clip((state[1] + action[1] * 0.05), 0, 2))
        new_state.append(np.clip((state[2] + action[2] * 0.1), 1.5, 3))
        new_state.append(np.clip((state[3] + action[3] * 0.1), 3.5, 5))
        new_state.append(np.clip((state[4] + action[4] * 0.1), 0.25, 0.75))
        new_state.append(np.clip((state[5] + action[5] * 0.1), 0.8, 1.5))
        new_state.append(np.clip((state[6] + action[6] * 0.1), 1.5, 3.5))
        new_state.append(np.clip((state[7] + action[7] * 0.1), 0.1, 0.4))
        return new_state

    def learn(self):
        """ 训练智能体 """
        if len(self.memory) < self.batch_size:
            return

        self.total_it += 1
        batch = itemgetter(*np.random.choice(len(self.memory), size=self.batch_size, replace=False))(self.memory)

        states = [torch.FloatTensor(np.array([x[0][i] for x in batch])) for i in range(self.num_agents)]
        actions = [torch.FloatTensor(np.array([x[1][i] for x in batch])) for i in range(self.num_agents)]
        rewards = [torch.FloatTensor(np.array([x[2][i] for x in batch])) for i in range(self.num_agents)]
        next_states = [torch.FloatTensor(np.array([x[3][i] for x in batch])) for i in range(self.num_agents)]

        with torch.no_grad():
            next_actions = []
            for i in range(self.num_agents):
                noise = (torch.randn_like(actions[i]) * args.noise_sigma).clamp(-args.noise_c, args.noise_c)
                next_action = (self.actors_target[i](next_states[i]) + noise).clamp(-1, 1)
                next_actions.append(next_action)

            # 组合所有智能体的状态和动作
            next_states_combined = torch.cat(next_states, dim=1)
            next_actions_combined = torch.cat(next_actions, dim=1)

            target_Q1, target_Q2 = self.critic_target(next_states_combined, next_actions_combined)
            target_Q = torch.min(target_Q1, target_Q2)
            target_Q = sum(rewards) + self.gamma * target_Q

        states_combined = torch.cat(states, dim=1)
        actions_combined = torch.cat(actions, dim=1)
        current_Q1, current_Q2 = self.critic(states_combined, actions_combined)

        critic_loss = F.mse_loss(current_Q1, target_Q) + F.mse_loss(current_Q2, target_Q)
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        if self.total_it % self.policy_freq == 0:
            for i in range(self.num_agents):
                actor_loss = -self.critic.Q1(states_combined, actions_combined).mean()
                self.actors_optimizer[i].zero_grad()
                actor_loss.backward()
                self.actors_optimizer[i].step()

                for param, target_param in zip(self.actors[i].parameters(), self.actors_target[i].parameters()):
                    target_param.data.copy_(args.tau * param.data + (1 - args.tau) * target_param.data)

            for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
                target_param.data.copy_(args.tau * param.data + (1 - args.tau) * target_param.data)

    def save(self, filename):
        for i in range(self.num_agents):
            torch.save(self.actors[i].state_dict(), f"{filename}_actor_{i}")
        torch.save(self.critic.state_dict(), f"{filename}_critic")

    def load(self, filename):
        for i in range(self.num_agents):
            self.actors[i].load_state_dict(torch.load(f"{filename}_actor_{i}"))
        self.critic.load_state_dict(torch.load(f"{filename}_critic"))





if __name__ == '__main__':
    # agent = Metagent(state_dim=args.state_dim, action_dim=args.action_dim, hidden=args.hidden, batch_size=args.batch_size, max_action=args.max_action,
    #                  gamma=args.reward_gamma, lr_a=args.lr_actor, lr_c=args.lr_critic, memory_capacity=args.memory_capacity, policy_freq=args.policy_freq, var=args.var)
    # state = np.random.rand(4)
    # print(agent.choose_action(state))
    agent = AdvCooAgent(state_dims=[12,8], action_dims=[12,8], hidden=args.hidden, max_actions=[1,1],memory_capacity=args.memory_capacity, gamma=args.reward_gamma, lr_a=args.lr_actor, lr_c=args.lr_critic, var=args.var, batch_size=args.batch_size, policy_freq=args.policy_freq)

    for _ in range(2000):
        state_agent1 = np.random.randn(12)
        state_agent2 = np.random.randn(8)
        action_agent1 = agent.choose_action(state_agent1,0)
        action_agent2 = agent.choose_action(state_agent2,1)
        # action_agent1 = np.random.randn(12)
        # action_agent2 = np.random.randn(8)
        reward_agent1 = np.random.randn()
        reward_agent2 = np.random.randn()
        next_state_agent1 = np.random.randn(12)
        next_state_agent2 = np.random.randn(8)

        # 存储格式
        states = [state_agent1, state_agent2]  # 列表，每个元素是一个智能体的 state
        actions = [action_agent1, action_agent2]  # 列表，每个元素是一个智能体的 action
        rewards = [reward_agent1, reward_agent2]  # 列表，每个元素是一个智能体的 reward
        next_states = [next_state_agent1, next_state_agent2]  # 列表，每个元素是一个智能体的 next_state

        # 存入经验池
        agent.store_transition(states, actions, rewards, next_states)

        if agent.pointer > agent.memory_capacity:
            agent.var *= 0.995
            agent.var = max(0.01, agent.var)
            agent.learn()
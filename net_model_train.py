import pandas as pd
import torch
import os
import ast
import json
import numpy as np
# 假设你有 N 个样本
from torch import nn
# 创建数据集和数据加载器
from torch.utils.data import TensorDataset, DataLoader
def mkdir(dir_path):
    if not os.path.exists(dir_path):
        os.makedirs(dir_path)

class net_model(nn.Module):
    def __init__(self):
        super(net_model, self).__init__()
        self.fc1 = nn.Linear(12, 128)  # 输入层：12 -> 64
        self.fc2 = nn.Linear(128, 64)  # 隐藏层：64 -> 32
        self.fc3 = nn.Linear(64, 10)    # 输出层：32 -> 6
        self.relu = nn.ReLU()          # 激活函数

    def forward(self, x):
        x = self.relu(self.fc1(x))    # 第一层 + 激活函数
        x = self.relu(self.fc2(x))    # 第二层 + 激活函数
        x = self.fc3(x)               # 输出层（无激活函数）
        return x

def train(exp_cfg):

    experiment_name = exp_cfg['experiment_name']
    mkdir('log/' + experiment_name)
    mkdir('model/' + experiment_name)
    tf_log_path = 'log/'
    model_dir = 'model/' + experiment_name + '/'

    data = {
        'train_mode':'net_model_train',
    }
    with open(tf_log_path + experiment_name + "/config.txt", "w") as file:
        json.dump(data, file)
    # 初始化模型
    model = net_model()

    file_path = exp_cfg['data_dir']
    df = pd.read_excel(file_path, sheet_name='Sheet1')  # 读取指定工作表

    X = []
    y = []
    y_in = []

    for index, row in df.iterrows():
        y_in.append(row[2])
        if (index+1) % 6 == 0:
            x_in  = ast.literal_eval(row[0])
            for _ in range(4):
                y_in.append(y_in[_] + 3.5)
            X.append(x_in)
            y.append(y_in)
            y_in = []

    # X = np.array(X)
    # y = np.array(y)

    # 将数据转换为 PyTorch 张量
    X_tensor = torch.tensor(X, dtype=torch.float32)
    y_tensor = torch.tensor(y, dtype=torch.float32)


    dataset = TensorDataset(X_tensor, y_tensor)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True)

    criterion = nn.MSELoss()  # 均方误差损失
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)  # Adam 优化器

    num_epochs = 5000  # 训练轮数

    for epoch in range(num_epochs):
        for batch_X, batch_y in dataloader:
            # 前向传播
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)

            # 反向传播和优化
            optimizer.zero_grad()  # 清空梯度
            loss.backward()        # 反向传播
            optimizer.step()      # 更新权重

        # 打印每轮的损失
        if (epoch + 1) % 500 == 0:
            print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.4f}')
            torch.save(model.state_dict(), model_dir + 'model' + str(epoch+1) + '.pth')


def test(exp_cfg):
    model = net_model()
    new_data = np.random.rand(1, 12)  # 1 个新样本
    new_data_tensor = torch.tensor(new_data, dtype=torch.float32)
    model.load_state_dict(torch.load('model.pth'))
    # 预测
    with torch.no_grad():
        prediction = model(new_data_tensor)
        print(f'Prediction: {prediction.numpy()}')


if __name__ == "__main__":
    # exp_cfg = {
    #     'experiment_name':'net_mode_train',
    #     'data_dir':'log/net_data/output.xlsx'
    # }
    # train(exp_cfg)
    #
    model = net_model()
    new_data = np.array([160, 160, 160, 160, 20, 20, 20, 20, 160, 20, 20, 160])  # 1 个新样本
    new_data_tensor = torch.tensor(new_data, dtype=torch.float32)
    model.load_state_dict(torch.load('model/net_mode_train/model5000.pth'))
    # 预测
    with torch.no_grad():
        prediction = -model(new_data_tensor)
        probs = torch.nn.functional.softmax(prediction, dim=0)  # 计算 Softmax
        index = torch.multinomial(probs, 1).item()  # 按概率采样索引
        print(f'Prediction: {prediction.numpy()}')

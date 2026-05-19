# DR_Meta (Upload Version)

## 1. 项目说明

本项目用于交通信号控制场景下的鲁棒/对抗式元强化学习实验，包含：




```text
DR_Meta_V2_upload/
├── adv_train.py                  # 对抗训练脚本
├── adv_train_matd3.py            # MATD3 对抗训练脚本
├── meta_train_multi.py           # 元训练主脚本（多任务）
├── meta_test.py                  # 元测试脚本
├── agent.py                      # 智能体定义
├── enviroment.py                 # SUMO 环境封装
├── env_config.py                 # 环境配置
├── config.py                     # 参数配置（argparse）
├── randomflow.py                 # 车流生成
├── util.py                       # 工具函数
├── net_model_train.py            # 网络模型相关训练逻辑
├── data/                         # 训练/测试数据
└── sumo_env/                     # SUMO 路网与配置文件
```

## 2. 运行环境

建议环境：

- Python 3.8+
- PyTorch
- NumPy
- Pandas
- SUMO（含 `traci`、`sumolib` Python 接口）
- TensorBoard（可选，用于日志可视化）

安装示例（按需调整）：

```bash
pip install torch numpy pandas tensorboard
```

并确保 SUMO 安装可用，且 Python 可导入 `traci` 与 `sumolib`。

## 3. 快速开始

在项目根目录运行：

```bash
cd DR_Meta_V2_upload
```

元训练（默认参数）：

```bash
python meta_train_multi.py
```

对抗训练：

```bash
python adv_train.py
```

测试：

```bash
python meta_test.py
```

参数通过 `config.py` 中的 argparse 管理，也可在命令行覆盖，例如：

```bash
python meta_train_multi.py --seed 42 --task_num 4 --episode_meta_learn 2000
```

## 4. 数据与模型说明

- 已保留：`data/`、`sumo_env/`、核心源码
- 已移除：`model/`（训练权重）、`log/`（实验日志与结果）、`results.xlsx`、缓存目录

因此直接运行测试脚本时，如依赖已训练模型路径，请先自行训练或提供对应模型文件。




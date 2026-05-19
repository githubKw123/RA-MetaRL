from tensorboard.backend.event_processing import event_accumulator
import pandas as pd
import glob


base_path = 'log/r_com_e/'
data_list = {'waiting time':[],
             'halting count':[],
             'time loss':[],
             'average speed':[]
             }
# 加载事件文件
for i in range(1, 21):

    exp_dir = f'{base_path}{i}/'
    event_files = glob.glob(f'{exp_dir}events.out.tfevents.*')

    event_file = event_files[0]  # 取第一个文件

    ea = event_accumulator.EventAccumulator(event_file)
    ea.Reload()


    tags = ['waiting time', 'halting count', 'time loss','average speed']
    for tag in tags:
        events = ea.Scalars(tag)
        df = pd.DataFrame([(e.step, e.value) for e in events],
                          columns=['step', 'value'])
        p_list = []
        if tag == 'average speed':
            data_list[tag].append(df['value'].max())
        else:
            data_list[tag].append(df['value'].min())
        # for i in range(20):
        #     p_list.append(df['value'].iloc[30+i])
        # data_list[tag].append(sum(p_list)/len(p_list))

df = pd.DataFrame(data_list)
df.index = [f'Exp_{i+1}' for i in range(len(df))]
df.index.name = 'Experiment'

# 保存为Excel
df.to_excel('results.xlsx', sheet_name='Results')
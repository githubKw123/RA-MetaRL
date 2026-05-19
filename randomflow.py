import random

import numpy as np


def random_flow(car_list, truck_ratio, bike_ratio, space_list, rou_path, net_mode):
    '''
    随机生成车流函数,输入建模参数，输出
    car_list为12元列表存储每300秒车辆数，truck_ratio表示对应大型车的数量，bike_ratio表示对应非机动车的数量
    space_list表示空间不均的设置，表示每种定向车流的占比
    '''
    if int(net_mode) > 20:
        # 时间间隔
        begin = 0
        end = 300
        flow_id = 0

        with open(rou_path, 'w') as file:
            file.write('<routes xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" '
                       'xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/routes_file.xsd">\n')
            for t in range(len(car_list)):


                for i in range(len(space_list)):
                    for j in range(len(space_list[i])):
                        num = int(car_list[i] * space_list[i][j])
                        if j != i:
                            if num != 0:
                                line = f'\t<flow id="{flow_id}" begin="{begin}" end="{end}" ' \
                                       f'probability="{num / 300}" ' \
                                       f'type="car" from="-E{i}" ' \
                                       f'to="E{j}" departLane="best" departSpeed="max"/>\n'
                                file.write(line)
                                flow_id += 1
                begin += 300
                end += 300
            file.write('</routes>')

    else:
        assert len(car_list) == 12, "car_list dim error"
        assert len(space_list) == 12, "space_list dim error"
        # 可能出现的车流特点
        if len(space_list) == 12:
            taz_list = [(1, 2), (2, 1), (1, 3), (3, 1), (1, 4), (4, 1), (2, 3), (3, 2), (2, 4), (4, 2), (3, 4), (4, 3)]
        else:
            taz_list = [(1, 3), (3, 1), (1, 4), (4, 1), (3, 4), (4, 3)]
        # 时间间隔
        begin = 0
        end = 300
        flow_id = 0

        with open(rou_path, 'w') as file:
            file.write('<routes xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" '
                       'xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/routes_file.xsd">\n')
            for i in range(len(car_list)):
                # Todo 这里可以加一个space_list变化的函数，避免每一个时段的空间分布是一致的
                for j in range(len(space_list)):
                    num = int(car_list[i] * space_list[j])
                    truck_num = int(num * truck_ratio)
                    bike_num = int(num * bike_ratio)
                    if num != 0:
                        line = f'\t<flow id="{flow_id}" begin="{begin}" end="{end}" ' \
                               f'probability="{num / 300}" ' \
                               f'type="car" fromTaz="{taz_list[j][0]}" ' \
                               f'toTaz="{taz_list[j][1]}" departLane="best" departSpeed="max"/>\n'
                        file.write(line)
                        flow_id += 1
                    if truck_num != 0:
                        line = f'\t<flow id="{flow_id}" begin="{begin}" end="{end}" ' \
                               f'probability="{truck_num / 300}" ' \
                               f'type="truck" fromTaz="{taz_list[j][0]}" ' \
                               f'toTaz="{taz_list[j][1]}" departLane="best" departSpeed="max"/>\n'
                        file.write(line)
                        flow_id += 1
                    if bike_num != 0:
                        line = f'\t<flow id="{flow_id}" begin="{begin}" end="{end}" ' \
                               f'probability="{bike_num / 300}" ' \
                               f'type="bicycle" fromTaz="{taz_list[j][0]}" ' \
                               f'toTaz="{taz_list[j][1]}" departLane="best" departSpeed="max"/>\n'
                        file.write(line)
                        flow_id += 1
                begin += 300
                end += 300
            file.write('</routes>')

def vehicle_type(type, type_path):
    '''输入车辆属性，输出车辆属性文件'''
    with open(type_path, 'w') as file:
        file.write('<routes xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" '
                   'xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/routes_file.xsd">\n')
        file.write('\t<vType id="truck" vClass="truck" speedFactor="normc(1,0.1,0.2,1.3)"/>\n')
        file.write('\t<vType id="bicycle" vClass="bicycle" speedDev="0.1" color="orange"/>\n')

        file.write('\t<vTypeDistribution id="car">\n')
        for i in range(100):
            modeltype = np.random.randint(2)
            speedfactor = np.clip(np.random.normal(type[0], 0.1), 0.8, 1.6)
            speeddev = np.clip(np.random.normal(type[1], 0.05), 0, 0.25)
            accel = np.clip(np.random.normal(type[2], 0.2), 1.5, 3.5)
            decel = np.clip(np.random.normal(type[3], 0.2), 3.5, 5)

            sigma = np.clip(np.random.normal(type[4], 0.1),0.25,0.75)
            tau = np.clip(np.random.normal(type[5], 0.1), 0.8, 1.5)
            mingap = np.clip(np.random.normal(type[6], 0.1), 1.5, 3.5)
            impatience = np.clip(np.random.normal(type[7], 0.1), 0.1, 0.5)

            length = np.random.normal(5.0, 0.64)
            line = f'\t\t<vType id="{"passenger_dist" + str(i)}" sigma="{sigma}" length="{length}" ' \
                               f'accel="{accel}" decel="{decel}" minGap="{mingap}" ' \
                   f'speedFactor="{speedfactor}" speedDev="{speeddev}" tau="{tau}" impatience="{impatience}" ' \
                   f'vClass="passenger" carFollowModel="Krauss"/>\n'
            file.write(line)
        file.write('\t</vTypeDistribution>\n')
        file.write('</routes>')

def generate_flow_list(num_dicts=10, st_car_list=None, st_space_list=None, st_type_list=None, st_car_total=None, st_net_mode=None):
    '''生成num_dicts组建模属性'''
    result = []
    for _ in range(num_dicts):
        # Generate car_list with 12 integers, total around 500-1200
        if st_car_list == None:    # 生成时间分布不均的方式
            if st_car_total == None:
                car_total = random.randint(500, 900)
            else:
                car_total = random.randint(st_car_total-200, st_car_total+200)
            car_list = [random.randint(0, car_total // 12) for _ in range(11)]
            remaining = car_total - sum(car_list)
            car_list = [x + remaining // 12 for x in car_list]
            car_list.append(car_total - sum(car_list))

            # car_total = random.randint(500, 1200)
            # car_list = [random.randint(0, car_total // 12) for _ in range(11)]
            # remaining = car_total - sum(car_list)
            # car_list = [x + remaining // 12 for x in car_list]
            # car_list[-1] += remaining % 12
        else:
            car_list = st_car_list

        # Generate space_list with 12 floats, total = 1
        if st_space_list == None:
            space_list = [random.uniform(0, 1) for _ in range(12)]
            space_total = sum(space_list)
            space_list = [x / space_total for x in space_list]
        else:
            space_list = st_space_list

        if st_type_list == None:
            a = random.uniform(2,3)
            d = 1.7*a
            type_list = [round(random.uniform(0.9, 1.2), 2), round(random.uniform(0, 0.1), 2), round(a, 2), round(d, 2), round(random.uniform(0.4, 0.6), 2),  round(random.uniform(1, 1.2), 2), round(random.uniform(1.5, 3.5), 2), round(random.uniform(0.1, 0.4), 2)]
        else:
            type_list = st_type_list
        if st_net_mode == None:
            random_number = random.randint(4, 13)
        else:
            random_number = st_net_mode
        # Append dictionary to result
        result.append({"car_list": car_list, "space_list": space_list, "type_list": type_list, "net_mode":str(random_number)})
    return result

if __name__ == '__main__':
    # car_list = [22,44,68,96,96,124,124,96,96,68,44,22]
    # space_list = [0,0.1,0.15,0.05,0,0,0.3,0.05,0.05,0.2,0.1,0]
    #
    # rou_path = "test1.rou.xml"
    # random_flow(car_list=car_list,space_list=space_list,rou_path=rou_path,truck_ratio=0.1,bike_ratio=0.4)
    #
    type = [1.2, 0.1, 2.5, 4, 0.5, 1, 2.5, 0.2]
    type_path = "sumo_env/type.rou.xml"
    vehicle_type(type,type_path)
    for i in range(10):
        reuslt = generate_flow_list(num_dicts=5)






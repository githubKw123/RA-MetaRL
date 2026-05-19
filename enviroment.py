import random
import json
import numpy as np
import traci
import os

from sumolib import checkBinary
from randomflow import random_flow, vehicle_type
from env_config import env_configs
from config import parse_arguments
args = parse_arguments()

def json_read(filename: str):
    with open(filename, 'r', encoding='utf8') as f:
        json_data = json.load(f)
    return json_data


MIN_CYCLE = 60
min_num = 0.0000001
weather_dict = {"sunny": [0.5,2.5,4,2.5],
                "rain": [0.48,2.3,3.8,2.89],
                "fog":[0.5,2.4,4,4.2],
                "snow":[0.45,2.1,3.2,3.5]}
net_dict = {'0':'intersection_3_2_2_2.net.xml','1':'intersection_3_3_2_2.net.xml',
            '2':'intersection_3_3_3_2.net.xml','3':'intersection_3_3_3_3.net.xml',
            '4':'intersection_4_2_2_2_2.net.xml','5':'intersection_4_3_2_2_2.net.xml',
            '6':'intersection_4_3_2_2_3.net.xml','7':'intersection_4_3_2_3_2.net.xml',
            '8':'intersection_4_3_3_3_2.net.xml','9':'intersection_4_3_3_3_3.net.xml',
            '10':'intersection_4_4_3_3_3.net.xml','11':'intersection_4_4_3_3_4.net.xml',
            '12':'intersection_4_4_4_3_3.net.xml','13':'intersection_4_4_4_4_4.net.xml',
            '22':'net_2_2.xml'
            }

class Environment:
    def __init__(self,config,net_mode):

        self.single_flag = True
        self.mode = config['mode']
        self.reward = config['reward']
        self.mintime = config['min_green']
        self.maxtime = config['max_green']
        self.yellow = config['yellow']
        self.red = config['red']
        self.net_mode = net_mode
        self.car_list = config['car_list']
        if int(self.net_mode)<=3:
            self.space_list = config['space_list_3']
            self.taz_path = 'tazt.xml'
        else:
            self.space_list = config['space_list']
            self.taz_path = 'taz.xml'
        self.weather = config['weather']
        self.bike_ratio = config['bike_ratio']
        self.truck_ratio = config['truck_ratio']
        self.rou_path = config['rou_path']
        self.type_path = config['type_path']
        self.sumocfg_path = config['sumocfg_path']
        self.target_intersection = config['intersection']
        self.vehicle_list = []

        random_flow(car_list=self.car_list, bike_ratio=self.bike_ratio, truck_ratio=self.truck_ratio, space_list=self.space_list ,rou_path=self.rou_path,net_mode=self.net_mode)


    def get_light_id(self):
        """获取路网中所有要控制的信号灯路口的id, 三岔路口没有设置信号灯"""
        if self.single_flag:
            return ['intersection_0']

        if not traci.isLoaded():  # 用于给主函数提供路口列表（在加载agent时路口列表的获取必须在仿真开始前）
            self.start_env(turn_on_gui=False, n_file=1)
            light_id_list = traci.trafficlight.getIDList()
            self.end_env()
        else:  # 用于给别的函数提供路口列表
            light_id_list = traci.trafficlight.getIDList()


    def get_intersection_lanes(self,intersection):
        '''获得驶入车道和驶离车道'''

        ins = self.target_intersection if intersection == None else intersection

        connections = traci.trafficlight.getControlledLinks(ins)

        incoming_lanes = set()  # 存储流入车道
        outgoing_lanes = set()  # 存储流出车道

        for connection in connections:
            # connection 是 (incoming_lane, outgoing_lane, via_lane) 组成的元组
            incoming_lane = connection[0][0]  # 获取流入车道ID
            outgoing_lane = connection[0][1]  # 获取流出车道ID

            incoming_lanes.add(incoming_lane)
            outgoing_lanes.add(outgoing_lane)

        return incoming_lanes, outgoing_lanes


    def get_phase_lanes(self,intersection=None):
        """返回目标交叉口各相位对应的车道"""
        if intersection == None:
            if self.net_mode == '0':
                pl_dict = {0: ['road_4_0_1'], 3: ['road_3_0_0', 'road_1_0_1'],
                           6: ['road_3_0_0', 'road_3_0_1']}
            elif self.net_mode == '1':
                pl_dict = {0: ['road_4_0_1'], 3: ['road_3_0_0', 'road_1_0_1', 'road_1_0_2'],
                           6: ['road_3_0_0', 'road_3_0_1']}
            elif self.net_mode == '2':
                pl_dict = {0: ['road_4_0_1'], 3: ['road_3_0_0', 'road_3_0_1', 'road_1_0_1', 'road_1_0_2'],
                           6: ['road_3_0_0', 'road_3_0_1', 'road_3_0_2']}
            elif self.net_mode == '3':
                pl_dict = {0: ['road_4_0_1', 'road_4_0_2'], 3: ['road_3_0_0', 'road_3_0_1', 'road_1_0_1', 'road_1_0_2'],
                           6: ['road_3_0_0', 'road_3_0_1', 'road_3_0_2']}


            elif self.net_mode == '4':
                pl_dict = {0: ['road_2_0_0', 'road_4_0_0'], 3: ['road_2_0_1', 'road_4_0_1'],
                           6: ['road_1_0_0', 'road_3_0_0'], 9: ['road_1_0_1', 'road_3_0_1']}
            elif self.net_mode == '5':
                pl_dict = {0: ['road_2_0_0', 'road_4_0_0'], 3: ['road_2_0_1', 'road_4_0_1'],
                           6: ['road_1_0_1', 'road_3_0_0'], 9: ['road_1_0_2', 'road_3_0_1']}
            elif self.net_mode == '6':
                pl_dict = {0: ['road_2_0_1', 'road_4_0_0'], 3: ['road_2_0_2', 'road_4_0_1'],
                           6: ['road_1_0_1', 'road_3_0_0'], 9: ['road_1_0_2', 'road_3_0_1']}
            elif self.net_mode == '7':
                pl_dict = {0: ['road_2_0_1', 'road_4_0_1'], 3: ['road_2_0_2', 'road_4_0_2'],
                           6: ['road_1_0_0', 'road_3_0_0'], 9: ['road_1_0_1', 'road_3_0_1']}
            elif self.net_mode == '8':
                pl_dict = {0: ['road_2_0_1', 'road_4_0_1'], 3: ['road_2_0_2', 'road_4_0_2'],
                           6: ['road_1_0_1', 'road_3_0_0'], 9: ['road_1_0_2', 'road_3_0_1']}
            elif self.net_mode == '9':
                pl_dict = {0: ['road_2_0_1', 'road_4_0_1'], 3: ['road_2_0_2', 'road_4_0_2'],
                           6: ['road_1_0_1', 'road_3_0_1'], 9: ['road_1_0_2', 'road_3_0_2']}

            elif self.net_mode == '10':
                pl_dict = {0: ['road_2_0_1', 'road_2_0_2', 'road_4_0_1'], 3: ['road_2_0_3', 'road_4_0_2'],
                           6: ['road_1_0_1', 'road_3_0_1'], 9: ['road_1_0_2', 'road_3_0_2']}
            elif self.net_mode == '11':
                pl_dict = {0: ['road_2_0_1', 'road_4_0_1'], 3: ['road_2_0_2', 'road_4_0_2', 'road_4_0_3'],
                           6: ['road_1_0_1', 'road_1_0_2', 'road_3_0_1'], 9: ['road_1_0_3', 'road_3_0_2']}
            elif self.net_mode == '12':
                pl_dict = {0: ['road_2_0_1', 'road_2_0_2', 'road_4_0_1', 'road_4_0_2'], 3: ['road_2_0_3', 'road_4_0_3'],
                           6: ['road_1_0_1', 'road_3_0_1'], 9: ['road_1_0_2', 'road_3_0_2']}
            elif self.net_mode == '13':
                pl_dict = {0: ['road_2_0_1', 'road_2_0_2', 'road_4_0_1', 'road_4_0_2'], 3: ['road_2_0_3', 'road_4_0_3'],
                           6: ['road_1_0_1', 'road_1_0_2', 'road_3_0_1', 'road_3_0_2'], 9: ['road_1_0_3', 'road_3_0_3']}
            return pl_dict
        else:
            json_data = {'intersection_0' : {0: ["-E1_1", "-road_0_3_1",], 3: ["-E1_2", "-road_0_3_2"],
                           6: ["-E0_1", "-road_0_3_1",], 9: ["-E0_2", "-road_0_3_2"]},
                         'intersection_1': {0: ["-E2_1", "-road_1_2_1"], 3: ["-E2_2", "-road_1_2_2"],
                                            6: ["-E3_1", "road_0_1_1"], 9: ["-E3_2", "road_0_1_2"]},
                         'intersection_2': {0: ["road_1_2_1", "-E5_1"], 3: ["road_1_2_2", "-E5_2"],
                                            6: ["-E4_1", "-road_2_3_1"], 9: ["-E4_2", "-road_2_3_2"]},
                         'intersection_3': {0: ["road_0_3_1", "-E6_1"], 3: ["road_0_3_2", "-E6_2"],
                                            6: ["road_2_3_1", "-E7_1"], 9: ["road_2_3_2", "-E7_2"]}
                         }
            return json_data[intersection]



    def get_lanes(self):
        '''获得路口的所有道路'''
        pl_dict = self.get_phase_lanes()
        lane_list = [item for sublist in pl_dict.values() for item in sublist]
        return lane_list

    @staticmethod
    def cav_get_lane(cav_id):
        """获取cav所在车道名"""
        return traci.vehicle.getLaneID(cav_id)

    @staticmethod
    def lane_get_all_car(lane_id):
        """获取车道上所有车辆id"""
        return [_ for _ in traci.lane.getLastStepVehicleIDs(lane_id)]

    def lane_get_speed(self, lane_id):
        """获取车道平均速度"""
        return traci.lane.getLastStepMeanSpeed(lane_id)

    def get_agent_state(self,intersection):
        """获取智能体机动车道状态"""
        phase_lane = self.get_phase_lanes(intersection)
        state = []
        for p in phase_lane.keys():
            lane = phase_lane[p]
            state_l = 0
            for i in range(len(lane)):
                state_l += traci.lane.getLastStepHaltingNumber(lane[i])
            state.append(state_l)
        if len(state) < args.PHASE:
            state.append(0)
        return state


    def set_traffic_light(self, intersection, index, duration):
        """改变信号灯配时方案"""
        traci.trafficlight.setPhase(intersection, index)
        # traci.trafficlight.setPhaseDuration(intersection, duration)


    def get_light_press_reward(self, intersection):
        """获取路口的压力值奖励，这个是给不考虑右转车道的"""
        # w1, w2 = 1, 0
        lanes, relanes= self.get_intersection_lanes()
        def get_pressure(e):  # 获取edge入、出道的（备选：压力值）占用率
            r_e = e[1:] if e[0] == '-' else '-' + e
            cap = traci.lane.getLength(e + '_1') / 10  # edge没有getLength方法被迫为之; 车长5m 前后车距2.5m 故设置每车占用10m
            return traci.edge.getLastStepVehicleNumber(e) / cap, traci.edge.getLastStepVehicleNumber(r_e) / cap
        lanes = self.light_get_lane(intersection)  # 获取该信号灯所控制的道路编号
        edges = [traci.lane.getEdgeID(lane) for lane in lanes][::2]  # 获取信号灯控制的4个入口edge
        income_count, outcome_count, halt = 0, 0, 0
        for edge in edges:
            i, o = get_pressure(edge)
            income_count, outcome_count = income_count + i, outcome_count + o
        return outcome_count - income_count  # 奖励是让车尽量多地放行到下游去,且总排队数尽量少

    def get_agent_press_reward(self,intersection=None):
        '''获取所有道路压力奖励值，这个会考虑右转车道'''
        reward = 0
        incoming_lanes, outgoing_lanes = self.get_intersection_lanes(intersection)
        for i_l in incoming_lanes:
            pressure_neg = traci.lane.getLastStepHaltingNumber(i_l)
            reward -= pressure_neg * 2
        for o_l in outgoing_lanes:
            pressure_pos = traci.lane.getLastStepHaltingNumber(o_l)
            reward += pressure_pos
        return reward

    def get_agent_reward(self):
        '''获取奖励值，只考虑堵塞车辆'''
        reward = 0
        incoming_lanes, outgoing_lanes = self.get_intersection_lanes()
        for i_l in incoming_lanes:
            pressure_neg = traci.lane.getLastStepHaltingNumber(i_l)
            reward -= pressure_neg
        return reward

    def simstep(self):
        '''仿真器一个时间步'''
        traci.simulationStep()

    def process_action(self, action):
        """对动作进行处理"""
        action = (action + 1) / 2
        cycle = round(action[0] * (self.maxtime * 4 - self.mintime * 4) + self.mintime * 4)
        green_ratio = [round((action[i + 1]) / (sum(action[1:]) + 1e-8) * cycle) for i in range(len(action) - 1)]
        green_ratio[0] += sum(green_ratio) - cycle
        light_duration = [max(10, green_ratio[0]), self.yellow, self.red, max(10, green_ratio[1]), self.yellow, self.red,
                          max(10, green_ratio[2]), self.yellow, self.red, max(10, green_ratio[3]), self.yellow, self.red]


        # action = (action + 1) / 2
        # light_duration = [max(self.mintime, round(action[0]*self.maxtime)), self.yellow, self.red, max(self.mintime, round(action[1]*self.maxtime)), self.yellow, self.red,
        #                    max(self.mintime, round(action[2]*self.maxtime)), self.yellow, self.red, max(self.mintime, round(action[3]*self.maxtime)), self.yellow, self.red]

        return light_duration

    def step(self, action):
        time = 0
        if self.mode == 'switch':
            vehicle_num = 0
            index = action*3
            phase = traci.trafficlight.getPhase(self.light)
            if index != phase:
                for _ in range(3):
                    self.set_traffic_light(self.light, phase + 1, 3)
                    traci.simulationStep()
                    time += 1
                for _ in range(2):
                    self.set_traffic_light(self.light, phase + 2, 2)
                    traci.simulationStep()
                    time += 1
            for _ in range(self.mintime):
                self.set_traffic_light(self.light, index, self.mintime)
                traci.simulationStep()
                time += 1
                if self.reward == 'throughput':
                    lanes, relanes = self.get_intersection_lanes()
                    for relane in relanes:
                        vehicles = traci.lane.getLastStepVehicleIDs(relane)
                        for vehicle in vehicles:
                            if vehicle not in self.vehicle_list:
                                vehicle_num += 1
                                self.vehicle_list.append(vehicle)
        else:
            action = np.clip(action, -1, 1)
            time_strategy = self.process_action(action)
            time_index = sum(time_strategy)
            for _ in range(sum(time_strategy)):
                for i in range(len(time_strategy) + 1):
                    if sum(time_strategy) - time_index < sum(time_strategy[:i]):
                        index = i - 1
                        break
                self.set_traffic_light('OWL322', index, time_strategy[index])
                traci.simulationStep()
                time_index -= 1

        next_state = np.array(self.get_agent_state())
        if self.reward =='queue':
            reward = np.array(self.get_light_reward(self.light))
        else:
            reward = np.array(3600*(vehicle_num+min_num)/time)

        return next_state, reward

    def end(self):
        traci.close()

    def start_env(self, turn_on_gui, process_id=None):

        sumoBinary = checkBinary('sumo-gui') if turn_on_gui else checkBinary('sumo')
        if process_id != None:
            sumo_path = os.path.join("sumo_env", f"env{process_id}.sumocfg")
            rou_path = f"rou{process_id}.rou.xml"
            type_path = f"type{process_id}.rou.xml"
            f = open(sumo_path, 'r')
            new = [line for line in f]
            f.close()
            new[5] = '        <net-file value="' + net_dict[self.net_mode] + '"/>\n'
            new[6] = '        <route-files value="' + type_path + ', ' + rou_path + '"/>\n'
            new[7] = '        <additional-files value="' + self.taz_path + '"/>\n'
            f = open(sumo_path, 'w')
            for n in new:
                f.write(n)
            f.close()
            traci.start([sumoBinary, "-c", sumo_path])
            # traci.start([sumoBinary, "-c", sumo_path],port=10000+process_id)
        else:
            if int(self.net_mode) > 20:
                f = open(self.sumocfg_path, 'r')
                new = [line for line in f]
                f.close()
                new[5] = '        <net-file value="' + net_dict[self.net_mode] + '"/>\n'
                new[6] = '        <route-files value="' + self.type_path[9:] + ', ' + self.rou_path[9:] + '"/>\n'
                f = open(self.sumocfg_path, 'w')
                for n in new:
                    f.write(n)
                f.close()
                traci.start([sumoBinary, "-c", self.sumocfg_path])
            else:
                f = open(self.sumocfg_path, 'r')
                new = [line for line in f]
                f.close()
                new[5] = '        <net-file value="' + net_dict[self.net_mode] + '"/>\n'
                new[6] = '        <route-files value="' + self.type_path[9:] + ', ' + self.rou_path[9:] + '"/>\n'
                new[7] = '        <additional-files value="' + self.taz_path + '"/>\n'
                f = open(self.sumocfg_path, 'w')
                for n in new:
                    f.write(n)
                f.close()
                traci.start([sumoBinary, "-c", self.sumocfg_path])

    def get_performance(self,intersection = None):
        """获取路网总的等待时间、排队长度、碳排放、燃油消耗、平均速度作为评价指标"""
        w, h, e, f, v, t = 0, 0, 0, 0, [], 0
        lanes, _ = self.get_intersection_lanes(intersection)
        for lane in lanes:
            w += traci.lane.getWaitingTime(lane)
            h += traci.lane.getLastStepHaltingNumber(lane)
            e += (traci.lane.getCOEmission(lane) + traci.lane.getCO2Emission(lane))
            f += traci.lane.getFuelConsumption(lane)
            lane_v = self.lane_get_speed(lane)
            v.append(lane_v)
            car_in_ctrl_lane = [_ for _ in traci.lane.getLastStepVehicleIDs(lane)]
            t += sum([traci.vehicle.getTimeLoss(_) for _ in car_in_ctrl_lane]) / len(car_in_ctrl_lane) if len(
                        car_in_ctrl_lane) != 0 else 0
        v = sum(v) / len(v)
        return w, h, e / 1e6, f / 1e6, v, t  # e&f in kg/s


if __name__ == '__main__':
    env = Environment(env_configs,net_mode='9')
    env.start_env(turn_on_gui=False)

    for time in range(3600):
        print(env.get_agent_state())
        print(env.get_agent_reward())
        env.simstep()
    env.end()

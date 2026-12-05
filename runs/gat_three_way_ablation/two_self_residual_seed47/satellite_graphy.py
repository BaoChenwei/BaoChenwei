import numpy as ny
import networkx as nx
import os

class Network_input():

    def __init__(self, satellite_time):
        # 获取项目根目录
        main_dir = os.path.dirname(os.path.realpath(__file__))
        # 构建数据文件路径
        data_path = os.path.join(main_dir, 'AER_data', 'result' + str(satellite_time) + '.csv')
        self.matrix = ny.loadtxt(data_path, delimiter=",", skiprows=0)
    def graphy_generate(self):
        G = nx.Graph()
        for i in range(len(self.matrix)):
            for j in range(len(self.matrix)):
                if self.matrix[i][j] > 1:
                    G.add_edge(i, j)
        return G


# 读取数据
import numpy as ny
import networkx as nx
import matplotlib.pyplot as plt

class Network_input()
    def __int__(self):
        self.matrix = ny.loadtxt(open("AER_data/result"+"2"+".csv","rb"),delimiter=",",skiprows=0)

    def graphy_generate(self):
        G = nx.Graph()
        for i in range(len(self.matrix)):
            for j in range(len(self.matrix)):
                if self.matrix[i][j] > 1:
                    G.add_edge(i, j)

my_matrix = ny.loadtxt(open("AER_data/result1.csv","rb"),delimiter=",",skiprows=0)

print(my_matrix)
print(my_matrix.shape)
G = nx.Graph()
for i in range(len(my_matrix)):
    for j in range(len(my_matrix)):
        if my_matrix[i][j] > 1 :
            G.add_edge(i,j)

pos=nx.circular_layout(G)
nx.draw(G,pos,with_labels=True)
plt.show()

# network_1 = nx.barabasi_albert_graph(500, 4)
# pos=nx.circular_layout(network_1)
# nx.draw(network_1,pos,with_labels=True)
# plt.show()
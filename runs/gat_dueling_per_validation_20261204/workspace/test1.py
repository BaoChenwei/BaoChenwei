import satellite_graphy
import networkx as nx
import matplotlib.pyplot as plt
#
satellite_net = satellite_graphy.Network_input(1)
GG = satellite_net.graphy_generate()
#
# pos=nx.circular_layout(G)
nx.draw(GG,with_labels=True)
plt.show()

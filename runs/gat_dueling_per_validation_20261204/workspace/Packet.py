'''Class representing packet which stores the starting position, current position,
destination node, and time steps sent alive'''
class Packet(object):
    def __init__(self, startPos, endPos, curPos, index, weight, time = 0):
        self._startPos = startPos
        self._endPos = endPos
        self._curPos = curPos
        self._index = index
        self._weight = weight
        self._time = time
        # Each increment of the historical packet timer is charged at most once.
        # Regenerated packets are new objects and start a new settlement period.
        self._reward_time_checkpoint = time
    def get_startPos(self):
        return self._startPos

    def get_endPos(self):
        return self._endPos

    def get_curPos(self):
        return self._curPos
        
    def get_index(self):
        return self._index

    def get_weight(self):
        return self._weight
        
    def get_time(self):
        return self._time 
        
    def set_startPos(self, startNode):
        self._startPos = startNode

    def set_endPos(self, endNode):
        self._endPos = endNode

    def set_curPos(self, curNode):
        self._curPos = curNode
    
    def set_index(self, index):
        self._index = index

    def set_weight(self, weight):
        self._weight = weight
        
    def set_time(self, time):
        self._time = time 

    def settle_reward_time_delta(self):
        """Consume time added since the preceding reward-bearing forwarding.

        This uses the simulator's existing packet._time accounting, not physical
        milliseconds. Rejected attempts do not consume the pending time.
        """
        delta = self._time - self._reward_time_checkpoint
        if delta < 0:
            raise ValueError('Packet time cannot decrease within a packet lifetime')
        self._reward_time_checkpoint = self._time
        return delta

'''Class which stores all the packets in the network'''
class Packets(object):
    def __init__(self, packetList):
        self.packetList = packetList
        self.num_Packets = len(packetList)

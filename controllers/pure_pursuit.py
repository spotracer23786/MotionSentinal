import math

class PurePursuit:
    def __init__(self, lookahead=90, wheelbase=52):
        self.lookahead,self.wheelbase = lookahead,wheelbase

    def compute(self, vehicle, path):
        target = path[-1]
        for point in path:
            if math.hypot(point[0]-vehicle.x,point[1]-vehicle.y) >= self.lookahead:
                target = point
                break
        dx,dy = target[0]-vehicle.x,target[1]-vehicle.y
        alpha = (math.atan2(dy,dx)-vehicle.heading+math.pi)%(2*math.pi)-math.pi
        distance = max(1.0,math.hypot(dx,dy))
        delta = math.atan2(2*self.wheelbase*math.sin(alpha),distance)
        return max(-0.48,min(0.48,delta))

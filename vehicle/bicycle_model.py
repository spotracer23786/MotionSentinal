import math
import pygame

class BicycleModel:
    def __init__(self, x, y, heading, speed=0.0, wheelbase=52.0):
        self.x, self.y, self.heading = float(x), float(y), float(heading)
        self.speed, self.wheelbase = float(speed), float(wheelbase)
        self.steering = 0.0
        self.length, self.width = 66, 34

    def reset(self, x, y, heading):
        self.x, self.y, self.heading = float(x), float(y), float(heading)
        self.speed, self.steering = 0.0, 0.0

    def update(self, acceleration, steering, dt, bounds):
        self.steering = max(-0.48, min(0.48, steering))
        self.speed = max(0.0, min(210.0, self.speed + acceleration*dt))
        beta = math.atan(0.5*math.tan(self.steering))
        self.x += self.speed*math.cos(self.heading+beta)*dt
        self.y += self.speed*math.sin(self.heading+beta)*dt
        self.heading += (self.speed/self.wheelbase)*math.tan(self.steering)*dt
        left, right, top, bottom = bounds
        self.x = max(left+25, min(right-25, self.x))
        self.y = max(top+25, min(bottom-25, self.y))

    def draw(self, screen):
        surf = pygame.Surface((self.length,self.width), pygame.SRCALPHA)
        pygame.draw.rect(surf,(60,170,245),(4,3,self.length-8,self.width-6),border_radius=8)
        pygame.draw.rect(surf,(185,225,250),(self.length*.48,7,18,self.width-14),border_radius=4)
        rot = pygame.transform.rotate(surf,-math.degrees(self.heading))
        screen.blit(rot,rot.get_rect(center=(self.x,self.y)))

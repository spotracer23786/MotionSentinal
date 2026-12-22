import pygame

class TrafficAgent:
    def __init__(self,x,y,speed,color,kind="CAR"):
        self.x,self.y,self.speed = float(x),float(y),float(speed)
        self.color,self.kind = color,kind
        self.width,self.height = (24,42) if kind=="MOTORCYCLE" else (38,58)

    def update(self,dt,height):
        self.y += self.speed*dt
        if self.y > height+60: self.y = -80

    def draw(self,screen,font):
        r=pygame.Rect(int(self.x-self.width/2),int(self.y-self.height/2),self.width,self.height)
        pygame.draw.rect(screen,self.color,r,border_radius=7)
        pygame.draw.rect(screen,(25,30,35),r,2,border_radius=7)
        label=font.render("M" if self.kind=="MOTORCYCLE" else "C",True,(20,25,30))
        screen.blit(label,label.get_rect(center=r.center))

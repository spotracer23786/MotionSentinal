import pygame

class Road:
    def __init__(self,width,height):
        self.width,self.height = width,height
        self.left,self.right = width*.34,width*.66

    def bounds(self):
        return self.left,self.right,0,self.height

    def reference_path(self):
        cx=(self.left+self.right)/2
        return [(cx,y) for y in range(self.height,-20,-12)]

    def draw(self,screen):
        pygame.draw.rect(screen,(49,56,64),(self.left,0,self.right-self.left,self.height))
        pygame.draw.line(screen,(235,235,220),(self.left,0),(self.left,self.height),4)
        pygame.draw.line(screen,(235,235,220),(self.right,0),(self.right,self.height),4)
        cx=(self.left+self.right)/2
        for y in range(-20,self.height,48):
            pygame.draw.line(screen,(220,220,205),(cx,y),(cx,y+25),3)

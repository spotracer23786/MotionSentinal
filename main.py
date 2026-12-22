import math
import pygame
from vehicle.bicycle_model import BicycleModel
from controllers.pid import PID
from controllers.pure_pursuit import PurePursuit
from simulation.road import Road
from simulation.traffic import TrafficAgent

W, H, FPS = 1100, 720, 60

def main():
    pygame.init()
    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption("ROADWISE | Autonomous Driving | Milestone 1")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("consolas", 17)
    small = pygame.font.SysFont("consolas", 13)

    road = Road(W, H)
    car = BicycleModel(W/2, H-110, -math.pi/2, wheelbase=52)
    steering = PurePursuit(95, car.wheelbase)
    speed_pid = PID(2.0, 0.15, 0.25, 160)
    traffic = [
        TrafficAgent(W*.43, H*.50, 95, (235,160,70), "MOTORCYCLE"),
        TrafficAgent(W*.57, H*.28, 70, (185,125,230), "CAR"),
        TrafficAgent(W*.49, H*.08, 80, (80,190,170), "MOTORCYCLE")
    ]
    target_speed, sim_time, paused = 115.0, 0.0, False
    running = True

    while running:
        dt = min(clock.tick(FPS)/1000, .04)
        for e in pygame.event.get():
            if e.type == pygame.QUIT: running = False
            elif e.type == pygame.KEYDOWN:
                if e.key == pygame.K_ESCAPE: running = False
                elif e.key == pygame.K_SPACE: paused = not paused
                elif e.key == pygame.K_UP: target_speed = min(190, target_speed+10)
                elif e.key == pygame.K_DOWN: target_speed = max(0, target_speed-10)
                elif e.key == pygame.K_r:
                    car.reset(W/2, H-110, -math.pi/2)
                    target_speed, sim_time = 115.0, 0.0

        if not paused:
            sim_time += dt
            path = road.reference_path()
            delta = steering.compute(car, path)
            accel = speed_pid.compute(target_speed, car.speed, dt)
            car.update(accel, delta, dt, road.bounds())
            for actor in traffic: actor.update(dt, H)

        screen.fill((24,31,39))
        road.draw(screen)
        for actor in traffic: actor.draw(screen, small)
        car.draw(screen)

        pygame.draw.rect(screen, (15,23,32), (16,16,365,176), border_radius=8)
        lines = [
            ("ROADWISE | M1 BASELINE", (100,220,200), font),
            (f"Speed: {car.speed:6.1f} px/s", (235,242,248), small),
            (f"Target: {target_speed:6.1f} px/s", (235,242,248), small),
            (f"Steering: {math.degrees(car.steering):6.1f} deg", (235,242,248), small),
            (f"Simulation time: {sim_time:5.1f} s", (235,242,248), small),
            ("UP/DOWN speed | SPACE pause | R reset | ESC quit", (180,195,208), small)
        ]
        y = 27
        for txt, color, fnt in lines:
            screen.blit(fnt.render(txt, True, color), (29,y))
            y += 27 if fnt == font else 23
        if paused:
            screen.blit(font.render("PAUSED", True, (255,220,120)), (W//2-35,25))
        pygame.display.flip()
    pygame.quit()

if __name__ == "__main__":
    main()

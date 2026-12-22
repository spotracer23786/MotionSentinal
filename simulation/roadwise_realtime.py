import sys
import math
from pathlib import Path

import pygame

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from vehicle.state import VehicleState
from control.vehicle_controller import apply_control
from planning.risk_aware_planner import choose_action
from safety.supervisor import safety_check


# Configuration
WIDTH = 1200
HEIGHT = 700
FPS = 60
DT = 0.1

ROAD_TOP = 180
ROAD_BOTTOM = 520

pygame.init()

screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("ROADWISE | Autonomous Driving Simulation")

clock = pygame.time.Clock()

font = pygame.font.SysFont("Arial", 22)
small_font = pygame.font.SysFont("Arial", 16)


# Colors
WHITE = (255, 255, 255)
BLACK = (20, 20, 20)
GRAY = (65, 65, 65)
YELLOW = (255, 210, 0)
BLUE = (30, 130, 255)
RED = (230, 55, 55)
GREEN = (50, 220, 100)


# Initial ego vehicle
ego = VehicleState(
    vehicle_id="EGO",
    x=150,
    y=350,
    vx=8,
    vy=0,
    heading=0
)


# Surrounding traffic
traffic = [
    VehicleState("T1", 650, 350, -2, 0, math.pi),
    VehicleState("T2", 850, 270, -1, 0, math.pi),
    VehicleState("T3", 1000, 440, -1.5, 0, math.pi)
]


simulation_time = 0
running = True
paused = False

last_action = "maintain"
safety_status = "NORMAL"


def draw_road():

    screen.fill((35, 110, 55))

    pygame.draw.rect(
        screen,
        GRAY,
        (0, ROAD_TOP, WIDTH, ROAD_BOTTOM - ROAD_TOP)
    )

    # Road boundaries
    pygame.draw.line(
        screen, WHITE,
        (0, ROAD_TOP), (WIDTH, ROAD_TOP), 5
    )

    pygame.draw.line(
        screen, WHITE,
        (0, ROAD_BOTTOM), (WIDTH, ROAD_BOTTOM), 5
    )

    # Center lane markings
    for x in range(0, WIDTH, 100):

        pygame.draw.line(
            screen,
            YELLOW,
            (x, 350),
            (x + 50, 350),
            3
        )


def draw_vehicle(vehicle, color, label):

    rect = pygame.Rect(
        vehicle.x - 22,
        vehicle.y - 12,
        44,
        24
    )

    pygame.draw.rect(
        screen,
        color,
        rect,
        border_radius=6
    )

    pygame.draw.circle(
        screen,
        WHITE,
        (int(vehicle.x), int(vehicle.y)),
        3
    )

    text = small_font.render(
        label,
        True,
        WHITE
    )

    screen.blit(
        text,
        (vehicle.x - 18, vehicle.y - 30)
    )


def draw_interface():

    panel = pygame.Rect(15, 15, 380, 145)

    pygame.draw.rect(
        screen,
        BLACK,
        panel,
        border_radius=10
    )

    lines = [
        "ROADWISE AUTONOMOUS SYSTEM",
        f"Simulation time: {simulation_time:.1f} s",
        f"Ego speed: {ego.speed:.2f} m/s",
        f"Planner action: {last_action}",
        f"Safety status: {safety_status}",
        "SPACE: Pause | ESC: Exit"
    ]

    for index, line in enumerate(lines):

        color = GREEN if index == 4 and safety_status == "NORMAL" else WHITE

        text = font.render(
            line,
            True,
            color
        )

        screen.blit(
            text,
            (30, 25 + index * 22)
        )


def update_traffic():

    for vehicle in traffic:

        vehicle.x += vehicle.vx * DT
        vehicle.y += vehicle.vy * DT

        if vehicle.x < -50:
            vehicle.x = WIDTH + 50


def update_simulation():

    global ego
    global simulation_time
    global last_action
    global safety_status

    proposed_action, results = choose_action(
        ego,
        traffic
    )

    approved_action = safety_check(
        ego,
        traffic,
        proposed_action
    )

    last_action = approved_action

    if approved_action != proposed_action:
        safety_status = "INTERVENTION"
    else:
        safety_status = "NORMAL"

    ego = apply_control(
        ego,
        approved_action,
        DT
    )

    update_traffic()

    simulation_time += DT


# Main loop
while running:

    clock.tick(FPS)

    for event in pygame.event.get():

        if event.type == pygame.QUIT:
            running = False

        if event.type == pygame.KEYDOWN:

            if event.key == pygame.K_ESCAPE:
                running = False

            if event.key == pygame.K_SPACE:
                paused = not paused

    if not paused:
        update_simulation()

    draw_road()

    draw_vehicle(ego, BLUE, "EGO")

    for index, vehicle in enumerate(traffic):
        draw_vehicle(
            vehicle,
            RED,
            f"T{index + 1}"
        )

    draw_interface()

    pygame.display.flip()


pygame.quit()
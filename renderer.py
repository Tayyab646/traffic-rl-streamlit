import os
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
import numpy as np
import pygame
import math

pygame.font.init()
W, C = 400, 200
COLORS = [(231, 76, 60), (52, 152, 219), (241, 196, 15), (155, 89, 182), (26, 188, 156), (230, 126, 34)]
FONT = pygame.font.Font(None, 22)


def pos(d, o):
    return [(C - 20, C - 40 - o), (C + 20, C + 40 + o), (C + 40 + o, C - 20), (C - 40 - o, C + 20)][d]


def moving(d, move, age):
    # In local coordinates a car enters from the top.
    distance = age * 30 - 8
    x, y, angle = -20, -40 + distance, 0
    if move != "Straight":
        sign = 1 if move == "Left" else -1
        radius = 60 if sign == 1 else 20
        theta = min(distance / radius, math.pi / 2)
        angle = sign * math.degrees(theta)
        x += sign * (radius * (1 - math.cos(theta)) + max(0, distance - radius * theta))
        y = -40 + radius * math.sin(theta)
    for _ in range((0, 2, 1, 3)[d]):
        x, y, angle = -y, x, angle - 90
    return round(C + x), round(C + y), angle


def car(surf, d, x, y, col):
    w, h = (8, 14) if d < 2 else (14, 8)
    pygame.draw.rect(surf, col, (x - w // 2, y - h // 2, w, h))


def render(env, title):
    surf = pygame.Surface((W, W))
    surf.fill((216, 230, 200))
    road = (85, 85, 85)
    pygame.draw.rect(surf, road, (C - 40, 0, 80, W))
    pygame.draw.rect(surf, road, (0, C - 40, W, 80))
    white = (255, 255, 255)
    for a, b in [((C, 0), (C, C - 40)), ((C, C + 40), (C, W)), ((0, C), (C - 40, C)), ((C + 40, C), (W, C)),
                 ((C - 40, C - 40), (C, C - 40)), ((C, C + 40), (C + 40, C + 40)),
                 ((C + 40, C - 40), (C + 40, C)), ((C - 40, C), (C - 40, C + 40))]:
        pygame.draw.line(surf, white, a, b, 2)
    for d in range(4):
        for k in range(min(env.q[d], 10)):
            car(surf, d, *pos(d, 8 + k * 15), COLORS[(k * 3 + d) % 6])
        if env.q[d] > 10:
            x, y = pos(d, 8 + 10 * 15)
            surf.blit(FONT.render(f"+{env.q[d] - 10}", True, (0, 0, 0)), (x - 10, y - 6))
    for d, move, age in env.crossing:
        x, y, angle = moving(d, move, age)
        body = pygame.Surface((9, 15), pygame.SRCALPHA)
        body.fill(COLORS[d])
        pygame.draw.line(body, white, (1, 12), (7, 12), 2)
        body = pygame.transform.rotate(body, angle)
        surf.blit(body, body.get_rect(center=(x, y)))
    for d, (x, y) in enumerate([(C - 48, C - 48), (C + 48, C + 48), (C + 48, C - 48), (C - 48, C + 48)]):
        on = d == env.phase
        col = ((241, 196, 15) if env.yellow else (46, 204, 113)) if on else (231, 76, 60)
        pygame.draw.circle(surf, col, (x, y), 8)
        pygame.draw.circle(surf, white, (x, y), 8, 2)
    for txt, xy in [(f"N: {env.q[0]}", (C + 8, 6)), (f"S: {env.q[1]}", (C - 50, W - 20)),
                    (f"E: {env.q[2]}", (W - 50, C - 62)), (f"W: {env.q[3]}", (6, C + 52)),
                    (f"{title}   t = {env.t} s", (6, 6))]:
        surf.blit(FONT.render(txt, True, (0, 0, 0)), xy)
    return np.transpose(pygame.surfarray.array3d(surf), (1, 0, 2))



import pygame
import cv2
import mediapipe as mp
import random
import math
import sys
import time


SCREEN_W, SCREEN_H = 800, 600
FPS                = 60
MAX_FISH_HITS      = 3
SPAWN_INTERVAL     = 1.8        
FRUIT_SPEED_MIN    = 2
FRUIT_SPEED_MAX    = 5
BLADE_HISTORY      = 8          

FRUIT_DEFS = [                  
    ("apple",      (220,  60,  60), 35),
    ("orange",     (240, 150,  40), 35),
    ("watermelon", ( 80, 180,  60), 42),
    ("grape",      (150,  60, 200), 28),
]

FISH_COLOR   = ( 60, 140, 220)
FISH_RADIUS  = 38
FISH_LABEL   = "fish"

BG_COLOR       = ( 20,  20,  30)
SCORE_COLOR    = (255, 230, 100)
TRAIL_COLOR    = (255, 220,  80)
SLASH_COLOR    = (255, 255, 200)
DANGER_COLOR   = (255,  60,  60)
TEXT_COLOR     = (255, 255, 255)



class Fruit:
    def __init__(self, label, color, radius, is_fish=False):
        self.label   = label
        self.color   = color
        self.radius  = radius
        self.is_fish = is_fish
        self.sliced  = False
        self.slice_t = 0              

        
        self.x  = random.randint(radius + 50, SCREEN_W - radius - 50)
        self.y  = SCREEN_H + radius
        angle   = random.uniform(55, 125)      
        speed   = random.uniform(FRUIT_SPEED_MIN, FRUIT_SPEED_MAX)
        rad     = math.radians(angle)
        self.vx = speed * math.cos(rad)
        self.vy = -speed * math.sin(rad)       

        self.gravity = 0.05
        self.rotation = 0
        self.rot_speed = random.uniform(-3, 3)

    def update(self):
        if self.sliced:
            return
        self.vy       += self.gravity
        self.x        += self.vx
        self.y        += self.vy
        self.rotation += self.rot_speed

    def is_off_screen(self):
        return self.y > SCREEN_H + self.radius + 20

    def draw(self, surface, font_small):
        if self.sliced:
            return
        cx, cy = int(self.x), int(self.y)
        r      = self.radius
        color  = self.color

        if self.is_fish:
            
            pygame.draw.circle(surface, color, (cx, cy), r)
            pygame.draw.circle(surface, (200, 220, 255), (cx, cy), r, 3)
            
            tail_pts = [
                (cx - r, cy),
                (cx - r - 18, cy - 14),
                (cx - r - 18, cy + 14),
            ]
            pygame.draw.polygon(surface, color, tail_pts)
            pygame.draw.circle(surface, (0, 0, 0), (cx + 10, cy - 6), 5)
            
            warn = font_small.render("DANGER!", True, DANGER_COLOR)
            surface.blit(warn, (cx - warn.get_width() // 2, cy - r - 22))
        else:
            
            pygame.draw.circle(surface, color, (cx, cy), r)
            
            shine_x = cx - r 
            shine_y = cy - r 
            pygame.draw.circle(surface, (255, 255, 255, 120),
                               (shine_x, shine_y), r // 5)
            
            txt = font_small.render(self.label, True, (255, 255, 255))
            surface.blit(txt, (cx - txt.get_width() // 2, cy - txt.get_height() // 2))

    def draw_slice_effect(self, surface):
        
        if not self.sliced:
            return
        age = time.time() - self.slice_t
        if age > 0.6:
            return
        cx, cy = int(self.x), int(self.y)
        r      = self.radius
        offset = int(age * 60)
        alpha  = max(0, int(255 * (1 - age / 0.6)))
        half   = pygame.Surface((r * 2, r * 2), pygame.SRCALPHA)
        col    = (*self.color, alpha)
        pygame.draw.circle(half, col, (r, r), r)
        surface.blit(half, (cx - r - offset, cy - r - offset))
        surface.blit(half, (cx - r + offset, cy - r + offset))

    def check_hit(self, px, py):
        """Returns True if point (px,py) is inside this fruit."""
        dx = px - self.x
        dy = py - self.y
        return math.sqrt(dx * dx + dy * dy) <= self.radius


# ─────────────────────────────────────────────
#  HAND TRACKER  (OpenCV + MediaPipe)
# ─────────────────────────────────────────────
class HandTracker:
    INDEX_TIP = 8       # MediaPipe landmark index for index finger tip

    def __init__(self):
        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        self.mp_hands   = mp.solutions.hands
        self.hands      = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.6,
        )
        self.cam_w = 640
        self.cam_h = 480

    def get_finger_pos(self):
        
        ret, frame = self.cap.read()
        if not ret:
            return None, None

        
        frame = cv2.flip(frame, 1)

        
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = self.hands.process(rgb)
        rgb.flags.writeable = True

        if results.multi_hand_landmarks:
            hand = results.multi_hand_landmarks[0]
            tip  = hand.landmark[self.INDEX_TIP]

        
            sx = int(tip.x * SCREEN_W)
            sy = int(tip.y * SCREEN_H)

            px = int(tip.x * self.cam_w)
            py = int(tip.y * self.cam_h)
            cv2.circle(frame, (px, py), 12, (0, 255, 0), -1)
            cv2.circle(frame, (px, py), 14, (255, 255, 255), 2)

            return (sx, sy), frame

        return None, frame

    def release(self):
        self.cap.release()



class Blade:
    def __init__(self):
        self.history = []     

    def update(self, pos):
        if pos:
            self.history.append(pos)
        if len(self.history) > BLADE_HISTORY:
            self.history.pop(0)

    def draw(self, surface):
        if len(self.history) < 2:
            return
        for i in range(1, len(self.history)):
            alpha = int(255 * i / len(self.history))
            width = max(1, int(5 * i / len(self.history)))
            color = (
                TRAIL_COLOR[0],
                TRAIL_COLOR[1],
                min(255, TRAIL_COLOR[2] + 50 - i * 8),
            )
            pygame.draw.line(surface, color,
                             self.history[i - 1], self.history[i], width)
        
        pygame.draw.circle(surface, SLASH_COLOR, self.history[-1], 6)



def main():
    pygame.init()
    screen  = pygame.display.set_mode((SCREEN_W, SCREEN_H))
    pygame.display.set_caption("Fruit Ninja — Hand Tracking")
    clock   = pygame.time.Clock()

    font_big   = pygame.font.SysFont("Arial", 52, bold=True)
    font_med   = pygame.font.SysFont("Arial", 32, bold=True)
    font_small = pygame.font.SysFont("Arial", 18)

    tracker    = HandTracker()
    blade      = Blade()
    fruits     = []
    score      = 0
    fish_hits  = 0
    game_over  = False
    last_spawn = time.time()

    
    cam_preview_w, cam_preview_h = 160, 120

    
    while True:
        dt = clock.tick(FPS)

       
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                tracker.release()
                pygame.quit()
                sys.exit()
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_q:
                    tracker.release()
                    pygame.quit()
                    sys.exit()
                if event.key == pygame.K_r and game_over:
                    main()   

        
        finger_pos, cam_frame = tracker.get_finger_pos()
        blade.update(finger_pos)

        if game_over:
            screen.fill(BG_COLOR)
            _draw_game_over(screen, font_big, font_med, score, fish_hits)
            pygame.display.flip()
            continue

        
        now = time.time()
        if now - last_spawn > SPAWN_INTERVAL:
            last_spawn = now
            
            if random.random() < 0.2:
                fruits.append(Fruit(FISH_LABEL, FISH_COLOR, FISH_RADIUS, is_fish=True))
            else:
                f = random.choice(FRUIT_DEFS)
                fruits.append(Fruit(*f))

        
        for fruit in fruits:
            fruit.update()

        
        if finger_pos:
            fx, fy = finger_pos
            for fruit in fruits:
                if not fruit.sliced and fruit.check_hit(fx, fy):
                    fruit.sliced  = True
                    fruit.slice_t = time.time()
                    if fruit.is_fish:
                        fish_hits += 1
                        if fish_hits >= MAX_FISH_HITS:
                            game_over = True
                    else:
                        score += 1

        
        fruits = [f for f in fruits
                  if not f.is_off_screen() and
                     not (f.sliced and time.time() - f.slice_t > 0.6)]

        screen.fill(BG_COLOR)

    
        for fruit in fruits:
            fruit.draw(surface=screen, font_small=font_small)
            fruit.draw_slice_effect(screen)

        
        blade.draw(screen)

       
        _draw_hud(screen, font_med, font_small, score, fish_hits)

       
        if cam_frame is not None:
            small = cv2.resize(cam_frame, (cam_preview_w, cam_preview_h))
            small = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            small_surf = pygame.surfarray.make_surface(
                small.transpose(1, 0, 2))
            screen.blit(small_surf,
                        (SCREEN_W - cam_preview_w - 10,
                         SCREEN_H - cam_preview_h - 10))
            pygame.draw.rect(screen, (100, 100, 100),
                             (SCREEN_W - cam_preview_w - 10,
                              SCREEN_H - cam_preview_h - 10,
                              cam_preview_w, cam_preview_h), 1)

        pygame.display.flip()


# ─────────────────────────────────────────────
#  HUD & SCREENS
# ─────────────────────────────────────────────
def _draw_hud(surface, font_med, font_small, score, fish_hits):
    # score
    s = font_med.render(f"Score: {score}", True, SCORE_COLOR)
    surface.blit(s, (16, 12))

    # fish hit counter
    warn_col = DANGER_COLOR if fish_hits >= 2 else TEXT_COLOR
    f = font_small.render(
        f"Fish hits: {fish_hits}/{MAX_FISH_HITS}  (3 hits = game over)",
        True, warn_col)
    surface.blit(f, (16, 52))

    # controls hint
    hint = font_small.render("Q = quit", True, (120, 120, 140))
    surface.blit(hint, (16, SCREEN_H - 30))


def _draw_game_over(surface, font_big, font_med, score, fish_hits):
    cx = SCREEN_W // 2
    title = font_big.render("GAME OVER", True, DANGER_COLOR)
    sc    = font_med.render(f"Final Score: {score}", True, TEXT_COLOR)
    rst   = font_med.render("Press R to restart  |  Q to quit", True,
                             (180, 180, 200))
    surface.blit(title, (cx - title.get_width() // 2, 160))
    surface.blit(sc,    (cx - sc.get_width()    // 2, 250))
    surface.blit(rst,   (cx - rst.get_width()   // 2, 320))


if __name__ == "__main__":
    main()

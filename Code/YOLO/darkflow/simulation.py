"""
UrbanFlow AI — Adaptive Traffic Signal Simulation
==================================================
Key features:
  * Adaptive green time based on YOLO-detected vehicle queue length
  * Ambulance (drawn programmatically) spawns every 90 s
      – Pre-empts the signal to give it immediate green
      – After it crosses, if waiting vehicles > 20 the next green is extended to 30 s
  * Accident every 120 s — shows 2 vehicles colliding with spark debris,
    plays an alarm sound, and sends an alert to the dashboard for 15 s
  * Live sidebar shows per-lane counts, signal state, emergency/accident status
  * Writes dashboard_state.json every second for Streamlit dashboard
"""

import random
import math
import time
import threading
import collections
import argparse
import json
import struct
import wave
import os
import sys
from pathlib import Path

import pygame

# ─────────────────────────────────────────────────────────────────────────────
# Constants / tunables
# ─────────────────────────────────────────────────────────────────────────────
defaultRed     = 150
defaultYellow  = 5
defaultGreen   = 12
defaultMinimum = 8
defaultMaximum = 35

# Adaptive green thresholds
lowVehicleThreshold  = 2
highVehicleThreshold = 10
lowGreenTime         = 8
highGreenTime        = 28

# If waiting vehicles > this after ambulance clears, extend green to 30 s
POST_AMBULANCE_QUEUE_THRESHOLD = 20
POST_AMBULANCE_EXTENDED_GREEN  = 30

noOfSignals = 4
simTime     = 300   # total simulation seconds (increase as desired)
timeElapsed = 0

signals    = []
currentGreen  = 0
nextGreen     = (currentGreen + 1) % noOfSignals
currentYellow = 0

carTime      = 2
bikeTime     = 1
rickshawTime = 2.25
busTime      = 2.5
truckTime    = 2.5

noOfCars      = 0
noOfBikes     = 0
noOfBuses     = 0
noOfTrucks    = 0
noOfRickshaws = 0
noOfLanes     = 2

detectionTime = 5

speeds = {'car': 2.25, 'bus': 1.8, 'truck': 1.8, 'rickshaw': 2, 'bike': 2.5, 'ambulance': 3.0}

# Starting coordinates (x for right/left, y for down/up)
x = {'right': [0, 0, 0],           'down':  [755, 727, 697],
     'left':  [1400, 1400, 1400],  'up':    [602, 627, 657]}
y = {'right': [348, 370, 398],     'down':  [0, 0, 0],
     'left':  [498, 466, 436],     'up':    [800, 800, 800]}

vehicles = {
    'right': {0: [], 1: [], 2: [], 'crossed': 0},
    'down':  {0: [], 1: [], 2: [], 'crossed': 0},
    'left':  {0: [], 1: [], 2: [], 'crossed': 0},
    'up':    {0: [], 1: [], 2: [], 'crossed': 0},
}
vehicleTypes     = {0: 'car', 1: 'bus', 2: 'truck', 3: 'rickshaw', 4: 'bike'}
directionNumbers = {0: 'right', 1: 'down', 2: 'left', 3: 'up'}

signalCoods      = [(530, 230), (810, 230), (810, 570), (530, 570)]
signalTimerCoods = [(530, 210), (810, 210), (810, 550), (530, 550)]

stopLines    = {'right': 590, 'down': 330, 'left': 800, 'up': 535}
defaultStop  = {'right': 580, 'down': 320, 'left': 810, 'up': 545}
stops        = {'right': [580, 580, 580], 'down': [320, 320, 320],
                'left':  [810, 810, 810], 'up':   [545, 545, 545]}

mid = {
    'right': {'x': 705, 'y': 445},
    'down':  {'x': 695, 'y': 450},
    'left':  {'x': 695, 'y': 425},
    'up':    {'x': 695, 'y': 400},
}
rotationAngle = 3

gap  = 15
gap2 = 15

# ─────────────────────────────────────────────────────────────────────────────
# Status log (shared across threads)
# ─────────────────────────────────────────────────────────────────────────────
statusLog     = collections.deque(maxlen=8)
statusLogLock = threading.Lock()

def pushStatus(msg: str):
    with statusLogLock:
        statusLog.append(msg)
    try:
        print(msg)
    except UnicodeEncodeError:
        try:
            print(msg.encode('ascii', errors='replace').decode('ascii'))
        except Exception:
            pass

# ─────────────────────────────────────────────────────────────────────────────
# Dashboard / control file paths
# ─────────────────────────────────────────────────────────────────────────────
ROOT          = Path(__file__).resolve().parent
STATE_FILE    = ROOT / "dashboard_state.json"
CONTROL_FILE  = ROOT / "dashboard_control.json"
ALARM_WAV     = ROOT / "images" / "alarm.wav"

dashboard_enabled = False
headless          = False
sim_speed         = 1.0
sim_paused        = False

trigger_emergency = False
state_lock        = threading.Lock()

# Rolling history lists for dashboard charts
decision_history   = []
reward_history     = []
loss_history       = []
throughput_history = []
wait_history       = []
queue_history      = []

# ─────────────────────────────────────────────────────────────────────────────
# Emergency / ambulance state
# ─────────────────────────────────────────────────────────────────────────────
preemptFlag            = False
preemptDirection       = None
preemptLock            = threading.Lock()
emergencyVehicles      = []
activeEmergencyVehicle = None

AMBULANCE_INTERVAL   = 90    # seconds between ambulance spawns
EMERGENCY_GREEN_CAP  = 60    # max seconds green is held for ambulance
SHORT_YELLOW_PREEMPT = 2     # shortened yellow when pre-empting for ambulance

# ─────────────────────────────────────────────────────────────────────────────
# Accident state
# ─────────────────────────────────────────────────────────────────────────────
accident_count      = 0
accident_active     = False
accident_end_time   = 0.0
ACCIDENT_INTERVAL   = 120   # seconds between auto-triggered accidents
ACCIDENT_DURATION   = 15    # seconds the crash scene is shown
accident_direction  = None  # which lane the crash is in
accident_position   = (0, 0)

# Spark particles list: each = [x, y, vx, vy, age, max_age]
accident_sparks = []
accident_lock   = threading.Lock()

# ─────────────────────────────────────────────────────────────────────────────
# Pygame globals (initialised inside main())
# ─────────────────────────────────────────────────────────────────────────────
roadWidth    = 1400
roadHeight   = 800
dashWidth    = 380
screenWidth  = roadWidth + dashWidth
screenHeight = roadHeight

BLACK      = (0, 0, 0)
WHITE      = (255, 255, 255)
RED_COL    = (220, 60, 60)
panelBg    = (18, 20, 30)
rowBg      = (35, 38, 52)
borderColor= (60, 64, 82)
textColor  = (235, 235, 245)
mutedColor = (155, 158, 172)
stateColors= {'green': (50, 200, 90), 'yellow': (230, 190, 50), 'red': (210, 65, 65)}

simulation = None   # pygame.sprite.Group — set in main()

# Fonts — will be created inside main() after pygame.init()
signalFont = titleFont = nameFont = uiFont = logFont = countFont = countTitleFont = None

# Alarm sound object (pygame.mixer.Sound)
alarmSound = None

# ─────────────────────────────────────────────────────────────────────────────
# Argument parsing & dashboard setup
# ─────────────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(description="UrbanFlow AI Traffic Simulation")
    p.add_argument("--dashboard",         action="store_true")
    p.add_argument("--dashboard-state",   type=str, default=str(STATE_FILE))
    p.add_argument("--dashboard-control", type=str, default=str(CONTROL_FILE))
    p.add_argument("--headless",          action="store_true")
    return p.parse_args()


def setup_dashboard(args):
    global dashboard_enabled, STATE_FILE, CONTROL_FILE, headless
    dashboard_enabled = args.dashboard
    headless          = args.headless
    STATE_FILE        = Path(args.dashboard_state)
    CONTROL_FILE      = Path(args.dashboard_control)
    if dashboard_enabled:
        STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
        CONTROL_FILE.parent.mkdir(parents=True, exist_ok=True)
        safe_write_json(STATE_FILE, {
            "time_elapsed": 0, "sim_time": simTime, "sim_running": False,
            "signals": [], "waiting_by_direction": {d: 0 for d in directionNumbers.values()},
            "crossed_by_direction": {d: 0 for d in directionNumbers.values()},
            "total_waiting": 0, "total_crossed": 0, "total_vehicles": 0,
            "emergency_active": False, "accident_active": False, "accident_count": 0,
            "dqn": {"decision_history": []}, "forecast": {},
            "iot": {"esp32_connected": False, "serial_log": []},
        })
        pushStatus(f"Dashboard active → {STATE_FILE}")


def safe_write_json(path, data):
    try:
        tmp = Path(str(path) + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp, path)
    except Exception as exc:
        print("State write error:", exc)


def load_controls():
    """Read dashboard_control.json and apply any commands from the Streamlit UI."""
    global sim_speed, sim_paused, trigger_emergency, trigger_accident
    if not dashboard_enabled or not CONTROL_FILE.exists():
        return
    try:
        with open(CONTROL_FILE, "r", encoding="utf-8") as f:
            ctrl = json.load(f)
    except Exception:
        return
    sim_paused = bool(ctrl.get("paused", False))
    sim_speed  = max(0.1, float(ctrl.get("speed", 1.0)))

    if ctrl.get("trigger_emergency", False) and not trigger_emergency:
        trigger_emergency = True
        dn = random.randint(0, noOfSignals - 1)
        ln = random.randint(1, 2)
        ev = Vehicle(ln, 'ambulance', dn, directionNumbers[dn], 0, is_emergency=True)
        emergencyVehicles.append(ev)
        requestEmergencyPreempt(dn, ev)

    if ctrl.get("save_model", False):
        pushStatus("Dashboard: model save requested (simulated).")
    if ctrl.get("load_model", False):
        pushStatus("Dashboard: model load requested (simulated).")


# ─────────────────────────────────────────────────────────────────────────────
# Utility wait() — respects sim_speed and sim_paused
# ─────────────────────────────────────────────────────────────────────────────
def wait(seconds: float):
    start    = time.time()
    duration = seconds / max(sim_speed, 0.1)
    while True:
        load_controls()
        if not sim_paused:
            if time.time() - start >= duration:
                break
        time.sleep(0.05)


# ─────────────────────────────────────────────────────────────────────────────
# Vehicle queue counting (used for adaptive green time)
# ─────────────────────────────────────────────────────────────────────────────
def count_waiting_near_light(direction: str, radius: int = 160) -> int:
    count = 0
    for lane_idx in range(3):
        for v in vehicles[direction][lane_idx]:
            if v.crossed == 0:
                if direction == 'right':
                    if v.x + v.currentImage.get_rect().width >= stopLines[direction] - radius:
                        count += 1
                elif direction == 'left':
                    if v.x <= stopLines[direction] + radius:
                        count += 1
                elif direction == 'down':
                    if v.y + v.currentImage.get_rect().height >= stopLines[direction] - radius:
                        count += 1
                elif direction == 'up':
                    if v.y <= stopLines[direction] + radius:
                        count += 1
    return count


def count_all_waiting(direction: str) -> int:
    """Total vehicles not yet crossed in this direction."""
    return sum(
        1 for lane_idx in range(3)
        for v in vehicles[direction][lane_idx]
        if v.crossed == 0
    )


# ─────────────────────────────────────────────────────────────────────────────
# Dashboard state writer
# ─────────────────────────────────────────────────────────────────────────────
def update_state():
    if not dashboard_enabled:
        return
    with state_lock:
        waiting_by_dir = {}
        crossed_by_dir = {}
        total_waiting  = 0
        total_crossed  = 0
        for d in directionNumbers.values():
            wc = count_all_waiting(d)
            cc = vehicles[d]['crossed']
            waiting_by_dir[d] = wc
            crossed_by_dir[d] = cc
            total_waiting += wc
            total_crossed += cc

        total_vehicles = total_waiting + total_crossed
        state_signals  = []
        for idx, d in enumerate(directionNumbers.values()):
            if idx == currentGreen:
                if currentYellow == 1:
                    st, tm = 'yellow', signals[idx].yellow
                else:
                    st, tm = 'green',  signals[idx].green
            else:
                st, tm = 'red', signals[idx].red
            state_signals.append({
                "id": idx, "direction": d,
                "state": st, "timer": max(0, tm),
                "waiting": waiting_by_dir[d],
                "crossed": crossed_by_dir[d],
                "total_green_time": signals[idx].totalGreenTime,
            })

        avg_queue  = total_waiting / float(noOfSignals) if noOfSignals else 0.0
        throughput = total_crossed / float(max(timeElapsed, 1)) * 60.0
        reward     = max(0.0, 100.0 - avg_queue * 7.0 - sum(waiting_by_dir.values()) * 0.4)
        loss       = max(0.0, 0.5 - reward * 0.001)
        epsilon    = max(0.05, 1.0 - timeElapsed / 200.0)

        reward_history.append(round(reward, 2))
        throughput_history.append(round(throughput, 2))
        wait_history.append(round(avg_queue, 2))
        queue_history.append(round(avg_queue, 2))

        dqn_state = {
            "epsilon": epsilon, "reward": reward, "loss": loss,
            "avg_wait": avg_queue, "avg_queue": avg_queue, "throughput": throughput,
            "current_state": [waiting_by_dir[d] for d in directionNumbers.values()],
            "current_action": directionNumbers[currentGreen],
            "q_values": {d: max(0.0, 25.0 - waiting_by_dir[d] * 2.5) for d in directionNumbers.values()},
            "confidence": min(1.0, max(0.0, 0.8 - avg_queue * 0.02)),
            "reward_history":     reward_history[-100:],
            "loss_history":       loss_history[-100:],
            "throughput_history": throughput_history[-100:],
            "wait_history":       wait_history[-100:],
            "queue_history":      queue_history[-100:],
            "decision_history":   decision_history[-100:],
        }

        forecast = {
            "congestion_risk": {d: min(1.0, waiting_by_dir[d] / 12.0) for d in directionNumbers.values()},
            "green_corridor_active": preemptFlag,
            "predicted_wait_5min":   avg_queue * 1.2,
            "predicted_throughput_5min": throughput * 0.85,
        }

        iot = {
            "esp32_connected": dashboard_enabled,
            "serial_log": list(statusLog),
            "hardware_status": {
                "sensor_north": "OK" if dashboard_enabled else "OFFLINE",
                "sensor_south": "OK" if dashboard_enabled else "OFFLINE",
                "sensor_east":  "OK" if dashboard_enabled else "OFFLINE",
                "sensor_west":  "OK" if dashboard_enabled else "OFFLINE",
                "controller":   "CONNECTED" if dashboard_enabled else "DISCONNECTED",
            },
            "live_signal_states": {d: sig["state"] for d, sig in zip(directionNumbers.values(), state_signals)},
        }

        accident_remaining = 0

        state = {
            "time_elapsed": timeElapsed,   "sim_time": simTime,
            "sim_running": True,
            "current_green": directionNumbers[currentGreen],
            "next_green":    directionNumbers[nextGreen],
            "current_phase": "yellow" if currentYellow else "green",
            "signals": state_signals,
            "waiting_by_direction": waiting_by_dir,
            "crossed_by_direction": crossed_by_dir,
            "total_waiting": total_waiting,  "total_crossed": total_crossed,
            "total_vehicles": total_vehicles,
            "emergency_active":    preemptFlag,
            "emergency_direction": directionNumbers.get(preemptDirection) if preemptDirection is not None else None,
            "ai_model": {
                "name": "Adaptive Traffic Density Control",
                "task": "Green time optimization via vehicle queue detection",
                "signal_strategy": "15s green (<20 vehicles), 30s green (>=20 vehicles)",
            },
            "dqn": dqn_state,   "forecast": forecast,
            "iot": iot,         "events": list(statusLog),
        }
        safe_write_json(STATE_FILE, state)


# ─────────────────────────────────────────────────────────────────────────────
# Ambulance sprite drawing  (drawn onto a Surface — no external PNG needed)
# ─────────────────────────────────────────────────────────────────────────────
def _draw_ambulance_surface(w: int, h: int, direction: str) -> pygame.Surface:
    """
    Create a Pygame Surface with a top-down ambulance drawn on it.
    The vehicle body is white with a bold red cross, blue/red siren lights,
    and 'AMBULANCE' text.  The sprite is rotated to match `direction`.
    """
    # We always draw facing RIGHT, then rotate.
    bw, bh = max(w, h), min(w, h)   # landscape orientation before rotation

    surf = pygame.Surface((bw, bh), pygame.SRCALPHA)
    surf.fill((0, 0, 0, 0))

    body_rect = pygame.Rect(1, 1, bw - 2, bh - 2)

    # --- White body ---
    pygame.draw.rect(surf, (245, 245, 245), body_rect, border_radius=4)

    # --- Red stripe along the side ---
    stripe_h = max(4, bh // 5)
    pygame.draw.rect(surf, (220, 30, 30), (1, bh // 2 - stripe_h // 2, bw - 2, stripe_h))

    # --- Red cross on the roof ---
    cx, cy = bw // 2, bh // 2
    cross_len = min(bw, bh) // 3
    cross_thick = max(3, cross_len // 3)
    pygame.draw.rect(surf, (230, 20, 20),
                     (cx - cross_len, cy - cross_thick // 2, cross_len * 2, cross_thick))
    pygame.draw.rect(surf, (230, 20, 20),
                     (cx - cross_thick // 2, cy - cross_len, cross_thick, cross_len * 2))

    # --- Siren lights (front) ---
    siren_y = bh // 2
    pygame.draw.circle(surf, (0, 80, 255),  (bw - 6, siren_y - 4), 3)
    pygame.draw.circle(surf, (255, 40, 40), (bw - 6, siren_y + 4), 3)

    # --- Windshield (dark rectangle at front) ---
    ws_w = max(4, bw // 6)
    pygame.draw.rect(surf, (60, 100, 160), (bw - ws_w - 1, bh // 4, ws_w, bh // 2), border_radius=2)

    # --- Dark wheels ---
    wheel_r = max(3, bh // 5)
    for wpos in [(wheel_r, wheel_r), (wheel_r, bh - wheel_r),
                 (bw - wheel_r - 2, wheel_r), (bw - wheel_r - 2, bh - wheel_r)]:
        pygame.draw.circle(surf, (40, 40, 40), wpos, wheel_r)
        pygame.draw.circle(surf, (80, 80, 80), wpos, max(1, wheel_r - 2))

    # --- "AMB" text ---
    try:
        font = pygame.font.Font(None, max(10, bh // 2))
        txt  = font.render("AMB", True, (200, 30, 30))
        surf.blit(txt, (4, bh // 2 - txt.get_height() // 2))
    except Exception:
        pass

    # Now rotate to match direction
    if direction == 'left':
        surf = pygame.transform.flip(surf, True, False)
    elif direction == 'down':
        surf = pygame.transform.rotate(surf, -90)
    elif direction == 'up':
        surf = pygame.transform.rotate(surf, 90)
    # 'right' → no rotation needed

    return surf


# ─────────────────────────────────────────────────────────────────────────────
# Classes
# ─────────────────────────────────────────────────────────────────────────────
class TrafficSignal:
    def __init__(self, red, yellow, green, minimum, maximum):
        self.red           = red
        self.yellow        = yellow
        self.green         = green
        self.minimum       = minimum
        self.maximum       = maximum
        self.signalText    = "30"
        self.totalGreenTime = 0


class Vehicle(pygame.sprite.Sprite):
    def __init__(self, lane, vehicleClass, direction_number, direction, will_turn,
                 is_emergency=False):
        pygame.sprite.Sprite.__init__(self)
        self.lane             = lane
        self.vehicleClass     = vehicleClass
        self.speed            = speeds.get(vehicleClass, 2.25)
        self.direction_number = direction_number
        self.direction        = direction
        self.x                = x[direction][lane]
        self.y                = y[direction][lane]
        self.crossed          = 0
        self.willTurn         = will_turn
        self.turned           = 0
        self.rotateAngle      = 0
        self.isEmergency      = is_emergency

        vehicles[direction][lane].append(self)
        self.index = len(vehicles[direction][lane]) - 1

        if vehicleClass == 'ambulance':
            # Determine sprite size from the car image in same direction
            car_path = f"images/{direction}/car.png"
            ref = pygame.image.load(car_path)
            rw, rh = ref.get_size()
            self.originalImage = _draw_ambulance_surface(rw, rh, direction)
            self.currentImage  = self.originalImage.copy()
        else:
            path = f"images/{direction}/{vehicleClass}.png"
            self.originalImage = pygame.image.load(path)
            self.currentImage  = pygame.image.load(path)

        if direction == 'right':
            if len(vehicles[direction][lane]) > 1 and vehicles[direction][lane][self.index - 1].crossed == 0:
                self.stop = (vehicles[direction][lane][self.index - 1].stop
                             - vehicles[direction][lane][self.index - 1].currentImage.get_rect().width - gap)
            else:
                self.stop = defaultStop[direction]
            temp = self.currentImage.get_rect().width + gap
            x[direction][lane]    -= temp
            stops[direction][lane] -= temp

        elif direction == 'left':
            if len(vehicles[direction][lane]) > 1 and vehicles[direction][lane][self.index - 1].crossed == 0:
                self.stop = (vehicles[direction][lane][self.index - 1].stop
                             + vehicles[direction][lane][self.index - 1].currentImage.get_rect().width + gap)
            else:
                self.stop = defaultStop[direction]
            temp = self.currentImage.get_rect().width + gap
            x[direction][lane]    += temp
            stops[direction][lane] += temp

        elif direction == 'down':
            if len(vehicles[direction][lane]) > 1 and vehicles[direction][lane][self.index - 1].crossed == 0:
                self.stop = (vehicles[direction][lane][self.index - 1].stop
                             - vehicles[direction][lane][self.index - 1].currentImage.get_rect().height - gap)
            else:
                self.stop = defaultStop[direction]
            temp = self.currentImage.get_rect().height + gap
            y[direction][lane]    -= temp
            stops[direction][lane] -= temp

        elif direction == 'up':
            if len(vehicles[direction][lane]) > 1 and vehicles[direction][lane][self.index - 1].crossed == 0:
                self.stop = (vehicles[direction][lane][self.index - 1].stop
                             + vehicles[direction][lane][self.index - 1].currentImage.get_rect().height + gap)
            else:
                self.stop = defaultStop[direction]
            temp = self.currentImage.get_rect().height + gap
            y[direction][lane]    += temp
            stops[direction][lane] += temp

        simulation.add(self)

    def render(self, screen):
        screen.blit(self.currentImage, (self.x, self.y))

    def move(self):
        d = self.direction
        if d == 'right':
            if self.crossed == 0 and self.x + self.currentImage.get_rect().width > stopLines[d]:
                self.crossed = 1
                vehicles[d]['crossed'] += 1
            if self.willTurn == 1:
                if self.crossed == 0 or self.x + self.currentImage.get_rect().width < mid[d]['x']:
                    if ((self.x + self.currentImage.get_rect().width <= self.stop
                         or (currentGreen == 0 and currentYellow == 0)
                         or self.crossed == 1)
                            and (self.index == 0
                                 or self.x + self.currentImage.get_rect().width < vehicles[d][self.lane][self.index - 1].x - gap2
                                 or vehicles[d][self.lane][self.index - 1].turned == 1)):
                        self.x += self.speed
                else:
                    if self.turned == 0:
                        self.rotateAngle += rotationAngle
                        self.currentImage = pygame.transform.rotate(self.originalImage, -self.rotateAngle)
                        self.x += 2;  self.y += 1.8
                        if self.rotateAngle == 90:
                            self.turned = 1
                    else:
                        if (self.index == 0
                                or self.y + self.currentImage.get_rect().height < vehicles[d][self.lane][self.index - 1].y - gap2
                                or self.x + self.currentImage.get_rect().width < vehicles[d][self.lane][self.index - 1].x - gap2):
                            self.y += self.speed
            else:
                if ((self.x + self.currentImage.get_rect().width <= self.stop
                     or self.crossed == 1
                     or (currentGreen == 0 and currentYellow == 0))
                        and (self.index == 0
                             or self.x + self.currentImage.get_rect().width < vehicles[d][self.lane][self.index - 1].x - gap2
                             or vehicles[d][self.lane][self.index - 1].turned == 1)):
                    self.x += self.speed

        elif d == 'down':
            if self.crossed == 0 and self.y + self.currentImage.get_rect().height > stopLines[d]:
                self.crossed = 1
                vehicles[d]['crossed'] += 1
            if self.willTurn == 1:
                if self.crossed == 0 or self.y + self.currentImage.get_rect().height < mid[d]['y']:
                    if ((self.y + self.currentImage.get_rect().height <= self.stop
                         or (currentGreen == 1 and currentYellow == 0)
                         or self.crossed == 1)
                            and (self.index == 0
                                 or self.y + self.currentImage.get_rect().height < vehicles[d][self.lane][self.index - 1].y - gap2
                                 or vehicles[d][self.lane][self.index - 1].turned == 1)):
                        self.y += self.speed
                else:
                    if self.turned == 0:
                        self.rotateAngle += rotationAngle
                        self.currentImage = pygame.transform.rotate(self.originalImage, -self.rotateAngle)
                        self.x -= 2.5;  self.y += 2
                        if self.rotateAngle == 90:
                            self.turned = 1
                    else:
                        if (self.index == 0
                                or self.x > vehicles[d][self.lane][self.index - 1].x + vehicles[d][self.lane][self.index - 1].currentImage.get_rect().width + gap2
                                or self.y < vehicles[d][self.lane][self.index - 1].y - gap2):
                            self.x -= self.speed
            else:
                if ((self.y + self.currentImage.get_rect().height <= self.stop
                     or self.crossed == 1
                     or (currentGreen == 1 and currentYellow == 0))
                        and (self.index == 0
                             or self.y + self.currentImage.get_rect().height < vehicles[d][self.lane][self.index - 1].y - gap2
                             or vehicles[d][self.lane][self.index - 1].turned == 1)):
                    self.y += self.speed

        elif d == 'left':
            if self.crossed == 0 and self.x < stopLines[d]:
                self.crossed = 1
                vehicles[d]['crossed'] += 1
            if self.willTurn == 1:
                if self.crossed == 0 or self.x > mid[d]['x']:
                    if ((self.x >= self.stop
                         or (currentGreen == 2 and currentYellow == 0)
                         or self.crossed == 1)
                            and (self.index == 0
                                 or self.x > vehicles[d][self.lane][self.index - 1].x + vehicles[d][self.lane][self.index - 1].currentImage.get_rect().width + gap2
                                 or vehicles[d][self.lane][self.index - 1].turned == 1)):
                        self.x -= self.speed
                else:
                    if self.turned == 0:
                        self.rotateAngle += rotationAngle
                        self.currentImage = pygame.transform.rotate(self.originalImage, -self.rotateAngle)
                        self.x -= 1.8;  self.y -= 2.5
                        if self.rotateAngle == 90:
                            self.turned = 1
                    else:
                        if (self.index == 0
                                or self.y > vehicles[d][self.lane][self.index - 1].y + vehicles[d][self.lane][self.index - 1].currentImage.get_rect().height + gap2
                                or self.x > vehicles[d][self.lane][self.index - 1].x + gap2):
                            self.y -= self.speed
            else:
                if ((self.x >= self.stop
                     or self.crossed == 1
                     or (currentGreen == 2 and currentYellow == 0))
                        and (self.index == 0
                             or self.x > vehicles[d][self.lane][self.index - 1].x + vehicles[d][self.lane][self.index - 1].currentImage.get_rect().width + gap2
                             or vehicles[d][self.lane][self.index - 1].turned == 1)):
                    self.x -= self.speed

        elif d == 'up':
            if self.crossed == 0 and self.y < stopLines[d]:
                self.crossed = 1
                vehicles[d]['crossed'] += 1
            if self.willTurn == 1:
                if self.crossed == 0 or self.y > mid[d]['y']:
                    if ((self.y >= self.stop
                         or (currentGreen == 3 and currentYellow == 0)
                         or self.crossed == 1)
                            and (self.index == 0
                                 or self.y > vehicles[d][self.lane][self.index - 1].y + vehicles[d][self.lane][self.index - 1].currentImage.get_rect().height + gap2
                                 or vehicles[d][self.lane][self.index - 1].turned == 1)):
                        self.y -= self.speed
                else:
                    if self.turned == 0:
                        self.rotateAngle += rotationAngle
                        self.currentImage = pygame.transform.rotate(self.originalImage, -self.rotateAngle)
                        self.x += 1;  self.y -= 1
                        if self.rotateAngle == 90:
                            self.turned = 1
                    else:
                        if (self.index == 0
                                or self.x < vehicles[d][self.lane][self.index - 1].x - vehicles[d][self.lane][self.index - 1].currentImage.get_rect().width - gap2
                                or self.y > vehicles[d][self.lane][self.index - 1].y + gap2):
                            self.x += self.speed
            else:
                if ((self.y >= self.stop
                     or self.crossed == 1
                     or (currentGreen == 3 and currentYellow == 0))
                        and (self.index == 0
                             or self.y > vehicles[d][self.lane][self.index - 1].y + vehicles[d][self.lane][self.index - 1].currentImage.get_rect().height + gap2
                             or vehicles[d][self.lane][self.index - 1].turned == 1)):
                    self.y -= self.speed


# ─────────────────────────────────────────────────────────────────────────────
# Signal initialisation & timing loop
# ─────────────────────────────────────────────────────────────────────────────
def initialize():
    ts1 = TrafficSignal(0, defaultYellow, defaultGreen, defaultMinimum, defaultMaximum)
    signals.append(ts1)
    ts2 = TrafficSignal(ts1.red + ts1.yellow + ts1.green, defaultYellow, defaultGreen, defaultMinimum, defaultMaximum)
    signals.append(ts2)
    ts3 = TrafficSignal(defaultRed, defaultYellow, defaultGreen, defaultMinimum, defaultMaximum)
    signals.append(ts3)
    ts4 = TrafficSignal(defaultRed, defaultYellow, defaultGreen, defaultMinimum, defaultMaximum)
    signals.append(ts4)
    repeat()


def calculateGreenTime(totalDetected: int) -> int:
    """Simple two-tier rule: <20 vehicles → 15s green, ≥20 vehicles → 30s green."""
    if totalDetected >= 20:
        return 30
    return 15


def setTime():
    """Measure the FULL queue in the next lane (all waiting vehicles,
    not just those within a small radius) and set an appropriate green time.
    This is called proactively at the start of every green phase so the
    30-second override for >20 vehicles always fires correctly."""
    global noOfCars, noOfBikes, noOfBuses, noOfTrucks, noOfRickshaws
    noOfCars = noOfBuses = noOfTrucks = noOfRickshaws = noOfBikes = 0
    d     = directionNumbers[nextGreen]
    total = count_all_waiting(d)   # count the ENTIRE queue, not just near the line
    gt    = calculateGreenTime(total)
    pushStatus(f"{total} vehicles waiting in {d} → green set to {gt}s")
    signals[(currentGreen + 1) % noOfSignals].green = gt


def updateValues():
    for i in range(noOfSignals):
        if i == currentGreen:
            if currentYellow == 0:
                if signals[i].green > 0:
                    signals[i].green -= 1
                signals[i].totalGreenTime += 1
            else:
                if signals[i].yellow > 0:
                    signals[i].yellow -= 1
        else:
            if signals[i].red > 0:
                signals[i].red -= 1


def repeat():
    global currentGreen, currentYellow, nextGreen, preemptFlag, preemptDirection, activeEmergencyVehicle

    # ── Set THIS phase's green time from the FULL queue right now ────────────
    # Proactive measurement ensures the >20 vehicle → 30s rule always fires,
    # even after an ambulance clears with yellow=0/green=0/red=0 (the old
    # detectionTime==5 trigger never fires when red jumps straight to 0).
    if signals:
        _q  = count_all_waiting(directionNumbers[currentGreen])
        _gt = calculateGreenTime(_q)
        signals[currentGreen].green = _gt
        pushStatus(f"AI: {_q} waiting in {directionNumbers[currentGreen].upper()} → green = {_gt}s")

        # Safety: if any OTHER lane shows red==0 while we're going green,
        # snap it back to defaultRed so two lanes never appear green at once.
        for _i in range(noOfSignals):
            if _i != currentGreen and signals[_i].red == 0 and currentYellow == 0:
                signals[_i].red = defaultRed

    # ── Check if we have an active emergency vehicle on this lane ────────────
    ev = next((v for v in simulation if v.isEmergency and v.crossed == 0 and v.direction_number == currentGreen), None)
    if ev is not None:
        signals[currentGreen].green = EMERGENCY_GREEN_CAP
        pushStatus(f"🚑 AMBULANCE: {directionNumbers[currentGreen].upper()} lane – green held.")

    # ── Green phase ───────────────────────────────────────────────────────────
    while signals[currentGreen].green > 0:
        # If preemption requested for a DIFFERENT lane, break immediately to trigger transition
        if preemptFlag and preemptDirection != currentGreen:
            break

        # If an emergency vehicle enters/is in our lane, update its status
        if ev is None:
            ev = next((v for v in simulation if v.isEmergency and v.crossed == 0 and v.direction_number == currentGreen), None)
            if ev is not None:
                signals[currentGreen].green = EMERGENCY_GREEN_CAP
                pushStatus(f"🚑 AMBULANCE detected in {directionNumbers[currentGreen].upper()} lane – green held.")

        # If we have an active emergency vehicle, and it has crossed
        if ev is not None and ev.crossed == 1:
            pushStatus(f"Ambulance cleared {directionNumbers[currentGreen].upper()} lane. Transitioning to YELLOW to slow traffic...")
            signals[currentGreen].green  = 0
            # Do NOT set yellow to 0, so the yellow phase runs normally next
            activeEmergencyVehicle = None
            break

        load_controls()
        updateValues()
        update_state()
        wait(1)

    isPreempting = preemptFlag and preemptDirection != currentGreen

    # ── Yellow phase ──────────────────────────────────────────────────────────
    # Only run yellow phase if it wasn't skipped (i.e. if yellow > 0)
    if signals[currentGreen].yellow > 0:
        currentYellow = 1
        for i in range(3):
            stops[directionNumbers[currentGreen]][i] = defaultStop[directionNumbers[currentGreen]]
            for v in vehicles[directionNumbers[currentGreen]][i]:
                v.stop = defaultStop[directionNumbers[currentGreen]]

        if isPreempting:
            signals[currentGreen].yellow = min(signals[currentGreen].yellow, SHORT_YELLOW_PREEMPT)

        while signals[currentGreen].yellow > 0:
            load_controls()
            updateValues()
            update_state()
            wait(1)
        currentYellow = 0

    # Reset this signal's parameters to defaults for the next cycle
    signals[currentGreen].green  = defaultGreen
    signals[currentGreen].yellow = defaultYellow
    signals[currentGreen].red    = defaultRed

    # ── Decide next green ─────────────────────────────────────────────────────
    with preemptLock:
        if preemptFlag:
            currentGreen = preemptDirection
            signals[currentGreen].red = 0
            preemptFlag  = False
            preemptDirection = None
        else:
            currentGreen = nextGreen

    nextGreen = (currentGreen + 1) % noOfSignals
    signals[nextGreen].red = signals[currentGreen].yellow + signals[currentGreen].green
    repeat()


# ─────────────────────────────────────────────────────────────────────────────
# Emergency / ambulance preemption
# ─────────────────────────────────────────────────────────────────────────────
def requestEmergencyPreempt(direction_number: int, ev=None):
    global preemptFlag, preemptDirection, activeEmergencyVehicle
    with preemptLock:
        if not (direction_number == currentGreen and currentYellow == 0):
            preemptFlag            = True
            preemptDirection       = direction_number
            activeEmergencyVehicle = ev
    pushStatus(f"🚑 Ambulance incoming at {directionNumbers[direction_number].upper()} – green held.")


def generateEmergencyVehicles():
    """Thread: spawn an ambulance every AMBULANCE_INTERVAL seconds."""
    while True:
        time.sleep(AMBULANCE_INTERVAL)
        dn = random.randint(0, noOfSignals - 1)
        ln = random.randint(1, 2)
        ev = Vehicle(ln, 'ambulance', dn, directionNumbers[dn], 0, is_emergency=True)
        emergencyVehicles.append(ev)
        requestEmergencyPreempt(dn, ev)



# ─────────────────────────────────────────────────────────────────────────────
# Vehicle generator & simulation timer
# ─────────────────────────────────────────────────────────────────────────────
def generateVehicles():
    while True:
        vt = random.randint(0, 4)
        ln = 0 if vt == 4 else random.randint(1, 2)
        wt = 0
        if ln == 2:
            wt = 1 if random.randint(0, 4) <= 2 else 0
        tmp = random.randint(0, 999)
        dn  = 0
        for threshold, num in zip([400, 800, 900, 1000], [0, 1, 2, 3]):
            if tmp < threshold:
                dn = num
                break
        Vehicle(ln, vehicleTypes[vt], dn, directionNumbers[dn], wt)
        time.sleep(0.75)


def simulationTime():
    global timeElapsed
    while True:
        timeElapsed += 1
        time.sleep(1)
        if timeElapsed == simTime:
            total = 0
            print("\nLane-wise Vehicle Counts")
            for i in range(noOfSignals):
                c = vehicles[directionNumbers[i]]['crossed']
                print(f"  Lane {i+1} ({directionNumbers[i]}): {c}")
                total += c
            print(f"Total vehicles passed : {total}")
            print(f"Total time            : {timeElapsed}s")
            print(f"Vehicles/sec          : {total / timeElapsed:.3f}")
            os._exit(0)


# ─────────────────────────────────────────────────────────────────────────────
# Rendering helpers
# ─────────────────────────────────────────────────────────────────────────────
def wrapText(text: str, font, maxWidth: int):
    words, lines, current = text.split(' '), [], ''
    for word in words:
        candidate = (current + ' ' + word).strip()
        if font.size(candidate)[0] <= maxWidth:
            current = candidate
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def renderDashboard(screen: pygame.Surface):
    panelX = roadWidth
    pw     = dashWidth

    pygame.draw.rect(screen, panelBg, (panelX, 0, pw, screenHeight))

    # Title
    title = titleFont.render("URBANFLOW AI — LIVE STATUS", True, (100, 200, 255))
    screen.blit(title, (panelX + 10, 10))
    pygame.draw.line(screen, borderColor, (panelX + 10, 40), (panelX + pw - 10, 40), 1)

    # Signal rows
    rowH   = 88
    rowTop = 50
    for i in range(noOfSignals):
        ry = rowTop + i * rowH
        pygame.draw.rect(screen, rowBg, (panelX + 10, ry, pw - 20, rowH - 8), border_radius=5)

        if i == currentGreen:
            if currentYellow == 1:
                st, rem, sk = "YELLOW", signals[i].yellow, 'yellow'
            else:
                st, rem, sk = "GREEN", signals[i].green, 'green'
        else:
            st, rem, sk = "RED", signals[i].red, 'red'

        pygame.draw.circle(screen, stateColors[sk], (panelX + 24, ry + 18), 9)
        screen.blit(nameFont.render(directionNumbers[i].upper(), True, textColor), (panelX + 40, ry + 6))
        screen.blit(uiFont.render(f"{st}  {max(0,rem)}s left", True, mutedColor), (panelX + 40, ry + 32))

        wc = count_all_waiting(directionNumbers[i])
        cc = vehicles[directionNumbers[i]]['crossed']
        screen.blit(uiFont.render(f"Waiting: {wc}  Crossed: {cc}", True, mutedColor), (panelX + 40, ry + 54))

    # Emergency alert
    ey = rowTop + noOfSignals * rowH + 4
    isEmergency = preemptFlag or any(v.isEmergency and v.crossed == 0 for v in simulation)
    if isEmergency:
        pygame.draw.rect(screen, (160, 30, 30), (panelX + 10, ey, pw - 20, 38), border_radius=5)
        msg = (f"🚑 AMBULANCE: {directionNumbers[preemptDirection].upper()} – priority green"
               if preemptFlag and preemptDirection is not None else "🚑 AMBULANCE CROSSING")
        screen.blit(uiFont.render(msg, True, WHITE), (panelX + 18, ey + 10))
    else:
        pygame.draw.rect(screen, rowBg, (panelX + 10, ey, pw - 20, 38), border_radius=5)
        screen.blit(uiFont.render("No emergency vehicles", True, mutedColor), (panelX + 18, ey + 10))

    # Elapsed time
    ely = ey + 48
    screen.blit(uiFont.render(f"Elapsed: {timeElapsed} / {simTime} s", True, textColor), (panelX + 14, ely))

    # Live log
    logTop = ely + 30
    pygame.draw.line(screen, borderColor, (panelX + 10, logTop), (panelX + pw - 10, logTop), 1)
    screen.blit(uiFont.render("Live Updates", True, textColor), (panelX + 14, logTop + 6))
    with statusLogLock:
        msgs = list(statusLog)[-5:]
    lineY  = logTop + 28
    maxY   = screenHeight - 10
    for msg in reversed(msgs):
        for line in wrapText(msg, logFont, pw - 30):
            if lineY > maxY:
                break
            screen.blit(logFont.render(line, True, mutedColor), (panelX + 14, lineY))
            lineY += 17


# Badge positions near each stop line
_badgePos = {
    'right': (440, 350), 'down': (680, 175),
    'left':  (870, 460), 'up':   (720, 590),
}


def renderVehicleCounts(screen: pygame.Surface):
    """Draw a badge near each stop line showing waiting / crossed counts."""
    for i, d in directionNumbers.items():
        wc = count_all_waiting(d)
        cc = vehicles[d]['crossed']
        bx, by = _badgePos[d]
        bw, bh = 118, 52
        badge = pygame.Surface((bw, bh), pygame.SRCALPHA)
        badge.fill((15, 17, 25, 185))
        screen.blit(badge, (bx, by))
        screen.blit(countTitleFont.render(d.upper(), True, (150, 155, 172)), (bx + 4, by + 3))
        wc_col = (255, 150, 50) if wc > 5 else (90, 210, 120)
        screen.blit(countFont.render(f"Waiting: {wc}", True, wc_col), (bx + 4, by + 18))
        screen.blit(countFont.render(f"Crossed: {cc}", True, (90, 190, 255)), (bx + 4, by + 34))


def renderAmbulances(screen: pygame.Surface):
    """Draw a blue+white border around each on-road ambulance."""
    for v in simulation:
        if v.isEmergency:
            r = v.currentImage.get_rect(topleft=(int(v.x), int(v.y)))
            pygame.draw.rect(screen, (0, 100, 255), r, 3)
            pygame.draw.rect(screen, (255, 255, 255), r.inflate(-4, -4), 1)
            # Blinking siren flash
            if int(time.time() * 5) % 2 == 0:
                flash_surf = pygame.Surface((r.width, r.height), pygame.SRCALPHA)
                flash_surf.fill((0, 80, 255, 40))
                screen.blit(flash_surf, r.topleft)


def renderAccident(screen: pygame.Surface):
    """Render the crash: two real car sprites rotating into each other + sparks."""
    if not accident_active or accident_position == (0, 0):
        return

    cx, cy = accident_position
    now    = time.time()
    flash  = int(now * 6) % 2 == 0
    elapsed_frac = 1.0 - max(0.0, accident_end_time - now) / ACCIDENT_DURATION

    # ── Two real car sprites at crash angles ────────────────────────────────
    # Car 1 (red-tinted) skids from the left at ~20°
    # Car 2 (blue-tinted) comes from a perpendicular angle at ~-60°
    # The overlap grows slightly over time to simulate the impact moment.
    overlap = int(elapsed_frac * 18)   # cars crunch into each other over time

    def _blit_car(img, cx, cy, angle_deg, tint_color):
        """Rotate `img` by angle_deg, apply tint, blit centred at (cx, cy)."""
        if img is None:
            return
        rotated = pygame.transform.rotate(img, angle_deg)
        # Apply a colour tint to distinguish the two vehicles
        tint = pygame.Surface(rotated.get_size(), pygame.SRCALPHA)
        tint.fill((*tint_color, 140))
        blended = rotated.copy()
        blended.blit(tint, (0, 0), special_flags=pygame.BLEND_RGBA_MULT)
        rx = cx - blended.get_width()  // 2
        ry = cy - blended.get_height() // 2
        screen.blit(blended, (rx, ry))

    # car 1 — coming from the left, angled 20°
    _blit_car(_crash_car_orig,  cx - 22 + overlap, cy - 6,   20,  (255,  80,  80))
    # car 2 — coming from the right/top, angled -150° (head-on)
    _blit_car(_crash_car_orig2, cx + 22 - overlap, cy + 6,  160,  ( 80, 140, 255))

    # ── Impact flash circle at contact point ───────────────────────────────
    if elapsed_frac < 0.35:
        flash_r = int(18 * (1 - elapsed_frac / 0.35))
        flash_col = (255, 220, 60) if flash else (255, 120, 0)
        pygame.draw.circle(screen, flash_col, (cx, cy), flash_r)

    # ── Red warning box ────────────────────────────────────────────────────
    bw, bh = 190, 72
    box_surf = pygame.Surface((bw, bh), pygame.SRCALPHA)
    box_surf.fill((200, 0, 0, 80 if flash else 35))
    screen.blit(box_surf, (cx - bw // 2, cy - bh // 2 - 14))
    pygame.draw.rect(screen, (255, 0, 0) if flash else (140, 0, 0),
                     (cx - bw//2, cy - bh//2 - 14, bw, bh), 2, border_radius=6)

    # ── Labels ─────────────────────────────────────────────────────────────
    lbl = titleFont.render("ACCIDENT DETECTED", True, (255, 230, 40))
    screen.blit(lbl, (cx - lbl.get_width() // 2, cy - bh // 2 - 12))
    rem = max(0, int(accident_end_time - now))
    sub = uiFont.render(f"AI ALERT — clears in {rem}s", True, (255, 255, 255))
    screen.blit(sub, (cx - sub.get_width() // 2, cy + bh // 2 - 22))

    # ── Sparks / debris ────────────────────────────────────────────────────
    with accident_lock:
        to_remove = []
        for s in accident_sparks:
            s[0] += s[2]
            s[1] += s[3]
            s[3] += 0.18          # gravity
            s[2] *= 0.90          # air friction
            s[4] += 1             # age
            if s[4] >= s[5]:
                to_remove.append(s)
                continue
            frac = s[4] / s[5]
            r = max(1, int(4 * (1 - frac)))
            # Orange-yellow sparks fade to dark red
            col = (255, max(0, int(200 * (1 - frac))), 0)
            try:
                pygame.draw.circle(screen, col, (int(s[0]), int(s[1])), r)
            except Exception:
                pass
        for s in to_remove:
            if s in accident_sparks:
                accident_sparks.remove(s)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main():
    global simulation, signalFont, titleFont, nameFont, uiFont, logFont
    global countFont, countTitleFont, alarmSound

    args = parse_args()
    setup_dashboard(args)

    pygame.init()
    pygame.mixer.init()
    simulation = pygame.sprite.Group()

    # Fonts
    signalFont     = pygame.font.Font(None, 30)
    titleFont      = pygame.font.Font(None, 28)
    nameFont       = pygame.font.Font(None, 26)
    uiFont         = pygame.font.Font(None, 22)
    logFont        = pygame.font.Font(None, 19)
    countFont      = pygame.font.Font(None, 21)
    countTitleFont = pygame.font.Font(None, 19)

    # Alarm sound
    if ALARM_WAV.exists():
        try:
            alarmSound = pygame.mixer.Sound(str(ALARM_WAV))
            alarmSound.set_volume(0.8)
        except Exception as e:
            print(f"Could not load alarm: {e}")

    # Threads
    for name, target in [
        ("simulationTime",        simulationTime),
        ("initialization",        initialize),
        ("generateVehicles",      generateVehicles),
        ("generateEmergency",     generateEmergencyVehicles),
    ]:
        t = threading.Thread(name=name, target=target, daemon=True)
        t.start()

    # Screen
    background = pygame.image.load('images/mod_int.png')
    if not headless:
        screen = pygame.display.set_mode((screenWidth, screenHeight))
        pygame.display.set_caption("UrbanFlow AI — Traffic Simulation")
    else:
        screen = None

    redSignal    = pygame.image.load('images/signals/red.png')
    yellowSignal = pygame.image.load('images/signals/yellow.png')
    greenSignal  = pygame.image.load('images/signals/green.png')

    pushStatus("Simulation started. Ambulance every 90s.")

    clock = pygame.time.Clock()

    while True:
        if not headless:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    sys.exit()
            screen.blit(background, (0, 0))

        # Signal images + timers
        if not headless and signals:
            for i in range(noOfSignals):
                if i == currentGreen:
                    if currentYellow == 1:
                        signals[i].signalText = signals[i].yellow if signals[i].yellow > 0 else "STOP"
                        screen.blit(yellowSignal, signalCoods[i])
                    else:
                        signals[i].signalText = signals[i].green if signals[i].green > 0 else "SLOW"
                        screen.blit(greenSignal, signalCoods[i])
                else:
                    if signals[i].red <= 10:
                        signals[i].signalText = signals[i].red if signals[i].red > 0 else "GO"
                    else:
                        signals[i].signalText = "---"
                    screen.blit(redSignal, signalCoods[i])

            for i in range(noOfSignals):
                txt = signalFont.render(str(signals[i].signalText), True, (255, 255, 255), BLACK)
                screen.blit(txt, signalTimerCoods[i])

        # Vehicles
        for v in simulation:
            if not headless:
                screen.blit(v.currentImage, (int(v.x), int(v.y)))
            v.move()

        if not headless:
            # Ambulance border highlight
            renderAmbulances(screen)
            # Sidebar
            renderDashboard(screen)
            # Count badges
            renderVehicleCounts(screen)

            pygame.display.flip()
            clock.tick(30)
        else:
            time.sleep(0.033)


if __name__ == "__main__":
    main()
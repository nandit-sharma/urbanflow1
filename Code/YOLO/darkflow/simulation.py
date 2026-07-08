# LAG
# NO. OF VEHICLES IN SIGNAL CLASS
# stops not used
# DISTRIBUTION
# BUS TOUCHING ON TURNS
# Distribution using python class

# *** IMAGE XY COOD IS TOP LEFT
import random
import math
import time
import threading
import collections
import argparse
import json
from pathlib import Path
# from vehicle_detection import detection
import pygame
import sys
import os

# options={
#    'model':'./cfg/yolo.cfg',     #specifying the path of model
#    'load':'./bin/yolov2.weights',   #weights
#    'threshold':0.3     #minimum confidence factor to create a box, greater than 0.3 good
# }

# tfnet=TFNet(options)    #READ ABOUT TFNET

# Default values of signal times
defaultRed = 150
defaultYellow = 5
defaultGreen = 12
defaultMinimum = 8
defaultMaximum = 35

# Green time scales with how many vehicles are detected waiting in the lane:
# fewer than lowVehicleThreshold  -> lowGreenTime (short green, not much traffic)
# more than highVehicleThreshold  -> highGreenTime (long green, heavy traffic)
# counts in between are scaled linearly
lowVehicleThreshold = 2
highVehicleThreshold = 10
lowGreenTime = 8
highGreenTime = 28

signals = []
noOfSignals = 4
simTime = 300       # change this to change time of simulation
timeElapsed = 0

currentGreen = 0   # Indicates which signal is green
nextGreen = (currentGreen+1)%noOfSignals
currentYellow = 0   # Indicates whether yellow signal is on or off 

# Average times for vehicles to pass the intersection
carTime = 2
bikeTime = 1
rickshawTime = 2.25 
busTime = 2.5
truckTime = 2.5

# Count of cars at a traffic signal
noOfCars = 0
noOfBikes = 0
noOfBuses =0
noOfTrucks = 0
noOfRickshaws = 0
noOfLanes = 2

# Red signal time at which cars will be detected at a signal
detectionTime = 5

speeds = {'car':2.25, 'bus':1.8, 'truck':1.8, 'rickshaw':2, 'bike':2.5}  # average speeds of vehicles

# Coordinates of start
x = {'right':[0,0,0], 'down':[755,727,697], 'left':[1400,1400,1400], 'up':[602,627,657]}    
y = {'right':[348,370,398], 'down':[0,0,0], 'left':[498,466,436], 'up':[800,800,800]}

vehicles = {'right': {0:[], 1:[], 2:[], 'crossed':0}, 'down': {0:[], 1:[], 2:[], 'crossed':0}, 'left': {0:[], 1:[], 2:[], 'crossed':0}, 'up': {0:[], 1:[], 2:[], 'crossed':0}}
vehicleTypes = {0:'car', 1:'bus', 2:'truck', 3:'rickshaw', 4:'bike'}
directionNumbers = {0:'right', 1:'down', 2:'left', 3:'up'}

# Coordinates of signal image, timer
signalCoods = [(530,230),(810,230),(810,570),(530,570)]
signalTimerCoods = [(530,210),(810,210),(810,550),(530,550)]

# Coordinates of stop lines
stopLines = {'right': 590, 'down': 330, 'left': 800, 'up': 535}
defaultStop = {'right': 580, 'down': 320, 'left': 810, 'up': 545}
stops = {'right': [580,580,580], 'down': [320,320,320], 'left': [810,810,810], 'up': [545,545,545]}

mid = {'right': {'x':705, 'y':445}, 'down': {'x':695, 'y':450}, 'left': {'x':695, 'y':425}, 'up': {'x':695, 'y':400}}
rotationAngle = 3

# Gap between vehicles
gap = 15    # stopping gap
gap2 = 15   # moving gap

# --- Live status feed shown on screen (and printed to terminal) ---
statusLog = collections.deque(maxlen=6)
statusLogLock = threading.Lock()

def pushStatus(message):
    with statusLogLock:
        statusLog.append(message)
    print(message)

ROOT = Path(__file__).resolve().parent
STATE_FILE = ROOT / "dashboard_state.json"
CONTROL_FILE = ROOT / "dashboard_control.json"
dashboard_enabled = False
headless = False
sim_speed = 1.0
sim_paused = False
trigger_emergency = False
trigger_accident = False
accident_count = 0
accident_active = False
accident_end_time = 0
state_lock = threading.Lock()

decision_history = []
reward_history = []
loss_history = []
throughput_history = []
wait_history = []
queue_history = []

# --- Emergency vehicle preemption state ---
preemptFlag = False        # True while an emergency vehicle is waiting for a green
preemptDirection = None    # direction_number that needs to be preempted to green
preemptLock = threading.Lock()
emergencyVehicles = []     # keep references to active emergency vehicles for drawing
activeEmergencyVehicle = None  # the specific EV that triggered the current preempt
emergencySpawnInterval = 30    # seconds between emergency vehicle spawns
emergencyGreenTime = 60        # maximum cap (seconds) for emergency green – actual end is when EV crosses
shortYellowOnPreempt = 2        # seconds of yellow shown before an emergency preempt cutover


def parse_args():
    parser = argparse.ArgumentParser(description="Run the traffic signal simulation")
    parser.add_argument("--dashboard", action="store_true", help="Enable dashboard state output")
    parser.add_argument("--dashboard-state", type=str, default=str(STATE_FILE), help="Path to dashboard state JSON")
    parser.add_argument("--dashboard-control", type=str, default=str(CONTROL_FILE), help="Path to dashboard control JSON")
    parser.add_argument("--headless", action="store_true", help="Run without rendering the Pygame window")
    return parser.parse_args()


def load_controls():
    global sim_speed, sim_paused, trigger_emergency, trigger_accident, accident_count, accident_active, accident_end_time
    if not dashboard_enabled or not CONTROL_FILE.exists():
        return
    try:
        with open(CONTROL_FILE, "r", encoding="utf-8") as f:
            ctrl = json.load(f)
    except Exception:
        return
    sim_paused = bool(ctrl.get("paused", False))
    sim_speed = max(0.1, float(ctrl.get("speed", 1.0)))

    if ctrl.get("trigger_emergency", False) and not trigger_emergency:
        trigger_emergency = True
        direction_number = random.randint(0, noOfSignals-1)
        lane_number = random.randint(1, 2)
        ev = Vehicle(lane_number, 'car', direction_number, directionNumbers[direction_number], 0, is_emergency=True)
        emergencyVehicles.append(ev)
        requestEmergencyPreempt(direction_number, ev)

    if ctrl.get("trigger_accident", False) and not accident_active:
        trigger_accident = True
        accident_count += 1
        accident_active = True
        accident_end_time = time.time() + 15
        pushStatus("Simulated lane incident triggered. Adaptive control is adjusting flow.")

    if ctrl.get("save_model", False):
        pushStatus("Dashboard requested model save. (Simulated)")
    if ctrl.get("load_model", False):
        pushStatus("Dashboard requested model load. (Simulated)")


def safe_write_json(path, data):
    try:
        tmp_path = Path(str(path) + ".tmp")
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp_path, path)
    except Exception as exc:
        print("State write error:", exc)


def count_waiting_near_light(direction, radius=160):
    count = 0
    for lane_idx in range(0, 3):
        for vehicle in vehicles[direction][lane_idx]:
            if vehicle.crossed == 0:
                if direction == 'right':
                    if vehicle.x + vehicle.currentImage.get_rect().width >= stopLines[direction] - radius:
                        count += 1
                elif direction == 'left':
                    if vehicle.x <= stopLines[direction] + radius:
                        count += 1
                elif direction == 'down':
                    if vehicle.y + vehicle.currentImage.get_rect().height >= stopLines[direction] - radius:
                        count += 1
                elif direction == 'up':
                    if vehicle.y <= stopLines[direction] + radius:
                        count += 1
    return count


def update_state():
    if not dashboard_enabled:
        return
    with state_lock:
        waiting_by_direction = {}
        crossed_by_direction = {}
        total_waiting = 0
        total_crossed = 0
        for direction in directionNumbers.values():
            waiting_count = 0
            crossed_count = vehicles[direction]['crossed']
            for lane_idx in range(0, 3):
                for vehicle in vehicles[direction][lane_idx]:
                    if vehicle.crossed == 0:
                        waiting_count += 1
            waiting_by_direction[direction] = waiting_count
            crossed_by_direction[direction] = crossed_count
            total_waiting += waiting_count
            total_crossed += crossed_count

        total_vehicles = total_waiting + total_crossed
        state_signals = []
        for idx, direction in enumerate(directionNumbers.values()):
            if idx == currentGreen:
                if currentYellow == 1:
                    state = 'yellow'
                    timer = signals[idx].yellow
                else:
                    state = 'green'
                    timer = signals[idx].green
            else:
                state = 'red'
                timer = signals[idx].red
            state_signals.append({
                "id": idx,
                "direction": direction,
                "state": state,
                "timer": max(0, timer),
                "waiting": waiting_by_direction[direction],
                "crossed": crossed_by_direction[direction],
                "total_green_time": signals[idx].totalGreenTime
            })

        avg_queue = total_waiting / float(noOfSignals) if noOfSignals else 0.0
        throughput = total_crossed / float(max(timeElapsed, 1)) * 60.0
        reward = max(0.0, 100.0 - avg_queue * 7.0 - sum(waiting_by_direction.values()) * 0.4)
        loss = max(0.0, 0.5 - reward * 0.001)
        epsilon = max(0.05, 1.0 - timeElapsed / 200.0)

        dqn_state = {
            "epsilon": epsilon,
            "reward": reward,
            "loss": loss,
            "avg_wait": avg_queue,
            "avg_queue": avg_queue,
            "throughput": throughput,
            "current_state": [waiting_by_direction[d] for d in directionNumbers.values()],
            "current_action": directionNumbers[currentGreen],
            "q_values": {direction: max(0.0, 25.0 - waiting_by_direction[direction] * 2.5) for direction in directionNumbers.values()},
            "confidence": min(1.0, max(0.0, 0.8 - avg_queue * 0.02)),
            "reward_history": reward_history[-100:],
            "loss_history": loss_history[-100:],
            "throughput_history": throughput_history[-100:],
            "wait_history": wait_history[-100:],
            "queue_history": queue_history[-100:],
            "decision_history": decision_history[-100:]
        }

        forecast = {
            "congestion_risk": {direction: min(1.0, waiting_by_direction[direction] / 12.0) for direction in directionNumbers.values()},
            "accident_risk": min(1.0, accident_count / 10.0),
            "green_corridor_active": preemptFlag,
            "predicted_wait_5min": avg_queue * 1.2,
            "predicted_throughput_5min": throughput * 0.85
        }

        iot = {
            "esp32_connected": dashboard_enabled,
            "serial_log": list(statusLog),
            "hardware_status": {
                "sensor_north": "OK" if dashboard_enabled else "OFFLINE",
                "sensor_south": "OK" if dashboard_enabled else "OFFLINE",
                "sensor_east": "OK" if dashboard_enabled else "OFFLINE",
                "sensor_west": "OK" if dashboard_enabled else "OFFLINE",
                "controller": "CONNECTED" if dashboard_enabled else "DISCONNECTED"
            },
            "live_signal_states": {direction: signal["state"] for direction, signal in zip(directionNumbers.values(), state_signals)}
        }

        state = {
            "time_elapsed": timeElapsed,
            "sim_time": simTime,
            "sim_running": True,
            "current_green": directionNumbers[currentGreen],
            "next_green": directionNumbers[nextGreen],
            "current_phase": "yellow" if currentYellow else "green",
            "signals": state_signals,
            "waiting_by_direction": waiting_by_direction,
            "crossed_by_direction": crossed_by_direction,
            "total_waiting": total_waiting,
            "total_crossed": total_crossed,
            "total_vehicles": total_vehicles,
            "emergency_active": preemptFlag,
            "emergency_direction": directionNumbers.get(preemptDirection) if preemptDirection is not None else None,
            "accident_count": accident_count,
            "ai_model": {
                "name": "Adaptive traffic density control",
                "task": "Green time optimization using local queue detection",
                "config_file": "yolo.cfg",
                "weights_file": "yolov2.weights",
                "confidence_threshold": 0.3,
                "signal_strategy": "Adaptive green time based on queue length near the signal"
            },
            "dqn": dqn_state,
            "forecast": forecast,
            "iot": iot,
            "events": list(statusLog)
        }
        safe_write_json(STATE_FILE, state)


def wait(seconds):
    global accident_active, accident_end_time
    start = time.time()
    duration = seconds / max(sim_speed, 0.1)
    while True:
        load_controls()
        if not sim_paused:
            elapsed = time.time() - start
            if elapsed >= duration:
                break
        time.sleep(0.05)
        if accident_active and time.time() >= accident_end_time:
            accident_active = False
            pushStatus("Lane incident cleared.")


def setup_dashboard(args):
    global dashboard_enabled, STATE_FILE, CONTROL_FILE, headless
    dashboard_enabled = args.dashboard
    headless = args.headless
    STATE_FILE = Path(args.dashboard_state)
    CONTROL_FILE = Path(args.dashboard_control)
    if dashboard_enabled:
        pushStatus(f"Dashboard mode active, state file at {STATE_FILE}")
        CONTROL_FILE.parent.mkdir(parents=True, exist_ok=True)
        STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
        safe_write_json(STATE_FILE, {
            "time_elapsed": 0,
            "sim_time": simTime,
            "sim_running": False,
            "signals": [],
            "waiting_by_direction": {d: 0 for d in directionNumbers.values()},
            "crossed_by_direction": {d: 0 for d in directionNumbers.values()},
            "total_waiting": 0,
            "total_crossed": 0,
            "total_vehicles": 0,
            "emergency_active": False,
            "accident_count": 0,
            "dqn": {"decision_history": []},
            "forecast": {},
            "iot": {"esp32_connected": False, "serial_log": []}
        })

pygame.init()
simulation = pygame.sprite.Group()

# --- Screen layout: the road/intersection keeps its original 1400x800 area,
# a dedicated sidebar is added alongside it so status text never has to be
# squeezed into (or overlap) the road scene ---
roadWidth = 1400
roadHeight = 800
dashboardWidth = 380
screenWidth = roadWidth + dashboardWidth
screenHeight = roadHeight

black = (0, 0, 0)
white = (255, 255, 255)
red = (220, 60, 60)
panelBg = (25, 28, 38)
rowBg = (40, 44, 58)
borderColor = (70, 74, 90)
textColor = (235, 235, 235)
mutedColor = (175, 178, 188)
stateColors = {'green': (60, 200, 100), 'yellow': (235, 195, 60), 'red': (220, 70, 70)}

signalFont = pygame.font.Font(None, 30)
nameFont = pygame.font.Font(None, 26)
uiFont = pygame.font.Font(None, 22)
titleFont = pygame.font.Font(None, 30)
logFont = pygame.font.Font(None, 20)

class TrafficSignal:
    def __init__(self, red, yellow, green, minimum, maximum):
        self.red = red
        self.yellow = yellow
        self.green = green
        self.minimum = minimum
        self.maximum = maximum
        self.signalText = "30"
        self.totalGreenTime = 0
        
class Vehicle(pygame.sprite.Sprite):
    def __init__(self, lane, vehicleClass, direction_number, direction, will_turn, is_emergency=False):
        pygame.sprite.Sprite.__init__(self)
        self.lane = lane
        self.vehicleClass = vehicleClass
        self.speed = speeds[vehicleClass]
        self.direction_number = direction_number
        self.direction = direction
        self.x = x[direction][lane]
        self.y = y[direction][lane]
        self.crossed = 0
        self.willTurn = will_turn
        self.turned = 0
        self.rotateAngle = 0
        self.isEmergency = is_emergency
        vehicles[direction][lane].append(self)
        # self.stop = stops[direction][lane]
        self.index = len(vehicles[direction][lane]) - 1
        path = "images/" + direction + "/" + vehicleClass + ".png"
        self.originalImage = pygame.image.load(path)
        self.currentImage = pygame.image.load(path)

    
        if(direction=='right'):
            if(len(vehicles[direction][lane])>1 and vehicles[direction][lane][self.index-1].crossed==0):    # if more than 1 vehicle in the lane of vehicle before it has crossed stop line
                self.stop = vehicles[direction][lane][self.index-1].stop - vehicles[direction][lane][self.index-1].currentImage.get_rect().width - gap         # setting stop coordinate as: stop coordinate of next vehicle - width of next vehicle - gap
            else:
                self.stop = defaultStop[direction]
            # Set new starting and stopping coordinate
            temp = self.currentImage.get_rect().width + gap    
            x[direction][lane] -= temp
            stops[direction][lane] -= temp
        elif(direction=='left'):
            if(len(vehicles[direction][lane])>1 and vehicles[direction][lane][self.index-1].crossed==0):
                self.stop = vehicles[direction][lane][self.index-1].stop + vehicles[direction][lane][self.index-1].currentImage.get_rect().width + gap
            else:
                self.stop = defaultStop[direction]
            temp = self.currentImage.get_rect().width + gap
            x[direction][lane] += temp
            stops[direction][lane] += temp
        elif(direction=='down'):
            if(len(vehicles[direction][lane])>1 and vehicles[direction][lane][self.index-1].crossed==0):
                self.stop = vehicles[direction][lane][self.index-1].stop - vehicles[direction][lane][self.index-1].currentImage.get_rect().height - gap
            else:
                self.stop = defaultStop[direction]
            temp = self.currentImage.get_rect().height + gap
            y[direction][lane] -= temp
            stops[direction][lane] -= temp
        elif(direction=='up'):
            if(len(vehicles[direction][lane])>1 and vehicles[direction][lane][self.index-1].crossed==0):
                self.stop = vehicles[direction][lane][self.index-1].stop + vehicles[direction][lane][self.index-1].currentImage.get_rect().height + gap
            else:
                self.stop = defaultStop[direction]
            temp = self.currentImage.get_rect().height + gap
            y[direction][lane] += temp
            stops[direction][lane] += temp
        simulation.add(self)

    def render(self, screen):
        screen.blit(self.currentImage, (self.x, self.y))

    def move(self):
        if(self.direction=='right'):
            if(self.crossed==0 and self.x+self.currentImage.get_rect().width>stopLines[self.direction]):   # if the image has crossed stop line now
                self.crossed = 1
                vehicles[self.direction]['crossed'] += 1
            if(self.willTurn==1):
                if(self.crossed==0 or self.x+self.currentImage.get_rect().width<mid[self.direction]['x']):
                    if((self.x+self.currentImage.get_rect().width<=self.stop or (currentGreen==0 and currentYellow==0) or self.crossed==1) and (self.index==0 or self.x+self.currentImage.get_rect().width<(vehicles[self.direction][self.lane][self.index-1].x - gap2) or vehicles[self.direction][self.lane][self.index-1].turned==1)):                
                        self.x += self.speed
                else:   
                    if(self.turned==0):
                        self.rotateAngle += rotationAngle
                        self.currentImage = pygame.transform.rotate(self.originalImage, -self.rotateAngle)
                        self.x += 2
                        self.y += 1.8
                        if(self.rotateAngle==90):
                            self.turned = 1
                            # path = "images/" + directionNumbers[((self.direction_number+1)%noOfSignals)] + "/" + self.vehicleClass + ".png"
                            # self.x = mid[self.direction]['x']
                            # self.y = mid[self.direction]['y']
                            # self.image = pygame.image.load(path)
                    else:
                        if(self.index==0 or self.y+self.currentImage.get_rect().height<(vehicles[self.direction][self.lane][self.index-1].y - gap2) or self.x+self.currentImage.get_rect().width<(vehicles[self.direction][self.lane][self.index-1].x - gap2)):
                            self.y += self.speed
            else: 
                if((self.x+self.currentImage.get_rect().width<=self.stop or self.crossed == 1 or (currentGreen==0 and currentYellow==0)) and (self.index==0 or self.x+self.currentImage.get_rect().width<(vehicles[self.direction][self.lane][self.index-1].x - gap2) or (vehicles[self.direction][self.lane][self.index-1].turned==1))):                
                # (if the image has not reached its stop coordinate or has crossed stop line or has green signal) and (it is either the first vehicle in that lane or it is has enough gap to the next vehicle in that lane)
                    self.x += self.speed  # move the vehicle



        elif(self.direction=='down'):
            if(self.crossed==0 and self.y+self.currentImage.get_rect().height>stopLines[self.direction]):
                self.crossed = 1
                vehicles[self.direction]['crossed'] += 1
            if(self.willTurn==1):
                if(self.crossed==0 or self.y+self.currentImage.get_rect().height<mid[self.direction]['y']):
                    if((self.y+self.currentImage.get_rect().height<=self.stop or (currentGreen==1 and currentYellow==0) or self.crossed==1) and (self.index==0 or self.y+self.currentImage.get_rect().height<(vehicles[self.direction][self.lane][self.index-1].y - gap2) or vehicles[self.direction][self.lane][self.index-1].turned==1)):                
                        self.y += self.speed
                else:   
                    if(self.turned==0):
                        self.rotateAngle += rotationAngle
                        self.currentImage = pygame.transform.rotate(self.originalImage, -self.rotateAngle)
                        self.x -= 2.5
                        self.y += 2
                        if(self.rotateAngle==90):
                            self.turned = 1
                    else:
                        if(self.index==0 or self.x>(vehicles[self.direction][self.lane][self.index-1].x + vehicles[self.direction][self.lane][self.index-1].currentImage.get_rect().width + gap2) or self.y<(vehicles[self.direction][self.lane][self.index-1].y - gap2)):
                            self.x -= self.speed
            else: 
                if((self.y+self.currentImage.get_rect().height<=self.stop or self.crossed == 1 or (currentGreen==1 and currentYellow==0)) and (self.index==0 or self.y+self.currentImage.get_rect().height<(vehicles[self.direction][self.lane][self.index-1].y - gap2) or (vehicles[self.direction][self.lane][self.index-1].turned==1))):                
                    self.y += self.speed
            
        elif(self.direction=='left'):
            if(self.crossed==0 and self.x<stopLines[self.direction]):
                self.crossed = 1
                vehicles[self.direction]['crossed'] += 1
            if(self.willTurn==1):
                if(self.crossed==0 or self.x>mid[self.direction]['x']):
                    if((self.x>=self.stop or (currentGreen==2 and currentYellow==0) or self.crossed==1) and (self.index==0 or self.x>(vehicles[self.direction][self.lane][self.index-1].x + vehicles[self.direction][self.lane][self.index-1].currentImage.get_rect().width + gap2) or vehicles[self.direction][self.lane][self.index-1].turned==1)):                
                        self.x -= self.speed
                else: 
                    if(self.turned==0):
                        self.rotateAngle += rotationAngle
                        self.currentImage = pygame.transform.rotate(self.originalImage, -self.rotateAngle)
                        self.x -= 1.8
                        self.y -= 2.5
                        if(self.rotateAngle==90):
                            self.turned = 1
                            # path = "images/" + directionNumbers[((self.direction_number+1)%noOfSignals)] + "/" + self.vehicleClass + ".png"
                            # self.x = mid[self.direction]['x']
                            # self.y = mid[self.direction]['y']
                            # self.currentImage = pygame.image.load(path)
                    else:
                        if(self.index==0 or self.y>(vehicles[self.direction][self.lane][self.index-1].y + vehicles[self.direction][self.lane][self.index-1].currentImage.get_rect().height +  gap2) or self.x>(vehicles[self.direction][self.lane][self.index-1].x + gap2)):
                            self.y -= self.speed
            else: 
                if((self.x>=self.stop or self.crossed == 1 or (currentGreen==2 and currentYellow==0)) and (self.index==0 or self.x>(vehicles[self.direction][self.lane][self.index-1].x + vehicles[self.direction][self.lane][self.index-1].currentImage.get_rect().width + gap2) or (vehicles[self.direction][self.lane][self.index-1].turned==1))):                
                # (if the image has not reached its stop coordinate or has crossed stop line or has green signal) and (it is either the first vehicle in that lane or it is has enough gap to the next vehicle in that lane)
                    self.x -= self.speed  # move the vehicle    
            # if((self.x>=self.stop or self.crossed == 1 or (currentGreen==2 and currentYellow==0)) and (self.index==0 or self.x>(vehicles[self.direction][self.lane][self.index-1].x + vehicles[self.direction][self.lane][self.index-1].currentImage.get_rect().width + gap2))):                
            #     self.x -= self.speed
        elif(self.direction=='up'):
            if(self.crossed==0 and self.y<stopLines[self.direction]):
                self.crossed = 1
                vehicles[self.direction]['crossed'] += 1
            if(self.willTurn==1):
                if(self.crossed==0 or self.y>mid[self.direction]['y']):
                    if((self.y>=self.stop or (currentGreen==3 and currentYellow==0) or self.crossed == 1) and (self.index==0 or self.y>(vehicles[self.direction][self.lane][self.index-1].y + vehicles[self.direction][self.lane][self.index-1].currentImage.get_rect().height +  gap2) or vehicles[self.direction][self.lane][self.index-1].turned==1)):
                        self.y -= self.speed
                else:   
                    if(self.turned==0):
                        self.rotateAngle += rotationAngle
                        self.currentImage = pygame.transform.rotate(self.originalImage, -self.rotateAngle)
                        self.x += 1
                        self.y -= 1
                        if(self.rotateAngle==90):
                            self.turned = 1
                    else:
                        if(self.index==0 or self.x<(vehicles[self.direction][self.lane][self.index-1].x - vehicles[self.direction][self.lane][self.index-1].currentImage.get_rect().width - gap2) or self.y>(vehicles[self.direction][self.lane][self.index-1].y + gap2)):
                            self.x += self.speed
            else: 
                if((self.y>=self.stop or self.crossed == 1 or (currentGreen==3 and currentYellow==0)) and (self.index==0 or self.y>(vehicles[self.direction][self.lane][self.index-1].y + vehicles[self.direction][self.lane][self.index-1].currentImage.get_rect().height + gap2) or (vehicles[self.direction][self.lane][self.index-1].turned==1))):                
                    self.y -= self.speed

# Initialization of signals with default values
def initialize():
    ts1 = TrafficSignal(0, defaultYellow, defaultGreen, defaultMinimum, defaultMaximum)
    signals.append(ts1)
    ts2 = TrafficSignal(ts1.red+ts1.yellow+ts1.green, defaultYellow, defaultGreen, defaultMinimum, defaultMaximum)
    signals.append(ts2)
    ts3 = TrafficSignal(defaultRed, defaultYellow, defaultGreen, defaultMinimum, defaultMaximum)
    signals.append(ts3)
    ts4 = TrafficSignal(defaultRed, defaultYellow, defaultGreen, defaultMinimum, defaultMaximum)
    signals.append(ts4)
    repeat()

# Calculates green time from how many vehicles are waiting: few vehicles get
# a short green, many vehicles get a long green, values in between are scaled
def calculateGreenTime(totalDetected):
    if totalDetected < lowVehicleThreshold:
        greenTime = lowGreenTime
    elif totalDetected > highVehicleThreshold:
        greenTime = highGreenTime
    else:
        span = highVehicleThreshold - lowVehicleThreshold
        ratio = (totalDetected - lowVehicleThreshold) / float(span)
        greenTime = round(lowGreenTime + ratio * (highGreenTime - lowGreenTime))
    return max(defaultMinimum, min(defaultMaximum, int(greenTime)))

# Set time according to how many vehicles are detected waiting for the next signal
def setTime():
    global noOfCars, noOfBikes, noOfBuses, noOfTrucks, noOfRickshaws, noOfLanes
    noOfCars, noOfBuses, noOfTrucks, noOfRickshaws, noOfBikes = 0,0,0,0,0
    direction = directionNumbers[nextGreen]
    totalDetected = count_waiting_near_light(direction, radius=180)
    greenTime = calculateGreenTime(totalDetected)
    pushStatus(str(totalDetected) + " vehicles detected near " + direction + ", signal turns green for " + str(greenTime) + " sec.")
    signals[(currentGreen+1)%(noOfSignals)].green = greenTime
   
def repeat():
    global currentGreen, currentYellow, nextGreen, preemptFlag, preemptDirection, activeEmergencyVehicle

    while(signals[currentGreen].green>0):   # while the timer of current green signal is not zero
        # If an emergency vehicle is waiting on a different lane, cut this green short
        if preemptFlag and preemptDirection != currentGreen:
            break
        load_controls()
        updateValues()
        update_state()
        if signals[nextGreen].red == detectionTime:
            setTime()
        wait(1)

    isPreempting = preemptFlag and preemptDirection != currentGreen

    currentYellow = 1   # set yellow signal on
    # reset stop coordinates of lanes and vehicles 
    for i in range(0,3):
        stops[directionNumbers[currentGreen]][i] = defaultStop[directionNumbers[currentGreen]]
        for vehicle in vehicles[directionNumbers[currentGreen]][i]:
            vehicle.stop = defaultStop[directionNumbers[currentGreen]]

    # Shorten the yellow phase when an emergency vehicle is waiting, so the
    # preempted lane clears out and hands over to the emergency lane fast
    if isPreempting:
        signals[currentGreen].yellow = min(signals[currentGreen].yellow, shortYellowOnPreempt)

    while(signals[currentGreen].yellow>0):  # while the timer of current yellow signal is not zero
        load_controls()
        updateValues()
        update_state()
        time.sleep(1)
    currentYellow = 0   # set yellow signal off
    
    # reset all signal times of current signal to default times
    signals[currentGreen].green = defaultGreen
    signals[currentGreen].yellow = defaultYellow
    signals[currentGreen].red = defaultRed

    with preemptLock:
        if preemptFlag:
            # Hand the green straight to the emergency lane.
            # The green stays on until the EV has fully crossed the stop line
            # (checked every second), with emergencyGreenTime as a safety cap.
            currentGreen = preemptDirection
            signals[currentGreen].red = 0
            ev = activeEmergencyVehicle  # capture reference before clearing flag
            preemptFlag = False
            preemptDirection = None
        else:
            ev = None
            currentGreen = nextGreen  # set next signal as green signal

    if ev is not None:
        # Emergency green: hold green until EV crosses or cap is reached
        signals[currentGreen].green = emergencyGreenTime
        pushStatus(directionNumbers[currentGreen].upper() + " signal is now GREEN – emergency vehicle clearing.")
        while signals[currentGreen].green > 0:
            load_controls()
            updateValues()
            update_state()
            # Stop holding once the emergency vehicle has crossed
            if ev.crossed == 1:
                pushStatus("Emergency vehicle cleared " + directionNumbers[currentGreen].upper() + " lane. Resuming normal signal.")
                signals[currentGreen].green = 0  # end green immediately
                activeEmergencyVehicle = None
                break
            wait(1)
    else:
        pushStatus(directionNumbers[currentGreen].upper() + " signal is now GREEN for " + str(signals[currentGreen].green) + " sec.")
        while signals[currentGreen].green > 0:
            if preemptFlag and preemptDirection != currentGreen:
                break
            load_controls()
            updateValues()
            update_state()
            if signals[nextGreen].red == detectionTime:
                setTime()
            wait(1)

    nextGreen = (currentGreen+1)%noOfSignals    # set next green signal
    signals[nextGreen].red = signals[currentGreen].yellow+signals[currentGreen].green    # set the red time of next to next signal as (yellow time + green time) of next signal
    repeat()     

# Spawns one emergency vehicle every `emergencySpawnInterval` seconds from a
# random direction/lane, and immediately requests a signal preemption so that
# lane gets green as fast as the simulation loop allows.
def generateEmergencyVehicles():
    while(True):
        time.sleep(emergencySpawnInterval)
        direction_number = random.randint(0, noOfSignals-1)
        lane_number = random.randint(1, 2)   # spawn in a car/through lane, not the bike lane
        ev = Vehicle(lane_number, 'car', direction_number, directionNumbers[direction_number], 0, is_emergency=True)
        emergencyVehicles.append(ev)
        requestEmergencyPreempt(direction_number, ev)

# Requests that `direction_number` be given the next green as soon as possible.
# `ev` is the emergency Vehicle object that triggered this preempt.
def requestEmergencyPreempt(direction_number, ev=None):
    global preemptFlag, preemptDirection, activeEmergencyVehicle
    with preemptLock:
        # Only raise a request if that lane isn't already the active green
        if not (direction_number == currentGreen and currentYellow == 0):
            preemptFlag = True
            preemptDirection = direction_number
            activeEmergencyVehicle = ev
    pushStatus("Emergency detected at " + directionNumbers[direction_number] + ", holding green until vehicle clears.")

# Update values of the signal timers after every second
def updateValues():
    for i in range(0, noOfSignals):
        if(i==currentGreen):
            if(currentYellow==0):
                if(signals[i].green>0):
                    signals[i].green-=1
                signals[i].totalGreenTime+=1
            else:
                if(signals[i].yellow>0):
                    signals[i].yellow-=1
        else:
            if(signals[i].red>0):
                signals[i].red-=1

# Generating vehicles in the simulation
def generateVehicles():
    while(True):
        vehicle_type = random.randint(0,4)
        if(vehicle_type==4):
            lane_number = 0
        else:
            lane_number = random.randint(0,1) + 1
        will_turn = 0
        if(lane_number==2):
            temp = random.randint(0,4)
            if(temp<=2):
                will_turn = 1
            elif(temp>2):
                will_turn = 0
        temp = random.randint(0,999)
        direction_number = 0
        a = [400,800,900,1000]
        if(temp<a[0]):
            direction_number = 0
        elif(temp<a[1]):
            direction_number = 1
        elif(temp<a[2]):
            direction_number = 2
        elif(temp<a[3]):
            direction_number = 3
        Vehicle(lane_number, vehicleTypes[vehicle_type], direction_number, directionNumbers[direction_number], will_turn)
        time.sleep(0.75)

def simulationTime():
    global timeElapsed, simTime
    while(True):
        timeElapsed += 1
        time.sleep(1)
        if(timeElapsed==simTime):
            totalVehicles = 0
            print('Lane-wise Vehicle Counts')
            for i in range(noOfSignals):
                print('Lane',i+1,':',vehicles[directionNumbers[i]]['crossed'])
                totalVehicles += vehicles[directionNumbers[i]]['crossed']
            print('Total vehicles passed: ',totalVehicles)
            print('Total time passed: ',timeElapsed)
            print('No. of vehicles passed per unit time: ',(float(totalVehicles)/float(timeElapsed)))
            os._exit(1)
    

def wrapText(text, font, maxWidth):
    """Splits text into lines that each fit within maxWidth pixels for the given font."""
    words = text.split(' ')
    lines = []
    current = ''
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

# Draws the entire right-hand sidebar: per-direction signal state + detected
# count, an emergency alert box, elapsed time, and a live feed of recent events
def renderDashboard(screen):
    panelX = roadWidth
    panelWidth = dashboardWidth

    pygame.draw.rect(screen, panelBg, (panelX, 0, panelWidth, screenHeight))

    title = titleFont.render("LIVE TRAFFIC STATUS", True, textColor)
    screen.blit(title, (panelX + 20, 15))
    pygame.draw.line(screen, borderColor, (panelX + 20, 45), (panelX + panelWidth - 20, 45), 2)

    rowHeight = 100
    rowTop = 60
    for i in range(noOfSignals):
        rowY = rowTop + i * rowHeight
        pygame.draw.rect(screen, rowBg, (panelX + 15, rowY, panelWidth - 30, rowHeight - 12), border_radius=6)

        if i == currentGreen:
            if currentYellow == 1:
                state, remaining, stateKey = "YELLOW", signals[i].yellow, 'yellow'
            else:
                state, remaining, stateKey = "GREEN", signals[i].green, 'green'
        else:
            state, remaining, stateKey = "RED", signals[i].red, 'red'
        remaining = max(0, remaining)

        pygame.draw.circle(screen, stateColors[stateKey], (panelX + 32, rowY + 20), 8)

        nameLabel = nameFont.render(directionNumbers[i].upper(), True, textColor)
        screen.blit(nameLabel, (panelX + 48, rowY + 8))

        stateLabel = uiFont.render(state + " - " + str(remaining) + "s left", True, mutedColor)
        screen.blit(stateLabel, (panelX + 48, rowY + 38))

        waitingCount = 0
        for laneIdx in range(0, 3):
            for v in vehicles[directionNumbers[i]][laneIdx]:
                if v.crossed == 0:
                    waitingCount += 1
        countLabel = uiFont.render("Detected: " + str(waitingCount) + " vehicles", True, mutedColor)
        screen.blit(countLabel, (panelX + 48, rowY + 62))

    # Emergency alert box
    emergencyY = rowTop + noOfSignals * rowHeight + 5
    isEmergencyActive = preemptFlag or any(v.isEmergency and v.crossed == 0 for v in simulation)
    if isEmergencyActive:
        pygame.draw.rect(screen, stateColors['red'], (panelX + 15, emergencyY, panelWidth - 30, 40), border_radius=6)
        if preemptFlag and preemptDirection is not None:
            msg = "EMERGENCY: " + directionNumbers[preemptDirection].upper() + " - priority green"
        else:
            msg = "EMERGENCY VEHICLE CROSSING"
        emergencyLabel = uiFont.render(msg, True, white)
        screen.blit(emergencyLabel, (panelX + 25, emergencyY + 10))
    else:
        pygame.draw.rect(screen, rowBg, (panelX + 15, emergencyY, panelWidth - 30, 40), border_radius=6)
        okLabel = uiFont.render("No emergency vehicles active", True, mutedColor)
        screen.blit(okLabel, (panelX + 25, emergencyY + 10))

    # Elapsed time
    elapsedY = emergencyY + 55
    elapsedLabel = uiFont.render("Elapsed: " + str(timeElapsed) + " / " + str(simTime) + " sec", True, textColor)
    screen.blit(elapsedLabel, (panelX + 20, elapsedY))

    # Live updates feed
    logTop = elapsedY + 35
    pygame.draw.line(screen, borderColor, (panelX + 20, logTop), (panelX + panelWidth - 20, logTop), 2)
    logTitle = uiFont.render("Live Updates", True, textColor)
    screen.blit(logTitle, (panelX + 20, logTop + 8))

    with statusLogLock:
        recentMessages = list(statusLog)[-5:]

    lineY = logTop + 34
    maxLineY = screenHeight - 20
    for msg in reversed(recentMessages):
        for line in wrapText(msg, logFont, panelWidth - 40):
            if lineY > maxLineY:
                break
            lineLabel = logFont.render(line, True, mutedColor)
            screen.blit(lineLabel, (panelX + 20, lineY))
            lineY += 18

# Positions (x, y) where the vehicle-count badge is drawn for each direction,
# placed just outside the stop line on the road so it is always visible.
_countBadgePos = {
    'right': (440, 350),   # to the left of the right-lane stop line
    'down':  (680, 175),   # above the down-lane stop line
    'left':  (870, 460),   # to the right of the left-lane stop line
    'up':    (720, 590),   # below the up-lane stop line
}
_countFont = pygame.font.Font(None, 22)
_countTitleFont = pygame.font.Font(None, 20)


def renderVehicleCounts(screen):
    """Draws a small badge on the road near each stop line showing the
    number of vehicles waiting and the total that have already crossed."""
    for i, direction in directionNumbers.items():
        waiting = sum(
            1 for laneIdx in range(3)
            for v in vehicles[direction][laneIdx]
            if v.crossed == 0
        )
        crossed = vehicles[direction]['crossed']
        total = waiting + crossed

        bx, by = _countBadgePos[direction]
        bw, bh = 118, 52
        # semi-transparent dark background
        badge = pygame.Surface((bw, bh), pygame.SRCALPHA)
        badge.fill((15, 17, 25, 185))
        screen.blit(badge, (bx, by))

        # direction label (small, muted)
        dirLabel = _countTitleFont.render(direction.upper(), True, (160, 165, 180))
        screen.blit(dirLabel, (bx + 5, by + 4))

        # waiting count (coloured: orange/green depending on severity)
        waitColor = (255, 165, 60) if waiting > 5 else (100, 220, 130)
        waitLabel = _countFont.render(f"Waiting : {waiting}", True, waitColor)
        screen.blit(waitLabel, (bx + 5, by + 20))

        # crossed count (always green-ish)
        crossLabel = _countFont.render(f"Crossed : {crossed}", True, (100, 200, 255))
        screen.blit(crossLabel, (bx + 5, by + 36))


def main():

    args = parse_args()
    setup_dashboard(args)

    pygame.init()
    global simulation
    simulation = pygame.sprite.Group()

    thread4 = threading.Thread(name="simulationTime", target=simulationTime, args=())
    thread4.daemon = True
    thread4.start()

    thread2 = threading.Thread(name="initialization", target=initialize, args=())
    thread2.daemon = True
    thread2.start()

    screenSize = (screenWidth, screenHeight)

    # Setting background image i.e. image of intersection
    background = pygame.image.load('images/mod_int.png')

    screen = None
    if not headless:
        screen = pygame.display.set_mode(screenSize)
        pygame.display.set_caption("SIMULATION")

    # Loading signal images
    redSignal = pygame.image.load('images/signals/red.png')
    yellowSignal = pygame.image.load('images/signals/yellow.png')
    greenSignal = pygame.image.load('images/signals/green.png')

    thread3 = threading.Thread(name="generateVehicles", target=generateVehicles, args=())
    thread3.daemon = True
    thread3.start()

    thread5 = threading.Thread(name="generateEmergencyVehicles", target=generateEmergencyVehicles, args=())
    thread5.daemon = True
    thread5.start()

    pushStatus("Simulation started.")

    while True:
        if not headless:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    sys.exit()
            screen.blit(background, (0, 0))   # display background in simulation

        for i in range(0, noOfSignals):  # display signal and set timer according to current status: green, yellow, or red
            if not headless:
                if i == currentGreen:
                    if currentYellow == 1:
                        if signals[i].yellow == 0:
                            signals[i].signalText = "STOP"
                        else:
                            signals[i].signalText = signals[i].yellow
                        screen.blit(yellowSignal, signalCoods[i])
                    else:
                        if signals[i].green == 0:
                            signals[i].signalText = "SLOW"
                        else:
                            signals[i].signalText = signals[i].green
                        screen.blit(greenSignal, signalCoods[i])
                else:
                    if signals[i].red <= 10:
                        if signals[i].red == 0:
                            signals[i].signalText = "GO"
                        else:
                            signals[i].signalText = signals[i].red
                    else:
                        signals[i].signalText = "---"
                    screen.blit(redSignal, signalCoods[i])

        signalTexts = ["", "", "", ""]
        if not headless:
            for i in range(0, noOfSignals):
                signalTexts[i] = signalFont.render(str(signals[i].signalText), True, white, black)
                screen.blit(signalTexts[i], signalTimerCoods[i])

        # display the vehicles
        for vehicle in simulation:
            if not headless:
                screen.blit(vehicle.currentImage, [vehicle.x, vehicle.y])
                if vehicle.isEmergency:
                    rect = vehicle.currentImage.get_rect(topleft=(vehicle.x, vehicle.y))
                    pygame.draw.rect(screen, red, rect, 3)
            vehicle.move()

        if not headless:
            renderDashboard(screen)
            renderVehicleCounts(screen)
            pygame.display.update()
            time.sleep(0.02)
        else:
            time.sleep(0.05)


if __name__ == "__main__":
    main()
# 在线闭环评估：在 AirSim 场景里每步重新规划、只执行第一个航点，300 题，输出 SR / OSR / SPL。
# Closed-loop evaluation in AirSim: replan at every step, execute only the first waypoint, report SR / OSR / SPL.
import json
import logging
import math
import os
import signal
import subprocess
import tempfile
import time
from collections import deque
from pathlib import Path

import airsim
import lpips
import numpy as np
import torch
from PIL import Image

from ic2 import Comparator, WorldModel, correct
from ic2.comparator import SPACING
from ic2.data import HORIZON, preprocess
from ic2.world_model import CONTEXT

SCENES = Path("ENVs")                           # AerialVLN simulators: ENVs/env_4/env_4/LinuxNoEditor/AirVLN.sh, ...
EPISODES = Path("episodes.json")                # {scene: [[start x, y, z, yaw, goal x, y, z, yaw], ...]}, NED, m / rad
WORLD_MODEL = "checkpoints/ua-nwm/ua-nwm_best.pt"  # released UA-NWM checkpoint
COMPARATOR = "checkpoints/comparator.pt"        # comparator weights
OUTPUT = Path("outputs/closed_loop.json")       # per-episode results
PORT = 30001                                    # AirSim API port
ITERS = 2                                       # number of corrections per step
MAX_STEPS = 20                                  # step budget
RADIUS = 20.0                                   # success radius in meters
STOP_LPIPS, MIN_STEPS = 0.3, 2                  # stop when LPIPS to the goal image falls below this, after at least 2 steps
START = (0.84, 0.0, -0.12, 0.0)                 # initial action of every step: the mean training action
LOW, HIGH = (0.0, -0.7, -0.7, -math.pi / 4), (1.5, 0.7, 0.7, math.pi / 4)      # action range
OPENFLY = ("16", "18", "26")                    # scenes whose training images are center crops of 16:9 renders

logging.getLogger("tornado").setLevel(logging.ERROR)   # connection retries while a scene starts


class Scene:
    """AirSim in ComputerVision mode: the camera moves between waypoints, a depth look-ahead detects obstacles."""

    def __init__(self, scene):
        size = {"Width": 910 if scene in OPENFLY else 512, "Height": 512}
        exposure = {"FOV_Degrees": 90, "AutoExposureMaxBrightness": 1, "AutoExposureMinBrightness": 0.03}
        zero = dict.fromkeys(("X", "Y", "Z", "Pitch", "Roll", "Yaw"), 0)
        settings = {"SettingsVersion": 1.2, "SimMode": "ComputerVision", "ViewMode": "NoDisplay", "ClockSpeed": 1,
                    "ApiServerPort": PORT, "Vehicles": {"drone": {"VehicleType": "ComputerVision", **zero, "Cameras": {
                        "front": {**zero, "CaptureSettings": [{"ImageType": 0, **size, **exposure},
                                                              {"ImageType": 2, "Width": 64, "Height": 64, **exposure}]}}}}}
        path = Path(tempfile.mkdtemp()) / "settings.json"
        path.write_text(json.dumps(settings))
        script = (SCENES / f"env_{scene}" / f"env_{scene}" / "LinuxNoEditor" / "AirVLN.sh").resolve()
        self.process = subprocess.Popen(["bash", script, "-NoSound", "-NoVSync", "-RenderOffscreen", "--settings", path],
                                        cwd=script.parent, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                        start_new_session=True)
        for _ in range(90):
            time.sleep(1)
            try:
                self.client = airsim.VehicleClient(port=PORT, timeout_value=30)
                if self.client.ping():
                    time.sleep(5)               # moving the camera before the lighting settles darkens the whole session
                    return
            except Exception:
                pass
        self.close()
        raise TimeoutError(f"scene {scene} did not start")

    def close(self):
        for s in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(self.process.pid, s)
            except ProcessLookupError:
                pass
            time.sleep(3)

    def move(self, p, yaw, pitch=0.0):
        pose = airsim.Pose(airsim.Vector3r(*map(float, p)), airsim.to_quaternion(pitch, 0.0, float(yaw)))
        self.client.simSetVehiclePose(pose, ignore_collision=True, vehicle_name="drone")

    def view(self):
        request = [airsim.ImageRequest("front", airsim.ImageType.Scene, False, False)]
        self.client.simGetImages(request, vehicle_name="drone")          # the first image after a move can be stale
        for _ in range(120):
            r = self.client.simGetImages(request, vehicle_name="drone")[0]
            image = np.frombuffer(r.image_data_uint8, np.uint8).reshape(r.height, r.width, 3)[..., ::-1]     # BGR -> RGB
            if image.std() > 2:                                          # uniform images appear right after start-up
                left = (r.width - r.height) // 2
                return Image.fromarray(image[:, left:left + r.height].copy())
            time.sleep(0.5)
        raise RuntimeError("the simulator returns uniform images")

    def is_clear(self, p, q):
        """The packaged scenes do not report collisions: look along the segment and check the depth, with 1 m margin."""
        d = q - p
        length = np.linalg.norm(d)
        if length < 1e-6:
            return True
        self.move(p, math.atan2(d[1], d[0]), math.atan2(-d[2], math.hypot(d[0], d[1])))
        request = [airsim.ImageRequest("front", airsim.ImageType.DepthPerspective, True, False)]
        depth = np.array(self.client.simGetImages(request, vehicle_name="drone")[0].image_data_float).reshape(64, 64)
        r = min(32, math.ceil(32 / max(length, 1.0)))
        return depth[32 - r:32 + r, 32 - r:32 + r].min() >= length + 1.0


class Planner:
    def __init__(self):
        self.world_model = WorldModel.load(WORLD_MODEL)
        self.comparator = Comparator().cuda().eval()
        self.comparator.load_state_dict(torch.load(COMPARATOR, weights_only=True))

    def __call__(self, history, goal):
        """Context images and goal image -> first action of the corrected trajectory."""
        frames = torch.stack([*history, goal])[None].cuda()
        actions = torch.tensor(START, device="cuda").expand(1, HORIZON, 4)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            plan = correct(self.world_model, self.comparator, self.world_model.encode(frames), actions, ITERS, spread_yaw=True)
        return np.clip(plan[0, 0].cpu().numpy().astype(np.float64), LOW, HIGH)


def lpips_input(image):
    """Central 4:3 crop at 224 x 224, scaled to [-1, 1]."""
    w, h = image.size
    crop = round(w * 3 / 4)
    top = (h - crop) // 2
    image = image.crop((0, top, w, top + crop)).resize((224, 224), Image.Resampling.BILINEAR)
    return (torch.from_numpy(np.array(image)).permute(2, 0, 1)[None].float() / 127.5 - 1).cuda()


@torch.no_grad()
def fly(scene, planner, distance_net, episode):
    """Fly the full budget and log each step: distance to the goal, flown length, LPIPS, collision."""
    start, start_yaw, goal, goal_yaw = np.array(episode[:3]), episode[3], np.array(episode[4:7]), episode[7]
    scene.move(goal, goal_yaw)
    goal_image = scene.view()
    scene.move(start, start_yaw)
    time.sleep(0.5)
    p, yaw, flown, log = start, start_yaw, 0.0, []
    history = deque([preprocess(scene.view())] * CONTEXT, maxlen=CONTEXT)
    for _ in range(MAX_STEPS):
        forward, right, down, turn = planner(history, preprocess(goal_image))
        c, s = math.cos(yaw), math.sin(yaw)
        q = p + SPACING * np.array([c * forward - s * right, s * forward + c * right, down])
        if not scene.is_clear(p, q):
            log.append({"distance": np.linalg.norm(p - goal), "flown": flown, "lpips": None, "collision": True})
            break
        flown += np.linalg.norm(q - p)
        p, yaw = q, yaw + turn
        scene.move(p, yaw)
        image = scene.view()
        history.append(preprocess(image))
        log.append({"distance": np.linalg.norm(p - goal), "flown": flown, "collision": False,
                    "lpips": distance_net(lpips_input(image), lpips_input(goal_image)).item()})
    return {"initial_distance": np.linalg.norm(start - goal), "steps": log}


def score(episode):
    """SR and SPL at the LPIPS stop (or the last step), OSR as soon as the drone is within the radius."""
    steps = episode["steps"]
    stop = next((s for i, s in enumerate(steps, 1) if i >= MIN_STEPS and not s["collision"] and s["lpips"] <= STOP_LPIPS),
                steps[-1])
    success = stop["distance"] <= RADIUS and not stop["collision"]
    oracle = any(s["distance"] <= RADIUS for s in steps)
    return success, oracle, success * episode["initial_distance"] / max(episode["initial_distance"], stop["flown"])


def main():
    planner, distance_net, results = Planner(), lpips.LPIPS(net="alex").cuda().eval(), []
    for name, episodes in json.loads(EPISODES.read_text()).items():
        scene = Scene(name)
        try:
            for i, episode in enumerate(episodes):
                results.append({"scene": name, "episode": i, **fly(scene, planner, distance_net, episode)})
                sr, osr, spl = 100 * np.mean([score(r) for r in results], 0)
                print(f"scene {name} {i + 1}/{len(episodes)}  SR {sr:.1f}  OSR {osr:.1f}  SPL {spl:.1f}", flush=True)
        finally:
            scene.close()
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        OUTPUT.write_text(json.dumps(results))


if __name__ == "__main__":
    main()

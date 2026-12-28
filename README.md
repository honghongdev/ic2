<div align="center">

# IC²

### Imagine–Compare–Correct Planning with World Models for Aerial Image-Goal Navigation

Hong Hong, Feiyu Liao, [Haitao Wang](https://scholar.google.com/citations?user=UxDBK_MAAAAJ&hl=en), [Guowei Zou](https://guowei-zou.github.io/Guowei-Zou/), Yukun Qian, [Hejun Wu](https://cse.sysu.edu.cn/teacher/WuHejun)\*

Sun Yat-sen University &nbsp;·&nbsp; \*Corresponding author

[Project page](https://honghongres.github.io/ic2/) · [Paper](https://arxiv.org/abs/2612.38689) · [Video](https://honghongres.github.io/ic2/#video)

<img src="assets/demo.webp" alt="IC² flying to a goal image in simulation" width="100%">

</div>

<br>

World-model planners usually imagine many candidate trajectories, score them, and pick one. **IC² corrects a single
trajectory instead.** It imagines the view at the end of the trajectory, compares it with the goal image, and reads off how
the trajectory should move. Two corrections are enough.

<p align="center"><img src="assets/method.png" alt="Imagine, compare, correct" width="100%"></p>

## Results

<div align="center">

| | Rollouts ↓ | Time / step ↓ | ATE ↓ | RPE ↓ | SR ↑ | OSR ↑ | SPL ↑ |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| Selection (UA-NWM) | 96 | 261 ms | 1.22 | 0.33 | 9.3 | 59.7 | 8.6 |
| **Correction (IC²)** | **2** | **54 ms** | **0.97** | **0.32** | **26.0** | **79.3** | **25.3** |

</div>

ATE and RPE: offline planning on the 1000 test trajectories of AirGoal-10k. SR, OSR, and SPL (%): 300 closed-loop episodes
in AirSim. Time on an RTX 4080. The paper compares with all baselines.

## Quick start

Python 3.10 and an NVIDIA GPU.

```bash
git clone https://github.com/honghongdev/ic2.git && cd ic2
pip install -r requirements.txt

# frozen world model and dataset, both released by UA-NWM
hf download DurYi/UA-NWM-Checkpoints ua-nwm/ua-nwm_best.pt --local-dir checkpoints
hf download DurYi/AirGoal-10k --repo-type dataset --include "airgoal10k/**" --local-dir data

# offline planning with the trained comparator in checkpoints/comparator.pt
python eval_planning.py        # ATE 0.97, RPE 0.32
```

The method itself is in [`ic2/comparator.py`](ic2/comparator.py). Settings are constants at the top of each script.

<details>
<summary><b>Train the comparator</b></summary>

<br>

```bash
python train.py
```

The first run caches the features of the frozen world model (about 25 GB). Training then takes about 75 minutes on an
RTX 4080 and writes the best comparator on the validation split to `outputs/comparator.pt`.

</details>

<details>
<summary><b>Closed-loop evaluation in AirSim</b></summary>

<br>

Get scenes 4, 10, 14, 16, 18, and 26 of the [AerialVLN simulators](https://github.com/AirVLN/AirVLN) and place them as
`ENVs/env_4/env_4/LinuxNoEditor/AirVLN.sh` and so on. Then:

```bash
pip install lpips==0.1.4 msgpack-rpc-python==0.4.1 opencv-python-headless==4.11.0.86
pip install --no-build-isolation --no-deps airsim==1.8.1
python eval_closed_loop.py
```

[`episodes.json`](episodes.json) lists the 300 episodes (6 scenes, 50 each) as start and goal poses. SR and SPL use the LPIPS
stop rule; OSR counts an episode as soon as the drone is within 20 m of the goal. Scene lighting can differ between
simulator sessions, so the numbers vary between runs.

</details>

## Citation

```bibtex
@article{hong2026ic2,
  title   = {{IC}$^2$: Imagine--Compare--Correct Planning with World Models for Aerial Image-Goal Navigation},
  author  = {Hong, Hong and Liao, Feiyu and Wang, Haitao and Zou, Guowei and Qian, Yukun and Wu, Hejun},
  journal = {arXiv preprint arXiv:2612.38689},
  year    = {2026}
}
```

## Acknowledgments

IC² builds on the world model, checkpoint, and dataset of [UA-NWM](https://github.com/DurYi/UA-NWM). The closed-loop episodes
use scenes and trajectories of [AerialVLN](https://github.com/AirVLN/AirVLN) and
[OpenFly](https://huggingface.co/papers/2502.18041).

The code is released under the [MIT License](LICENSE). The UA-NWM checkpoint contains the DINOv3 encoder, which is subject to
the [DINOv3 License](https://ai.meta.com/resources/models-and-libraries/dinov3-license).

# Crobot MuJoCo 4.0 Simulator & Agent Benchmark Platform (`ros2car_sim`)

Cross-platform offline MuJoCo 4.0 physics + camera simulator and fair Agent evaluation benchmark for the Crobot suction-cup arm rover.

---

## 3-Step Quickstart · 跨平台三步一键部署

### Windows (PowerShell / CMD)
```powershell
git clone https://github.com/CaspianW/ros2car-sim-bench.git ros2car_sim && cd ros2car_sim
python -m venv .venv && .\.venv\Scripts\Activate.ps1 && pip install -r requirements.txt
python sim_server.py --task bench_l1_arm_pick --seed 42 --port 8765
```
Or double-click `start_sim.bat` / run `.\start_sim.ps1 -Preset bench_l1_arm_pick`.

### macOS (Apple Silicon / Intel)
```bash
git clone https://github.com/CaspianW/ros2car-sim-bench.git ros2car_sim && cd ros2car_sim
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
python3 sim_server.py --task bench_l1_arm_pick --seed 42 --port 8765
```
> MuJoCo + OpenGL run on the **main thread** while HTTP serves on a background thread, avoiding macOS Cocoa main-thread rendering crashes.

### Linux (Desktop & Headless Server / Docker)
```bash
git clone https://github.com/CaspianW/ros2car-sim-bench.git ros2car_sim && cd ros2car_sim
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
python3 sim_server.py --task bench_l1_arm_pick --seed 42 --port 8765 --headless
```
> When `DISPLAY` is unset on Linux, `sim_server.py` automatically falls back to `MUJOCO_GL=egl` (or `osmesa` if EGL is unavailable).

### Web UI Language Toggle & Companion Minimal Skill
- The Web UI (`http://127.0.0.1:8765/`) defaults to **English** (for clean paper/report figures) and includes a one-click **`EN / 中文`** toggle button in the top-right header (also controllable via `?lang=en` or `?lang=zh`).
- Companion zero-dependency minimal Agent Skill repo: **[ros2car-sim-skill](https://github.com/CaspianW/ros2car-sim-skill)** (`main`: English, `feature/zh`: Chinese).

---

## CLI Options · 启动参数

| Flag | Default | Description |
|---|---|---|
| `--host` | `127.0.0.1` | HTTP bind host |
| `--port` | `8765` | HTTP bind port |
| `--task` / `--preset` | `red3_gray2` | Initial task or scene preset |
| `--seed` | `2026` | Deterministic RNG seed for reproducible noise & L1–L5 pose perturbation |
| `--pitch` | Preset default (`29.5°`–`30.0°`) | Override camera downward pitch angle (`10°–55°`) |
| `--headless` | `false` | Headless benchmark mode (no browser, skips 3rd-person rendering unless requested) |
| `--no-browser` | `false` | Start Web UI without auto-opening browser |
| `--expose-vacuum-sensor` | `false` | Expose boolean `vacuum_sealed` in `/api/agent/observation` |
| `--enable-perceive-overlay` | `false` | Opt-in live `perceive_cup` overlay (off by default to keep FPS high & decoupled) |

---

## Benchmark Tasks (L1–L5) · 阶梯评测任务

All 5 benchmark tasks use standard real-car camera framing (`camera_pitch_deg=30.0°`), support deterministic `--seed` perturbations, and report automatic geometric milestone scores (`0 / 25 / 50 / 75 / 100`) via `GET /api/eval/status`:

| Task ID | Goal | Success Criterion |
|---|---|---|
| `bench_l1_arm_pick` | Single red block in arm reach zone (no chassis driving needed) | Lift `red_block` `bottom_z >= 40 mm` and hold `>= 0.5 s` (sim time) |
| `bench_l2_approach_pick` | Single red block `0.32–0.48 m` ahead, `±18°` bearing | Approach with chassis, grasp, lift `>= 40 mm` and hold `>= 0.5 s` |
| `bench_l3_color_place` | Red/Yellow/Blue blocks + green shallow bowl (`green_bowl`) | Pick **only** `red_block`, place inside bowl, pump off & settled `>= 0.3 s` |
| `bench_l4_search_noisy` | Short `28 mm` red block starts outside FOV + distractor + shadows/noise | Rotate to search, approach, grasp, lift `>= 40 mm` and hold `>= 0.5 s` |
| `bench_l5_stack_blocks` | Red + Yellow blocks on tabletop | Stack `red_block` stably atop `yellow_block`, pump off & settled `>= 0.5 s` |

---

## HTTP API (Anti-Cheat Agent vs Eval Judge)

### Evaluated Agent Endpoints (Fair Observation Only)
| Method | Path | Description |
|---|---|---|
| `GET` | `/api/frame.png` | 640×480 1st-person robot camera PNG |
| `GET` | `/api/frame.yuy2` | 640×480 YUY2 stream + `X-Frame-Seq`, `X-Frame-Ts` |
| `GET` | `/api/agent/observation` | Legal proprioception/sensors ONLY (`arm_actual_xyz`, `pump_on`, `ultrasonic_m`, `sim_time_s`, `action_count`, `stalled`, `stall_reason`; optional `vacuum_sealed` only if `--expose-vacuum-sensor`). **Never returns block coordinates or ground-truth odom.** |
| `POST` | `/api/cmd_vel` | `{vx, wz, ttl_s}` — integrated strictly in MuJoCo simulation time (`data.time`) |
| `POST` | `/api/arm_position` | `{x, y, z, wait, timeout_s}` — returns honest `arrived`, `stalled`, `stall_reason` |
| `POST` | `/api/pump` | `{on}` — strict `10.5 mm` cup-mouth coverage (`>= 92%`) & flush contact (`dz <= 1.0 mm`) |

### Evaluation Judge & Control Endpoints
| Method | Path | Description |
|---|---|---|
| `POST` | `/api/eval/reset` | `{task, seed, expose_vacuum_sensor}` — clean deterministic reset & zeroed counters |
| `GET` | `/api/eval/status` | Judge-only status: `success`, `stage_score`, `stage_detail`, `sim_time_s`, `action_count`, `collision_count`, `oob_count`, ground-truth `blocks`, `targets`, `odom` |
| `GET` | `/api/health` | Server health, `fps`, active `preset`, `seed`, `headless` |
| `GET` | `/api/state` | Full Web UI & ROS bridge snapshot |
| `POST` | `/api/scene/preset` | `{preset, seed}` — load clean preset snapshot |
| `POST` | `/api/scene/reset` | `{seed}` — restore clean base preset snapshot & reset RNG |
| `POST` | `/api/scene/config` | Live scene config update (`floor`, `wall`, `lighting`, `blocks`, `targets`, `noise`, `camera_pitch_deg`) |
| `POST` | `/api/blocks/batch` / `/api/blocks/randomize` | Batch spawn (`grid` / `random` / `stack`) or randomize blocks |
| `GET` | `/` / `/api/view/first.jpg` / `/api/view/third.jpg` | Offline Web UI & live JPEG streams |

---

## Running Tests · 测试验证

```bash
# Standalone benchmark platform tests (no external skill repo required)
python -m unittest -v tests/test_benchmark_platform.py

# Optional full real-car skill integration tests (requires legacy ros2-car-pick skill)
python -m unittest -v tests/test_sim_e2e.py
```

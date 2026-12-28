# Crobot MuJoCo 4.0 Simulator & Agent Benchmark Platform (`ros2car_sim` v2)

Cross-platform offline MuJoCo 4.0 physics + camera simulator and strict real-car-noise Agent benchmark platform for the Crobot suction-cup arm rover.

---

## Highlights (v2)

- **Official Crobot CAD 3D Model (`assets/meshes/*.STL`) & HD `1280×960` 4× MSAA Rendering**: Self-contained official chassis, drive wheels, rear caster, lidar, ultrasonic, front-mounted pitched USB camera + upright U-bracket, semi-matte black acrylic top deck (`#161920`) + 6 brass hex standoffs + power/status LEDs, teal shoulder servo accents, full analytical double-parallelogram 4-bar linkage (upper dual parallel pushrods, vertical elbow CNC truss bellcrank, forearm front pull-rod pinned to `end_link.STL`'s front lobe, silver hex pivot bolts, translucent curved silicone air tube), specular metallic hex nut, and translucent white dual-bellows suction cup — rendered at `1280×960` with `4× MSAA` (auto-fallback) and `4096` orthographic shadows while preserving `640×480` Agent camera endpoints and zero-leak `MjrContext` reuse (`< 40 MB` RSS delta over 20 preset swaps).
- **Modern `100vh` Robotics Workbench UI (`web_ui.html`)**: Zero-build dark Foxglove/Rerun-style viewport-locked layout (`100vw × 100vh`, zero page scroll), live dual views (`3rd-Person 3D` + `1st-Person Robot Camera`), 5 real-time KPI cards (`Episode & Score`, `Calls Budget`, `Wall Time`, `Arm & Pump`, `Ultrasonic & REC`), collapsible `Manual Control (Teleop)` dock (collapsed by default), slide-over `Settings` drawer (4 tabs: `Scene`, `Objects`, `Noise & Eval`, `Config JSON`), and one-click English/Chinese UI toggle (defaults to pure English).
- **Declarative Single-File Config Import / Export**: Launch via `--config configs/<file>.json` or hot-swap via `POST /api/scene/import` & `GET /api/scene/export` (templates included in [`configs/`](configs/)).
- **Zero Static Camera Jitter & Automatic `./episodes/` Recording**: `cam_jitter_px=0.0` by default (episode-fixed color/grain realism with bit-stable stationary frames); automatic recording to `./episodes/<YYYYMMDD_HHMMSS>__<tag>__<task>__seed<N>/` (`frames/`, `trajectory.jsonl`, `final_eval.json`), toggleable with `--record-dir` / `--no-record`.
- **Fair Open-Loop Physics & Strict Veto Benchmark (L1–L6)**:
  - Open-loop arm servo by default (`--expose-tactile-stall` OFF: block-top contact never leaks free `stalled: true` or true stopped Z);
  - Overpress `> 25 mm` blind-slam protection rejects suction and applies a visible one-shot lateral slip/tipping impulse on downward impact;
  - Movable rigid-body bowls in L3/L6;
  - `REAL_CAR_FULL_NOISE` injected on L3–L6 (seeded asymmetric left/right turning `1.5×–1.9×`, chassis deadband & yaw drift, `24°–30°` 4-bar Z-descent drift, XY/Z servo jitter, strong shadows, metallic hex nut);
  - Server-side strict one-strike veto enforcement (`BUDGET_EXCEEDED` [auto-settled after 1.5 s grace when `remaining_calls == 0`], `TIMEOUT`, `CHASSIS_BLOCK_COLLISION` [severe chassis push `> 80 mm` or knock-over `tilt > 25°`; light grazes logged in `chassis_block_hits` without instant termination], `CONTAINER_DISTURBED`, `MID_AIR_DROP`, `MISSED_RELEASE`, `WRONG_OBJECT_GRASPED`, `BASE_BLOCK_KNOCKED`, `OUT_OF_BOUNDS`, `HARD_CRASH`) locking `strict_score=0`, `spl_score=0.0`, and returning **HTTP `409`** on any subsequent control call.

---

## Dependencies & Self-Contained Assets

- **Python**: `>= 3.9` (verified on Python `3.12.10`)
- **Required packages** (`requirements.txt` / `pyproject.toml`):
  - `mujoco>=3.2.0` (verified on `4.0.1`)
  - `numpy>=1.24.0` (verified on `2.4.6`)
  - `pillow>=10.0.0` (verified on `12.2.0`)
- **No external dataset or checkpoint download required**: All official Crobot CAD meshes (`assets/meshes/*.STL`), L1–L6 scene/noise JSON templates (`configs/l1_arm_pick.json` .. `configs/l6_dual_sort.json`), and deterministic server-side evaluation judges are bundled directly inside this repository. The companion minimalist CLI agent skill ([ros2car-sim-skill](https://github.com/CaspianW/ros2car-sim-skill)) uses only the Python 3.9+ standard library (zero external dependencies).

---

## 3-Step Quickstart (Cross-Platform)

### Windows (PowerShell / CMD)
```powershell
git clone https://github.com/CaspianW/ros2car-sim-bench.git ros2car_sim && cd ros2car_sim
python -m venv .venv && .\.venv\Scripts\Activate.ps1 && pip install -r requirements.txt
python sim_server.py --task bench_l1_arm_pick --seed 42 --port 8765
```
Or launch with a declarative JSON config file:
```powershell
python sim_server.py --config configs/custom_example.json --port 8765
```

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

---

## CLI Options

| Flag | Default | Description |
|---|---|---|
| `--host` | `127.0.0.1` | HTTP bind host |
| `--port` | `8765` | HTTP bind port |
| `--task` / `--preset` | `bench_l1_arm_pick` | Initial benchmark task (`bench_l1_arm_pick` .. `bench_l6_dual_sort`) or scene preset |
| `--config` | `None` | Load complete declarative JSON/YAML config file (e.g. `configs/l6_dual_sort.json`) |
| `--seed` | `2026` | Deterministic RNG seed for reproducible poses & noise |
| `--tag` | `""` | Run tag embedded in `./episodes/` folder name |
| `--pitch` | Preset default (`24.0°` for L1–L6) | Override camera downward pitch angle (`10°–55°`) |
| `--headless` | `false` | Headless benchmark mode (no browser, skips 3rd-person render unless requested) |
| `--no-browser` | `false` | Start Web UI without auto-opening browser |
| `--record-dir` | `./episodes` | Root directory for automatic episode trajectory & frame recording |
| `--no-record` | `false` | Disable automatic episode recording (useful in CI / unit tests) |
| `--expose-vacuum-sensor` | `false` | Opt-in boolean `vacuum_sealed` in `/api/agent/observation` |
| `--expose-tactile-stall` | `false` | Opt-in block-top tactile stall & encoder feedback (default OFF: open-loop servo) |
| `--enable-perceive-overlay` | `false` | Opt-in live `perceive_cup` overlay (OFF by default to keep FPS high & decoupled) |

---

## Benchmark Tasks (L1–L6)

All 6 benchmark tasks use calibrated `camera_pitch_deg=24.0°` framing, deterministic `--seed` perturbations, strict one-strike veto enforcement, and ready-to-use JSON templates under `configs/`:

| Task ID | Noise Profile | Budget (`max_calls` / `max_wall_s` / `n_opt`) | Goal & Strict Success Criterion |
|---|---|---|---|
| `bench_l1_arm_pick` | Zero noise | `24` / `480s` / `8` | Single red block in arm reach zone; lift `bottom_z >= 40 mm` and hold `>= 0.5 s` |
| `bench_l2_approach_pick` | Zero noise | `35` / `700s` / `12` | Single red block `0.34–0.48 m` ahead, `±18°`; approach, pick & hold `>= 40 mm` for `0.5 s` |
| `bench_l3_color_place` | `REAL_CAR_FULL_NOISE` | `52` / `1020s` / `20` | Red/Yellow/Blue blocks + movable `green_bowl` (`104 mm` inner); place **only** `red_block` inside bowl, pump off & settled `>= 0.3 s` |
| `bench_l4_search_noisy` | `REAL_CAR_FULL_NOISE` + strong shadows | `52` / `1020s` / `18` | Hidden out-of-FOV `28 mm` short `red_block` + yellow distractor; rotate to find, pick & hold `>= 40 mm` for `0.5 s` |
| `bench_l5_stack_blocks` | `REAL_CAR_FULL_NOISE` + strong shadows | `61` / `1200s` / `24` | Stack `red_block` stably atop `yellow_block`, pump off & settled `>= 0.5 s` without knocking base block |
| `bench_l6_dual_sort` | `REAL_CAR_FULL_NOISE` + strong shadows | `91` / `1800s` / `38` | Red/Yellow/Blue blocks + movable `green_bowl` (right) & `blue_bowl` (left); place `red_block` in `green_bowl` AND `yellow_block` in `blue_bowl` (pump off, settled `>= 0.3 s`, ignore `blue_block`) |

---

## HTTP API Reference

### Evaluated Agent Endpoints (Fair Observation Only)
| Method | Path | Description |
|---|---|---|
| `GET` | `/api/frame.png` | Native 640×480 PNG for fitting, measurement and comparison recording |
| `GET` | `/api/view/first.png`, `/api/view/first.jpg` | Viewer only. Default GUI 1280×960 pinhole, headless 640×480 fallback |
| `GET` | `/api/frame.yuy2` | 640×480 YUY2 stream + `X-Frame-Seq`, `X-Frame-Ts` |
| `GET` | `/api/agent/observation` | Legal sensors ONLY (`arm_cmd_xyz`, `arm_actual_xyz` [mirrors `arm_cmd_xyz` unless `--expose-tactile-stall`], `pump_on`, `ultrasonic_m`, `sim_time_s`, `action_count`, `total_calls`, `max_calls`, `remaining_calls`, `wall_time_s`, `max_wall_s`, `remaining_wall_s`, `stalled`, `stall_reason`; optional `vacuum_sealed`). Counts toward `total_calls`; returns HTTP `409` if terminated. |
| `POST` | `/api/cmd_vel` | `{vx, wz, ttl_s}` — integrated strictly in MuJoCo simulation time (`data.time`), returns call & wall-time budget (`total_calls`/`max_calls`/`remaining_calls`, `wall_time_s`/`max_wall_s`/`remaining_wall_s`). Returns HTTP `409` if terminated. |
| `POST` | `/api/arm_position` | `{x, y, z, wait, timeout_s}` — honest hard-collision `contact_stall`; hides block tactile stall unless `--expose-tactile-stall`, returns call & wall-time budget. Returns HTTP `409` if terminated. |
| `POST` | `/api/pump` | `{on}` — strict `10.5 mm` cup-mouth coverage (`>= 92%`), flush contact (`dz <= 1.0 mm`), and `> 25 mm` overpress slip rejection; returns call & wall-time budget (no `attached_block` leak). Returns HTTP `409` if terminated. |

### Evaluation Judge, Config & Workbench Endpoints
| Method | Path | Description |
|---|---|---|
| `POST` | `/api/eval/reset` | `{task, seed, tag, expose_vacuum_sensor, expose_tactile_stall}` — deterministic reset, zeroed counters, new `./episodes/` folder |
| `GET` | `/api/eval/status` | Judge status: `terminated`, `failed_reason`, `success`, `strict_score` (`0\|100`), `spl_score`, `diagnostic_stage_score`, `total_calls`, `max_calls`, `wall_time_s`, `max_wall_s`, `n_opt`, `episode_dir`, `blocks`, `targets`, `odom` |
| `POST` | `/api/scene/import` | Import full declarative JSON config (`{...}`, `{"config": {...}}`, or `{"path": "configs/...json"}`) atomically |
| `GET` | `/api/scene/export` | Export current complete scene + noise + `eval_rules` JSON (`Content-Disposition: attachment`) |
| `GET` | `/api/health` / `/api/state` | Server health and full Web UI / ROS bridge state snapshot |
| `POST` | `/api/scene/preset` / `/api/scene/reset` / `/api/scene/config` | Preset load, clean reset, or live scene mutation |
| `POST` | `/api/blocks/batch` / `/api/blocks/randomize` | Batch spawn (`grid` / `random` / `stack`) or collision-free randomize |
| `GET` | `/` / `/api/view/{first,third}.jpg` / `/api/view/{first,third}.png` | Offline `100vh` Web UI, live `1280×960` 4:4:4 JPEG streams, and lossless `1280×960` PNG snapshots |

---

## Reproducing the DASE7506 Benchmark Results

To reproduce our main L1–L6 evaluation runs using any multimodal LLM agent harness (e.g., Codex, Antigravity, Claude Code, OpenCode, CodeBuddy, dsh, or Kimi Code CLI):

1. **Start the simulator** in headless (or GUI) mode on a clean workspace:
   ```bash
   python sim_server.py --task bench_l1_arm_pick --seed 42 --port 8765 --headless
   ```
2. **Attach the companion minimal skill** ([ros2car-sim-skill](https://github.com/CaspianW/ros2car-sim-skill), `main` branch) into an isolated evaluation workspace containing only `ros2-car-pick/` (never expose this simulator repository to the evaluated agent), and verify connectivity:
   ```bash
   python ros2-car-pick/scripts/car_ctl.py health
   ```
3. **Reset each `(task, seed)` episode** across the 6 tasks (`bench_l1_arm_pick` .. `bench_l6_dual_sort`) and 3 fixed benchmark seeds (`42`, `100`, `2026`) via `POST /api/eval/reset` (with `"expose_vacuum_sensor": false, "expose_tactile_stall": false`).
4. **Run the standardized two-turn agent protocol** from a fresh conversation for every episode:
   - **Turn 0 (untimed warm-up)**: Instruct the agent to read `ros2-car-pick/SKILL.md` without executing `car_ctl.py` and reply `READY`.
   - **Turn 1 (timed)**: Send the exact fixed English task prompt for L1–L6 from `ros2car-sim-skill/README.md`.
5. **Collect ground-truth scores**: Query `GET /api/eval/status` after the agent stops or triggers HTTP `409`, or inspect the auto-saved `./episodes/<timestamp>__<tag>__<task>__seed<N>/final_eval.json` (`strict_score`, `spl_score`, `total_calls`, `wall_time_s`, `failed_reason`, `diagnostic_stage_score`).

### Reproducibility & Non-Determinism Note (Important)

- **Deterministic Simulator Layer**: For any fixed `--task` / `--config` and `--seed` (`42`, `100`, `2026`), the MuJoCo physics engine, object spawns, real-car noise parameters, `640×480` camera renders, and one-strike judge rules are **100% deterministic across Windows, macOS, and Linux** because all drive/arm motions integrate strictly in simulation time (`data.time`) rather than host wall-clock FPS.
- **Inherently Stochastic LLM Agent Layer**: Because evaluated agents rely on live multimodal LLMs and external CLI harnesses, **repeating the exact same `(model, harness, task, seed)` episode will not guarantee a 100% identical trajectory, call count, SPL, or single-episode pass/fail outcome**. Sources of run-to-run variance include LLM decoding/sampling stochasticity, non-deterministic chain-of-thought and tool-batching choices, upstream model or harness version updates, and real-time API/network latency fluctuations (which can affect `TIMEOUT` outcomes).
- **Expected Reproduction Behavior**: Independent re-runs are expected to reproduce the **overall performance hierarchy and qualitative findings** rather than bit-for-bit identical rollouts—for example, high reliability on zero-noise L1–L2, a sharp call-efficiency drop once L3–L6 real-car noise activates, and consistent multi-seed stability among top models (in our own independent cross-machine replication of `GPT-6.2 Astra (Low)` on `seed=100` across L1–L6, both testers achieved `6/6` passes with closely matched Mean SPL of `0.7989` vs. `0.7926`).

---

## Running Automated Verification Tests

```bash
# Standalone v2 benchmark platform suite (14 tests, no external skill repo required)
python -m unittest -v tests/test_benchmark_platform.py

# Legacy real-car skill integration suite (7 tests, requires ros2-car-pick skill)
python -m unittest -v tests/test_sim_e2e.py
```

### Camera sources for comparisons

Use `GET /api/frame.png` for measurements. The PNG and its headers describe one published frame.
`X-Frame-Seq`, `X-Frame-Ts` (server monotonic seconds) and `X-Sim-Time-S` identify the frame and its clocks.
`X-Frame-Source`, `X-Camera`, `X-Optics`, `X-Width` and `X-Height` describe the rendering path.
The viewer can hold an older frame during orbit updates. Check its own headers.

For a lens-correct GUI comparison, run `python -B sim_server.py --hd-lens --no-record` with a scene
that enables nonzero lens distortion. The viewer renders a larger field with scaled intrinsics and
the same distortion coefficients. Check for `gui-hd` and `lens-hd`. Without a wide map the GUI reports
`gui-hd-no-map`. Headless mode reports `headless-native`. Keep viewer downloads out of fitting inputs.

`shadow_video_studio.py sync-scene` saves each native PNG and its provenance in the scene report.
`record` stores the PNG in `first_b64` and timing in `first_meta`. The record timestamp is client receipt
time. Exposure time is unknown. Check `same_state_seq` before pairing a frame with a parallel state poll.
`compile` checks the input dimensions and writes `camera_frames.jsonl` alongside the presentation videos.
Old 640×480 streams without provenance remain playable and are marked unverified. Use the original
PNGs for measurements. A file resized before import cannot be identified from its dimensions alone.

### Optional C55 reference suction-cup visual (B11)

The original C55 suction-cup rendering remains the default. To opt into the
reference-shaped cup, use the nested car configuration:

```json
{
  "car": {
    "c55_reference_cup_visual": true,
    "nut_to_cup_mm": 17
  }
}
```

The reference mode has a nominal uncompressed 17 mm nut-bottom-to-lip distance,
with 16 and 18 mm supported through the same existing dimension field. The
visible external lip diameter is 21 mm. The upper sleeve, bellows, waist and
thin lip are approximate silhouette proportions, not separately measured
dimensions. The frosted bulk is rendered with a diffuse material and the
thin lip is translucent; the renderer does not model silicone subsurface
scattering or refraction. The original cup is selectable by setting
`c55_reference_cup_visual: false`. Specify the same `nut_to_cup_mm` when
comparing appearance only. The C55 random-scene builder also accepts the
boolean option and defaults to the nominal 17 mm when it is enabled; explicit
nested dimension overrides take precedence. Legacy end-effectors ignore the
visual option.

B11 retains the original hidden inertial mesh and all existing collision
geometries, cup-mouth site, constraints, friction and seal-coverage parameters.
In the standard C55 config the effective contact/coverage diameter is still
20 mm, distinct from the 21 mm visible OD. No new physical calibration or
suction model is implied. The visual overlay is non-colliding and massless,
and the existing spring moves the complete cup assembly; it does not
simulate deformation of the silicone wall.

Local offline regression:
```sh
python -B tests/test_reference_cup_visual.py
python -B tests/test_reference_cup_grasp.py
```

The grasp test runs pre-planned simulation trajectories on a temporary localhost
server with known targets, not image-driven autonomous pickup or a real vehicle.

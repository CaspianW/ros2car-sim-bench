"""HTTP control, benchmark evaluation, and rendering server for the Crobot MuJoCo 4.0 simulation."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import signal
import sys
import threading
import time
from urllib.parse import urlparse
import webbrowser

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from sim_engine import SimEngine, configure_mujoco_gl  # noqa: E402

configure_mujoco_gl()

VERSION = "0.3.0"
WEB_UI_PATH = HERE / "web_ui.html"


class SimHTTPServer(ThreadingHTTPServer):
    """Threaded HTTP server holding a reference to the active SimEngine."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address, RequestHandlerClass, engine, web_ui_path=WEB_UI_PATH):
        self.engine = engine
        self.web_ui_path = Path(web_ui_path)
        super().__init__(server_address, RequestHandlerClass)


class SimRequestHandler(BaseHTTPRequestHandler):
    """REST & binary frame endpoints for Web UI, fake_ros bridge, Agent observation, and Eval judge."""

    protocol_version = "HTTP/1.1"

    def address_string(self):
        return self.client_address[0]

    def log_message(self, format, *args):
        return

    def _send_bytes(self, status, data, content_type, extra_headers=None):
        body = data if isinstance(data, (bytes, bytearray)) else bytes(data)
        try:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, str(v))
            self.end_headers()
            if body:
                self.wfile.write(body)
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError, OSError):
            pass

    def _send_json(self, status, payload, extra_headers=None):
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send_bytes(status, raw, "application/json; charset=utf-8", extra_headers=extra_headers)

    def _read_json_body(self):
        try:
            length = int(self.headers.get("Content-Length", "0") or "0")
        except ValueError:
            raise ValueError("invalid Content-Length")
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        if not raw:
            return {}
        try:
            data = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            raise ValueError(f"invalid JSON body: {exc}") from exc
        if not isinstance(data, dict):
            raise ValueError("JSON body must be an object")
        return data

    def do_GET(self):
        path = urlparse(self.path).path
        engine = self.server.engine
        try:
            if path in ("/", "/index.html"):
                if not self.server.web_ui_path.is_file():
                    self._send_json(404, {"ok": False, "error": "web_ui.html not found"})
                    return
                html_bytes = self.server.web_ui_path.read_bytes()
                self._send_bytes(200, html_bytes, "text/html; charset=utf-8")
                return

            if path == "/api/health":
                health = engine.get_health()
                resp = {"ok": True, "version": VERSION}
                if isinstance(health, dict):
                    resp.update(health)
                resp.setdefault("ok", True)
                resp["version"] = VERSION
                self._send_json(200, resp)
                return

            if path == "/api/state":
                state = engine.get_state()
                self._send_json(200, state if isinstance(state, dict) else {})
                return

            if path == "/api/agent/observation":
                obs = engine.get_agent_observation(count_call=True)
                if isinstance(obs, dict) and obs.get("_http_status") == 409:
                    resp = {k: v for k, v in obs.items() if k != "_http_status"}
                    self._send_json(409, resp)
                    return
                self._send_json(200, obs if isinstance(obs, dict) else {})
                return

            if path == "/api/eval/status":
                ev = engine.get_eval_status()
                self._send_json(200, ev if isinstance(ev, dict) else {})
                return

            if path == "/api/eval/c55_pick_truth":
                truth = engine.get_c55_pick_truth()
                self._send_json(200, truth if isinstance(truth, dict) else {"ok": False})
                return

            if path == "/api/shadow/report":
                rep = engine.get_shadow_report()
                self._send_json(200, rep if isinstance(rep, dict) else {"ok": False})
                return

            if path == "/api/scene/export":
                cfg = engine.export_scene_config()
                task_slug = str(cfg.get("task") or cfg.get("preset") or "scene").replace('"', "")
                seed_val = cfg.get("seed", 2026)
                fname = f"{task_slug}_seed{seed_val}.json"
                raw = json.dumps(cfg, indent=2, ensure_ascii=False).encode("utf-8")
                self._send_bytes(
                    200,
                    raw,
                    "application/json; charset=utf-8",
                    extra_headers={"Content-Disposition": f'attachment; filename="{fname}"'},
                )
                return

            if path == "/api/frame.yuy2":
                raw, seq, ts, w, h = engine.get_frame_yuy2()
                if not raw:
                    self._send_json(503, {"ok": False, "error": "frame not ready"})
                    return
                self._send_bytes(
                    200,
                    raw,
                    "application/octet-stream",
                    extra_headers={
                        "X-Frame-Seq": str(int(seq)),
                        "X-Frame-Ts": f"{float(ts):.6f}",
                        "X-Width": str(int(w)),
                        "X-Height": str(int(h)),
                    },
                )
                return

            if path in ("/api/frame.png", "/api/view/first.png", "/api/view/first.jpg"):
                kind = {"/api/frame.png": "native", "/api/view/first.png": "viewer-png",
                        "/api/view/first.jpg": "viewer-jpg"}[path]
                raw, meta = engine.camera_packet(kind)
                if not raw or not meta:
                    self._send_json(503, {"ok": False, "error": "frame not ready"})
                    return
                headers = {
                    "X-Frame-Seq": str(meta["seq"]), "X-Frame-Ts": str(meta["ts"]),
                    "X-Sim-Time-S": str(meta["sim_s"]), "X-Frame-Source": meta["source"],
                    "X-Camera": meta["camera"], "X-Optics": meta["optics"],
                    "X-Width": str(meta["width"]), "X-Height": str(meta["height"]),
                }
                if kind == "viewer-png":
                    label = "hd" if meta["source"].startswith("gui-hd") else "native"
                    headers["Content-Disposition"] = f'attachment; filename="crobot_first_{label}.png"'
                self._send_bytes(200, raw, "image/jpeg" if kind == "viewer-jpg" else "image/png",
                                 extra_headers=headers)
                return

            if path == "/api/view/third.jpg":
                jpg = engine.get_view_jpg("third")
                if not jpg:
                    self._send_json(503, {"ok": False, "error": "third-person view not ready"})
                    return
                self._send_bytes(200, jpg, "image/jpeg")
                return

            if path == "/api/view/third.png":
                png = engine.get_view_png("third")
                if not png:
                    self._send_json(503, {"ok": False, "error": "third-person png not ready"})
                    return
                self._send_bytes(
                    200,
                    png,
                    "image/png",
                    extra_headers={"Content-Disposition": 'attachment; filename="crobot_third_hd.png"'},
                )
                return

            self._send_json(404, {"ok": False, "error": f"unknown endpoint: {path}"})
        except Exception as exc:
            self._send_json(500, {"ok": False, "error": str(exc)})

    def do_POST(self):
        path = urlparse(self.path).path
        engine = self.server.engine
        try:
            body = self._read_json_body()
        except ValueError as exc:
            self._send_json(400, {"ok": False, "error": str(exc)})
            return

        try:
            if path == "/api/cmd_vel":
                vx = float(body.get("vx", 0.0))
                wz = float(body.get("wz", 0.0))
                ttl_s = float(body.get("ttl_s", 0.45))
                res = engine.set_cmd_vel(vx, wz, ttl_s=ttl_s)
                if isinstance(res, dict) and res.get("_http_status") == 409:
                    self._send_json(409, {k: v for k, v in res.items() if k != "_http_status"})
                    return
                out = {"ok": True, "vx": vx, "wz": wz, "ttl_s": ttl_s}
                if isinstance(res, dict):
                    out.update(res)
                self._send_json(200, out)
                return

            if path == "/api/arm_position":
                if not all(k in body for k in ("x", "y", "z")):
                    self._send_json(400, {"ok": False, "error": "x, y, z are required"})
                    return
                x = float(body["x"])
                y = float(body["y"])
                z = float(body["z"])
                wait = bool(body.get("wait", False))
                timeout_s = float(body.get("timeout_s", 4.0))
                res = engine.set_arm_position(x, y, z, wait=wait, timeout_s=timeout_s)
                if isinstance(res, dict) and res.get("_http_status") == 409:
                    self._send_json(409, {k: v for k, v in res.items() if k != "_http_status"})
                    return
                out = {"ok": True, "x": x, "y": y, "z": z, "wait": wait}
                if isinstance(res, dict):
                    out.update(res)
                elif isinstance(res, bool):
                    out["ok"] = res
                self._send_json(200, out)
                return

            if path == "/api/pump":
                on = bool(body.get("on", False))
                res = engine.set_pump(on)
                if isinstance(res, dict) and res.get("_http_status") == 409:
                    self._send_json(409, {k: v for k, v in res.items() if k != "_http_status"})
                    return
                out = {"ok": True, "pump_on": on}
                if isinstance(res, dict):
                    out.update(res)
                self._send_json(200, out)
                return

            if path == "/api/shadow/step":
                res = engine.shadow_step(body)
                if isinstance(res, dict) and res.get("_http_status") == 409:
                    self._send_json(409, {k: v for k, v in res.items() if k != "_http_status"})
                    return
                self._send_json(200, res if isinstance(res, dict) else {"ok": False})
                return

            if path == "/api/scene/import":
                state = engine.import_scene_config(body, base_dir=HERE)
                cfg = state.get("scene_config", state) if isinstance(state, dict) else {}
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "task": cfg.get("task", cfg.get("preset")),
                        "seed": state.get("seed"),
                        "tag": state.get("tag", ""),
                        "episode_dir": state.get("episode_dir"),
                        "scene_config": cfg,
                    },
                )
                return

            if path == "/api/scene/config":
                res = engine.update_scene_config(body)
                state = res if isinstance(res, dict) else engine.get_state()
                cfg = state.get("scene_config", state) if isinstance(state, dict) else {}
                self._send_json(200, {"ok": True, "scene_config": cfg})
                return

            if path == "/api/scene/preset":
                preset = body.get("preset") or body.get("name") or body.get("task")
                if not preset:
                    self._send_json(400, {"ok": False, "error": "preset is required"})
                    return
                seed = body.get("seed")
                res = engine.load_preset(str(preset), seed=seed)
                state = res if isinstance(res, dict) else engine.get_state()
                cfg = state.get("scene_config", state) if isinstance(state, dict) else {}
                self._send_json(200, {"ok": True, "seed": state.get("seed"), "scene_config": cfg})
                return

            if path == "/api/scene/c55_random_pick":
                res = engine.setup_c55_random_pick(body)
                self._send_json(200, res if isinstance(res, dict) else {"ok": False})
                return

            if path == "/api/scene/reset":
                seed = body.get("seed")
                res = engine.reset_scene(seed=seed)
                state = res if isinstance(res, dict) else engine.get_state()
                cfg = state.get("scene_config", state) if isinstance(state, dict) else {}
                self._send_json(200, {"ok": True, "seed": state.get("seed"), "scene_config": cfg})
                return

            if path == "/api/eval/reset":
                task = body.get("task") or body.get("preset") or body.get("name")
                seed = body.get("seed")
                tag = body.get("tag")
                expose_vac = body.get("expose_vacuum_sensor")
                expose_tactile = body.get("expose_tactile_stall")
                ev = engine.eval_reset(
                    task=task,
                    seed=seed,
                    tag=tag,
                    expose_vacuum_sensor=expose_vac,
                    expose_tactile_stall=expose_tactile,
                )
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "task": ev.get("task"),
                        "seed": ev.get("seed"),
                        "tag": ev.get("tag", ""),
                        "episode_dir": ev.get("episode_dir"),
                        "eval": ev,
                    },
                )
                return

            if path == "/api/blocks/batch":
                res = engine.batch_add_blocks(body)
                state = res if isinstance(res, dict) else engine.get_state()
                cfg = state.get("scene_config", state) if isinstance(state, dict) else {}
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "scene_config": cfg,
                        "blocks": state.get("blocks", []) if isinstance(state, dict) else [],
                        "count": len(cfg.get("blocks", [])) if isinstance(cfg, dict) else 0,
                    },
                )
                return

            if path == "/api/blocks/randomize":
                res = engine.randomize_blocks(body)
                state = res if isinstance(res, dict) else engine.get_state()
                cfg = state.get("scene_config", state) if isinstance(state, dict) else {}
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "scene_config": cfg,
                        "blocks": state.get("blocks", []) if isinstance(state, dict) else [],
                        "count": len(cfg.get("blocks", [])) if isinstance(cfg, dict) else 0,
                    },
                )
                return

            if path == "/api/camera/orbit":
                res = engine.set_camera_orbit(body)
                out = {"ok": True}
                if isinstance(res, dict):
                    out["orbit"] = res
                self._send_json(200, out)
                return

            self._send_json(404, {"ok": False, "error": f"unknown endpoint: {path}"})
        except ValueError as exc:
            self._send_json(400, {"ok": False, "error": str(exc)})
        except Exception as exc:
            self._send_json(500, {"ok": False, "error": str(exc)})


def start_server(
    host="127.0.0.1",
    port=8765,
    preset="yellow_green_cubes",
    pitch_deg=None,
    config_path=None,
    seed=2026,
    tag="",
    headless=False,
    expose_vacuum_sensor=False,
    expose_tactile_stall=False,
    enable_perceive_overlay=False,
    record_dir=None,
    run_engine_in_background=True,
    hd_lens=False,
):
    """Create SimEngine + SimHTTPServer; HTTP serves in background thread."""
    engine = SimEngine(
        preset=preset,
        pitch_deg=pitch_deg,
        config_path=config_path,
        seed=seed,
        tag=tag,
        headless=headless,
        hd_lens=hd_lens,
        expose_vacuum_sensor=expose_vacuum_sensor,
        expose_tactile_stall=expose_tactile_stall,
        enable_perceive_overlay=enable_perceive_overlay,
        record_dir=record_dir,
    )
    if run_engine_in_background:
        engine.start()
    try:
        httpd = SimHTTPServer((host, int(port)), SimRequestHandler, engine=engine)
    except Exception:
        engine.stop()
        raise

    thread = threading.Thread(target=httpd.serve_forever, name="sim-http-server", daemon=True)
    thread.start()
    httpd._serve_thread = thread
    return httpd, engine


def main(argv=None):
    parser = argparse.ArgumentParser(description="Crobot MuJoCo 4.0 Simulation & Benchmark Server (v2)")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    parser.add_argument("--preset", default="bench_l1_arm_pick", help="Initial scene preset")
    parser.add_argument("--task", default=None, help="Alias for --preset (e.g. bench_l1_arm_pick .. bench_l6_dual_sort)")
    parser.add_argument("--config", default=None, help="Load complete declarative JSON/YAML scene config file")
    parser.add_argument("--seed", type=int, default=2026, help="Deterministic RNG seed (default: 2026)")
    parser.add_argument("--tag", default="", help="Run tag for episode recording directory")
    parser.add_argument("--pitch", type=float, default=None, help="Initial camera pitch in degrees")
    parser.add_argument("--headless", action="store_true", help="Headless mode (no browser, skip 3rd-person view)")
    parser.add_argument("--hd-lens", action="store_true",
                        help="Apply calibrated lens distortion to the GUI first-person HD view")
    parser.add_argument("--no-browser", action="store_true", help="Do not open Web UI in browser")
    parser.add_argument("--record-dir", default=str(HERE / "episodes"), help="Directory for automatic episode recording (default: ./episodes)")
    parser.add_argument("--no-record", action="store_true", help="Disable automatic episode trajectory recording")
    parser.add_argument("--expose-vacuum-sensor", action="store_true", help="Include vacuum_sealed in /api/agent/observation")
    parser.add_argument("--expose-tactile-stall", action="store_true", help="Expose block-contact tactile stall & encoder feedback (default: False)")
    parser.add_argument("--enable-perceive-overlay", action="store_true", help="Enable optional live perceive_cup telemetry")
    args = parser.parse_args(argv)

    chosen_preset = args.task if args.task else args.preset
    headless = bool(args.headless)
    record_dir = None if args.no_record else args.record_dir

    # HTTP server runs in background thread; MuJoCo + OpenGL run on MAIN thread (macOS/Linux/Windows safe)
    httpd, engine = start_server(
        host=args.host,
        port=args.port,
        preset=chosen_preset,
        pitch_deg=args.pitch,
        config_path=args.config,
        seed=args.seed,
        tag=args.tag,
        headless=headless,
        hd_lens=args.hd_lens,
        expose_vacuum_sensor=args.expose_vacuum_sensor,
        expose_tactile_stall=args.expose_tactile_stall,
        enable_perceive_overlay=args.enable_perceive_overlay,
        record_dir=record_dir,
        run_engine_in_background=False,
    )
    actual_port = httpd.server_address[1]
    ui_host = "127.0.0.1" if args.host in ("0.0.0.0", "::", "") else args.host
    url = f"http://{ui_host}:{actual_port}/"

    def _handle_sig(_signum, _frame):
        engine.stop()

    signal.signal(signal.SIGINT, _handle_sig)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_sig)

    def _post_ready():
        try:
            engine.wait_ready(timeout=20.0)
            h = engine.get_health()
            print(
                f"[ros2car_sim] Web UI & API listening on {url} "
                f"(task={h.get('task')}, seed={h.get('seed')}, headless={headless}, recording={h.get('recording')})",
                flush=True,
            )
            if not headless and not args.no_browser:
                webbrowser.open(url)
        except Exception:
            pass

    threading.Thread(target=_post_ready, name="sim-ready-notifier", daemon=True).start()

    try:
        engine.run_forever()
    except KeyboardInterrupt:
        engine.stop()
    finally:
        print("[ros2car_sim] Shutting down...", flush=True)
        try:
            httpd.shutdown()
            httpd.server_close()
        finally:
            engine.stop()


if __name__ == "__main__":
    main()

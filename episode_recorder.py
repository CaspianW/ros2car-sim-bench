"""Automatic local episode trajectory & frame recorder (`./episodes/`)."""
from datetime import datetime
import json
from pathlib import Path
import re
import threading


def _slug(value, default="run"):
    s = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value or "").strip()).strip("_")
    return s[:48] if s else default


class EpisodeRecorder:
    """Thread-safe recorder writing frames/, trajectory.jsonl, and live final_eval.json per episode."""

    def __init__(self, root_dir=None):
        self._lock = threading.Lock()
        self._root_dir = Path(root_dir).resolve() if root_dir else None
        self._episode_dir = None
        self._frames_dir = None
        self._traj_path = None
        self._final_path = None
        self._step_idx = 0

    @property
    def enabled(self):
        return self._root_dir is not None

    @property
    def episode_dir(self):
        with self._lock:
            return str(self._episode_dir) if self._episode_dir is not None else None

    def start_episode(self, *, task, seed, tag="", init_png=None, eval_status=None, config_snapshot=None):
        with self._lock:
            self._step_idx = 0
            if self._root_dir is None:
                self._episode_dir = None
                self._frames_dir = None
                self._traj_path = None
                self._final_path = None
                return None

            self._root_dir.mkdir(parents=True, exist_ok=True)
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            tag_s = _slug(tag, default="run")
            task_s = _slug(task, default="custom")
            base_name = f"{ts}__{tag_s}__{task_s}__seed{int(seed)}"
            ep_dir = self._root_dir / base_name
            suffix = 1
            while ep_dir.exists():
                ep_dir = self._root_dir / f"{base_name}_{suffix:02d}"
                suffix += 1

            frames_dir = ep_dir / "frames"
            frames_dir.mkdir(parents=True, exist_ok=True)
            self._episode_dir = ep_dir
            self._frames_dir = frames_dir
            self._traj_path = ep_dir / "trajectory.jsonl"
            self._final_path = ep_dir / "final_eval.json"

            if init_png:
                (frames_dir / "step_0000_init.png").write_bytes(init_png)
            self._traj_path.write_text("", encoding="utf-8")
            self._write_final_locked(eval_status, config_snapshot)
            return str(ep_dir)

    def record_step(
        self,
        *,
        wall_time_s,
        sim_time_s,
        endpoint,
        request_data,
        agent_obs,
        eval_status,
        terminated,
        failed_reason,
        config_snapshot=None,
        before_png=None,
        after_png=None,
    ):
        with self._lock:
            if self._episode_dir is None:
                return None
            self._step_idx += 1
            idx = self._step_idx
            before_rel = None
            after_rel = None
            if before_png and self._frames_dir is not None:
                bname = f"step_{idx:04d}_before.png"
                (self._frames_dir / bname).write_bytes(before_png)
                before_rel = f"frames/{bname}"
            if after_png and self._frames_dir is not None:
                aname = f"step_{idx:04d}_after.png"
                (self._frames_dir / aname).write_bytes(after_png)
                after_rel = f"frames/{aname}"

            ev_summary = {}
            if isinstance(eval_status, dict):
                ev_summary = {
                    "task": eval_status.get("task"),
                    "success": eval_status.get("success"),
                    "strict_score": eval_status.get("strict_score"),
                    "spl_score": eval_status.get("spl_score"),
                    "diagnostic_stage_score": eval_status.get("diagnostic_stage_score"),
                    "total_calls": eval_status.get("total_calls"),
                    "action_count": eval_status.get("action_count"),
                    "terminated": eval_status.get("terminated"),
                    "failed_reason": eval_status.get("failed_reason"),
                }

            rec = {
                "step_idx": idx,
                "wall_time_s": round(float(wall_time_s), 4),
                "sim_time_s": round(float(sim_time_s), 4),
                "endpoint": str(endpoint),
                "request": request_data if request_data is not None else {},
                "agent_obs": agent_obs if agent_obs is not None else {},
                "eval_summary": ev_summary,
                "terminated": bool(terminated),
                "failed_reason": failed_reason,
                "before_frame": before_rel,
                "after_frame": after_rel,
            }
            with open(self._traj_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            self._write_final_locked(eval_status, config_snapshot)
            return idx

    def update_final_eval(self, eval_status, config_snapshot=None):
        with self._lock:
            if self._episode_dir is None:
                return
            self._write_final_locked(eval_status, config_snapshot)

    def _write_final_locked(self, eval_status, config_snapshot):
        if self._final_path is None:
            return
        payload = dict(eval_status or {})
        payload["episode_dir"] = str(self._episode_dir)
        payload["recorded_steps"] = int(self._step_idx)
        if config_snapshot is not None:
            payload["config_snapshot"] = config_snapshot
        tmp_path = self._final_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp_path.replace(self._final_path)

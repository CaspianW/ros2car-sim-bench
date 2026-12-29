"""Offline report and compositor checks with synthetic frames only."""
import base64
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import shadow_video_studio as studio


def receipt(status, decided, accepted, reason=None):
    return dict(receipt_status=status, firmware_decided=decided, accepted_by_firmware=accepted,
                dropped_reason=reason, arrived=status == "arrived", cmd_type="arm")


ROWS = [
    receipt("queued", False, False),
    receipt("timeout", False, False),
    receipt("timeout", True, True),
    receipt("rejected", True, False, "z_floor_stop"),
    receipt("arrived", True, True),
    dict(accepted_by_firmware=False, dropped_reason="legacy", cmd_type="arm"),
    dict(accepted_by_firmware=True, cmd_type="arm"),
]


def report(trace=(), engine=None):
    return studio._build_fidelity_report(
        real_recs=[], sim_recs=[], trace_recs=[dict(cmd_type="arm", sim=s) for s in trace],
        shadow_report=engine, perceive_events=[], block_top_centers={}, compiled_frames=0,
        duration_s=0, fps=10, speed=1, trim_idle_sec=0, idle_stats={}, timeline_mode="manual", sync_dts=[])


class FirmwareReporting(unittest.TestCase):
    def test_trace_and_engine(self):
        engine = dict(step_count=7, accepted_count=3, dropped_count=2, pending_count=2,
                      dropped_by_reason={"z_floor_stop": 1, "legacy": 1}, steps=ROWS)
        for r in (report(ROWS), report(engine=engine), report(ROWS, engine)):
            with self.subTest(source=r["shadow_commands"]["shadow_report_step_count"]):
                sc = r["shadow_commands"]
                print(json.dumps(sc))
                self.assertEqual(sc["firmware_dropped_count"], 2)
                self.assertEqual(sc["firmware_pending_count"], 2)
                self.assertEqual(sc["firmware_accepted_count"], 3)
                self.assertEqual(sc["firmware_accept_rate_pct"], 60.)
                self.assertEqual(sc["dropped_by_reason"], engine["dropped_by_reason"])

    def test_pending_only(self):
        r = report(ROWS[:2])
        self.assertIsNone(r["shadow_commands"]["firmware_accept_rate_pct"])
        md = studio._render_fidelity_markdown(r)
        self.assertNotIn("None%", md)
        self.assertIn("Pending", md)
        self.assertFalse(studio._extract_compact_sim_state(ROWS[0])["firmware_decided"])

    def test_compile_badges(self):
        for source in ("trace", "engine", "poll"):
            with self.subTest(source=source), tempfile.TemporaryDirectory() as d:
                self.compile_fixture(Path(d), source)

    def compile_fixture(self, root, source="trace"):
        img = np.full((480, 640, 3), 48, np.uint8)
        raw = base64.b64encode(cv2.imencode(".jpg", img)[1]).decode()
        ts = [10000 + i*100 for i in range(len(ROWS))]
        real, sim, trace = [root / (s + ".jsonl") for s in ("synthetic", "sim", "trace")]
        with real.open("w") as a, sim.open("w") as b, trace.open("w") as c:
            for t, row in zip(ts, ROWS):
                print(json.dumps(dict(ts_ms=t, b64=raw)), file=a)
                print(json.dumps(dict(ts_ms=t, first_b64=raw, third_b64=raw,
                                      state=dict(arm_cmd_xyz=[260, 0, 60], **(
                                          row if source == "poll" else {"accepted_by_firmware": True})))), file=b)
                print(json.dumps(dict(ts_ms=t, cmd_type="arm", sim=row)), file=c)
        args = []
        if source == "trace":
            args = ["--shadow-trace", str(trace)]
        elif source == "engine":
            sr = dict(step_count=7, accepted_count=3, dropped_count=2, pending_count=2,
                      dropped_by_reason={"z_floor_stop": 1, "legacy": 1},
                      steps=[dict(ts_ms=t, **row) for t, row in zip(ts, ROWS)])
            (root / "shadow_report.json").write_text(json.dumps(sr))
        with patch.object(studio, "_draw_pill_badge", wraps=studio._draw_pill_badge) as badge:
            with redirect_stdout(io.StringIO()):
                code = studio.main(["compile", "--real-stream", str(real), "--sim-stream", str(sim),
                                    *args, "--out-dir", str(root), "--fps", "10"])
            self.assertEqual(code, 0)
        labels = [c.args[3] for c in badge.call_args_list if c.args[3].startswith("FW ")]
        stream = cv2.VideoCapture(str(root / "video_real_vs_sim_3pane.mp4"))
        count = 0
        try:
            while stream.read()[0]:
                count += 1
        finally:
            stream.release()
        print(source, "decoded", count, "badges", labels)
        self.assertEqual(count, len(ROWS))
        self.assertEqual(labels, ["FW PENDING", "FW PENDING", "FW ACCEPTED",
                                  "FW DROP: z_floor_stop", "FW ACCEPTED", "FW DROP: legacy", "FW ACCEPTED"])


if __name__ == "__main__":
    unittest.main()

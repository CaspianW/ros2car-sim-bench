"""Offline checks for recorder receipts and the last corrected receive-time pair."""
import base64
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import shadow_video_studio as studio


class RecorderTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.status = self.root / "_sim_recorder_status.json"
        self.stream = self.root / "_sim_stream.jsonl"
        self.png = cv2.imencode(".png", np.zeros((480, 640, 3), np.uint8))[1].tobytes()

    def stop(self, expected):
        result = io.StringIO()
        with redirect_stdout(result):
            rc = studio.main(["record", "stop", "--out-dir", str(self.root), "--timeout", "0"])
        self.assertEqual(rc, 0 if expected else 1)
        data = json.loads(result.getvalue())
        self.assertIs(data["verified_close"], expected)
        self.assertEqual(data["status"], "SIM_RECORDING_STOPPED" if expected else "SIM_STOP_UNCONFIRMED")

    def record(self, storage, poll):
        def state(*args):
            (self.root / "_sim_record.stop").touch()
            return poll

        meta = dict(endpoint="/api/frame.png", original_wh=[640, 480], encoding="png", seq=3,
                    sha256=hashlib.sha256(self.png).hexdigest(), received_unix_ns=1000000)
        with patch.object(studio, "_fetch_native", return_value=(self.png, None, meta)), \
                patch.object(studio, "_http_bytes", return_value=self.png), \
                patch.object(studio, "_http_json", side_effect=state), \
                patch.object(studio, "_fetch_and_save_shadow_report"):
            self.assertEqual(studio._record_worker("http://127.0.0.1", self.root, 4, 1, storage), 0)
        (self.root / "shadow_report.json").write_text("{}")
        self.stop(True)
        return json.loads(self.status.read_bytes())["last_frame"]["state"]

    def test_missing_attachment_and_missing_payload(self):
        state = self.record("packed", {"frame_seq": 3})
        self.assertNotIn("attached_block", state)
        self.assertEqual(studio._attachment_status(state), "UNKNOWN")
        self.stream.with_suffix(".frames").rename(self.root / "held.frames")
        self.stop(False)

    def test_explicit_null_and_modified_inline(self):
        state = self.record("inline", {"frame_seq": 3, "attached_block": None})
        self.assertIn("attached_block", state)
        self.assertEqual(studio._attachment_status(state), "NONE")
        self.assertEqual(studio._attachment_status({"attached_block": "test"}), "ATTACHED")
        with self.stream.open("ab") as f:
            f.write(b"\n")
        self.stop(False)

    def test_receipt_without_stream_and_legacy_recovery(self):
        self.status.write_text(json.dumps(dict(state="STOPPED", frames=1)))
        self.stop(False)
        self.stream.write_text(json.dumps(dict(ts_ms=0, first_b64=base64.b64encode(self.png).decode())))
        self.stop(False)
        records, info = studio._media_index(self.stream, sim=True)
        self.assertFalse(info["verified_close"])
        self.assertEqual(records[0]["first_b64"].read(), self.png)


class TimelineTests(unittest.TestCase):
    def test_both_lag_directions_and_trim(self):
        shared = [0, 247, 495, 727]
        for real, sim in ((shared, shared + [1100]), (shared + [1100], shared)):
            for grid in ([0, 250, 500], [0]):
                with self.subTest(real=real, grid=grid):
                    exact = studio._last_exact_indices(real, sim, 0)
                    plan, _, pair, equal = studio._video_samples(
                        [(t, False) for t in grid], real, sim, 0, False, False, exact)
                    self.assertEqual(pair, equal)
                    self.assertEqual(plan[pair], (727, False, 3, 3))
                    self.assertEqual(plan[-1][2:], (len(real) - 1, len(sim) - 1))

    def test_equal_time_earlier_than_later_nearest_pair(self):
        real, sim = [0, 120, 500, 700], [0, 120, 510, 800]
        exact = studio._last_exact_indices(real, sim, 0)
        plan, _, pair, equal = studio._video_samples(
            [(0, False), (500, False)], real, sim, 0, False, False, exact)
        self.assertEqual(plan[equal], (120, False, 1, 1))
        self.assertEqual(plan[pair][2:], (2, 2))
        self.assertEqual(plan[-1][2:], (3, 3))

    def test_offset_duplicate_and_no_overlap(self):
        self.assertEqual(studio._last_exact_indices([0, 100, 100], [90, 190, 190], 90), (2, 2))
        self.assertIsNone(studio._last_exact_indices([0, 100], [40, 140], 0))
        plan, _, pair, equal = studio._video_samples(
            [(800, False)], [0, 100], [700, 800], 0, False, True, None)
        self.assertEqual(len(plan), 1)
        self.assertIsNone(pair)
        self.assertIsNone(equal)


if __name__ == "__main__":
    unittest.main()

"""Loopback checks for the command that owns each arm receipt and native frame."""
import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
import threading
import unittest
from urllib.request import build_opener, ProxyHandler, Request

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import sim_server


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


class ShadowReceipts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server, cls.e = sim_server.start_server(host="127.0.0.1", port=0,
            preset="c55_twin_31deg", seed=2026, headless=True, record_dir=None)
        cls.base = "http://127.0.0.1:%d" % cls.server.server_port

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.e.stop()

    def post(self, path, **data):
        req = Request(self.base + "/api/" + path, json.dumps(data).encode(),
                      {"Content-Type": "application/json"})
        with build_opener(ProxyHandler({})).open(req, timeout=12) as r:
            return json.load(r)

    def setUp(self):
        e = self.e
        self.post("scene/preset", preset="c55_twin_31deg", seed=2026)
        self.post("scene/config", blocks=[])
        self.assertFalse(e.get_state()["blocks"])
        self.sent, self.frames = [], {}
        self.entered, self.release = threading.Event(), threading.Event()
        self.first, self.second = threading.Event(), threading.Event()
        self.reset_sent = threading.Event()
        enqueue, drain, render = e._enqueue_cmd, e._drain_commands, e._render_and_publish

        def log_send(kind, payload, evt=None):
            enqueue(kind, payload, evt)
            if kind == "reset_scene":
                self.reset_sent.set()
            if kind == "arm_pos":
                self.sent.append(list(payload[:3]))
                (self.first if len(self.sent) == 1 else self.second).set()

        def log_render(*a, **kw):
            render(*a, **kw)
            png, m = e.camera_packet("native")
            st = e.get_state()
            self.frames[m["seq"]] = (sha(png), st["arm_cmd_xyz"], st["arm_actual_xyz"])

        def pause(ctx):
            self.entered.set()
            self.release.wait(6)
            return drain(ctx)

        e._enqueue_cmd, e._render_and_publish = log_send, log_render
        self.addCleanup(setattr, e, "_enqueue_cmd", enqueue)
        self.addCleanup(setattr, e, "_render_and_publish", render)
        self.addCleanup(setattr, e, "_drain_commands", drain)
        self.addCleanup(self.release.set)

        def freeze():
            e._drain_commands = pause
            self.assertTrue(self.entered.wait(2))
            png, m = e.camera_packet("native")
            st = e.get_state()
            self.frames[m["seq"]] = (sha(png), st["arm_cmd_xyz"], st["arm_actual_xyz"])
        self.freeze = freeze

    def arm(self, xyz, **options):
        s = self.post("shadow/step", cmd_type="arm", payload={"xyz": xyz},
                      capture_frame=True, **options)
        print(json.dumps({k: v for k, v in s.items() if k != "frame_png_b64"}))
        return s

    def check_frame(self, s):
        digest = sha(base64.b64decode(s["frame_png_b64"]))
        self.assertEqual((digest, s["sim_cmd_xyz"], s["sim_pose_xyz"]), self.frames[s["frame_seq"]])
        print("verified native frame", s["frame_seq"], digest)

    def test_reset_order(self):
        self.freeze()
        with ThreadPoolExecutor(2) as pool:
            try:
                reset = pool.submit(self.post, "scene/reset", seed=3094)
                self.assertTrue(self.reset_sent.wait(2))
                move = pool.submit(self.arm, [260, 0, 60])
                # Give a premature submission a chance to enter the same queue.
                self.first.wait(.3)
            finally:
                self.release.set()
            reset.result()
            step = move.result()
        self.assertEqual(step["receipt_status"], "arrived")
        state = self.e.get_state()
        self.assertEqual(state["arm_cmd_xyz"], [260, 0, 60])
        self.assertEqual((state["seed"], state["action_count"]), (3094, 1))
        self.assertEqual(self.e.get_shadow_report()["step_count"], 1)
        capture = self.post("shadow/step", cmd_type="capture")
        self.assertEqual([step["seq"], capture["seq"]], [1, 2])
        self.assertEqual(self.e.get_state()["action_count"], 1)

    def test_reset_supersedes_old_move(self):
        self.freeze()
        with ThreadPoolExecutor(2) as pool:
            try:
                move = pool.submit(self.arm, [270, -40, 25])
                self.assertTrue(self.first.wait(2))
                reset = pool.submit(self.post, "scene/reset", seed=3095)
                self.assertTrue(self.reset_sent.wait(2))
            finally:
                self.release.set()
            reset.result()
            self.assertEqual(move.result()["receipt_status"], "superseded")
        self.assertEqual(self.e.get_shadow_report()["step_count"], 0)
        self.assertEqual(self.e.get_state()["action_count"], 0)
        self.assertEqual(self.arm([255, 0, 90])["seq"], 1)
        self.assertEqual(self.e.get_state()["action_count"], 1)

    def test_pump_pair(self):
        for enabled in (True, False):
            with self.subTest(drop=enabled):
                self.post("scene/preset", preset="c55_twin_31deg", seed=2026)
                self.post("scene/config", blocks=[], firmware={"post_pump_drop_first_move": enabled})
                self.sent.clear()
                start = self.arm([260, 0, 45])
                for on in (True, False):
                    self.post("shadow/step", cmd_type="pump", payload={"on": on})
                end = self.arm([250, 0, 110])
                later = self.arm([270, 0, 80])
                print("drop", enabled, "sent", self.sent)
                self.assertEqual(self.sent, [[260, 0, 45], [250, 0, 110], [270, 0, 80]])
                self.assertTrue(start["arrived"] and later["arrived"] and later["accepted_by_firmware"])
                self.assertAlmostEqual(later["sim_pose_xyz"][2], 80, delta=5)
                self.assertEqual(end["accepted_by_firmware"], not enabled)
                self.assertEqual(end["dropped_reason"], "post_pump_uart_drop" if enabled else None)
                self.assertAlmostEqual(end["sim_pose_xyz"][2], start["sim_pose_xyz"][2] if enabled else 110,
                                       delta=2 if enabled else 5)
                self.assertEqual(end["arrived"], not enabled)
                for s in (start, end, later):
                    self.check_frame(s)

    def test_concurrent(self):
        self.freeze()
        with ThreadPoolExecutor(2) as pool:
            try:
                a = pool.submit(self.arm, [265, 50, 20], seq=71)
                self.assertTrue(self.first.wait(2))
                b = pool.submit(self.arm, [250, -45, 90], seq=72)
                self.assertTrue(self.second.wait(2))
            finally:
                self.release.set()
            first, last = a.result(), b.result()
        self.assertFalse(first["arrived"])
        self.assertTrue(first["accepted_by_firmware"])
        self.assertEqual(first["receipt_status"], "superseded")
        self.assertNotEqual(first["sim_cmd_xyz"], last["sim_cmd_xyz"])
        self.assertTrue(last["arrived"])
        self.assertEqual(last["sim_cmd_xyz"], [250, -45, 90])
        self.assertLess(first["frame_seq"], last["frame_seq"])
        for s in (first, last):
            self.check_frame(s)

    def test_floor_and_serial(self):
        a = self.arm([265, 50, 20])
        b = self.arm([250, -45, 90])
        c = self.arm([250, 0, -25])
        self.assertTrue(a["arrived"] and b["arrived"])
        self.assertEqual(a["sim_cmd_xyz"], [265, 50, 20])
        self.assertEqual(b["sim_cmd_xyz"], [250, -45, 90])
        self.assertFalse(c["accepted_by_firmware"])
        self.assertEqual(c["dropped_reason"], "z_floor_stop")
        self.assertFalse(c["arrived"])
        self.assertFalse(c["stalled"])
        for s in (a, b, c):
            self.check_frame(s)

    def test_queue(self):
        self.freeze()
        s = self.arm([250, 0, -25], wait_settle=False)
        self.assertFalse(s["accepted_by_firmware"])
        self.assertFalse(s["firmware_decided"])
        self.assertEqual(s["receipt_status"], "queued")
        self.assertFalse(s["arrived"])
        report = self.e.get_shadow_report()
        self.assertEqual((report["accepted_count"], report["dropped_count"], report["pending_count"]),
                         (0, 0, 1))
        self.check_frame(s)
        self.release.set()
        self.assertEqual(self.arm([260, 0, 70])["receipt_status"], "arrived")

    def test_timeout(self):
        self.freeze()
        s = self.arm([250, 0, 50], timeout_s=.1)
        self.assertFalse(s["arrived"])
        self.assertFalse(s["accepted_by_firmware"])
        self.assertEqual(s["receipt_status"], "timeout")
        self.check_frame(s)

    def test_timeout_after_acceptance(self):
        drain = self.e._drain_commands
        gated = threading.Event()

        def hold_motion(ctx):
            result = drain(ctx)
            if ctx["arm_waiters"]:
                gated.set()
                self.release.wait(5)
            return result

        self.e._drain_commands = hold_motion
        try:
            s = self.arm([260, 0, 35], timeout_s=.4)
            self.assertTrue(gated.is_set())
            self.assertTrue(s["accepted_by_firmware"] and s["firmware_decided"])
            self.assertFalse(s["arrived"])
            self.assertEqual(s["receipt_status"], "timeout")
            self.assertEqual(s["frame_phase"], "before_enqueue")
        finally:
            self.release.set()
        self.assertTrue(self.arm([260, 0, 90])["arrived"])

    def test_rejected_move_does_not_replace_accepted_move(self):
        self.freeze()
        with ThreadPoolExecutor(2) as pool:
            try:
                a = pool.submit(self.arm, [265, 50, 20])
                self.assertTrue(self.first.wait(2))
                b = pool.submit(self.arm, [250, 0, -25])
                self.assertTrue(self.second.wait(2))
            finally:
                self.release.set()
            first, last = a.result(), b.result()
        self.assertTrue(first["arrived"])
        self.assertFalse(last["arrived"] or last["accepted_by_firmware"])
        self.assertEqual(last["frame_phase"], "after_drop")
        self.assertLess(last["frame_seq"], first["frame_seq"])
        for s in (first, last):
            self.check_frame(s)

    def test_public_mask(self):
        s = self.post("arm_position", x=250, y=0, z=-25, wait=True)
        self.assertTrue(s["ok"])
        self.assertEqual(s["arm_actual_xyz"], [250, 0, -25])
        self.assertFalse(s["accepted_by_firmware"])
        self.assertNotIn("sim_pose_xyz", s)


if __name__ == "__main__":
    unittest.main()

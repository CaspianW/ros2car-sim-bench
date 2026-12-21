"""Unit tests for sim_bridge.py against real ros2-car-pick $ROS2CAR_ROS_ENV and script command patterns."""
import contextlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import io
import json
from pathlib import Path
import sys
import threading
import unittest

REPO_DIR = Path(__file__).resolve().parent.parent
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

import sim_bridge  # noqa: E402


REAL_ROS2CAR_ROS_ENV = (
    "mkdir -p /dev/shm/rcllog 2>/dev/null; "
    "export ROS_LOG_DIR=/dev/shm/rcllog; "
    "source /opt/ros/humble/setup.bash; "
    "source /home/pi/crobot_ws_ros2/install/setup.bash; "
    "export ROS_DOMAIN_ID=10; "
    "export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp;"
)


class _RecordingSimHandler(BaseHTTPRequestHandler):
    records = []

    def log_message(self, format, *args):
        return

    def do_GET(self):
        self.__class__.records.append(("GET", self.path, None))
        if self.path == "/api/health":
            body = json.dumps({"ok": True}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self):
        n = int(self.headers.get("Content-Length", "0") or "0")
        raw = self.rfile.read(n) if n > 0 else b"{}"
        payload = json.loads(raw.decode("utf-8"))
        self.__class__.records.append(("POST", self.path, payload))
        body = json.dumps({"ok": True}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class SimBridgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = HTTPServer(("127.0.0.1", 0), _RecordingSimHandler)
        cls.port = cls.srv.server_address[1]
        cls.sim_uri = f"sim://127.0.0.1:{cls.port}"
        cls.thread = threading.Thread(target=cls.srv.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def setUp(self):
        _RecordingSimHandler.records.clear()

    def _run(self, remote_cmd):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = sim_bridge.main([self.sim_uri, remote_cmd])
        return rc, out.getvalue(), err.getvalue()

    def test_01_move_press_pump_with_full_ros_env(self):
        """move.sh, press.sh, and pump.sh with full $ROS2CAR_ROS_ENV (incl. mkdir -p /dev/shm/rcllog) succeed in order."""
        rc_m, _, err_m = self._run(
            f'{REAL_ROS2CAR_ROS_ENV} timeout 15 ros2 topic pub --once /position geometry_msgs/msg/Point "{{x: 160, y: 0, z: 135}}" --keep-alive 2'
        )
        self.assertEqual(rc_m, 0, err_m)

        rc_pr, _, err_pr = self._run(
            f"{REAL_ROS2CAR_ROS_ENV} timeout 15 ros2 topic pub --once /position geometry_msgs/msg/Point '{{x: 250.0, y: -12, z: -14}}' --keep-alive 2"
        )
        self.assertEqual(rc_pr, 0, err_pr)

        rc_p, _, err_p = self._run(
            f"{REAL_ROS2CAR_ROS_ENV} timeout 15 ros2 service call /set_arm_cup std_srvs/srv/SetBool '{{data: true}}'"
        )
        self.assertEqual(rc_p, 0, err_p)

        self.assertEqual(
            _RecordingSimHandler.records,
            [
                ("POST", "/api/arm_position", {"x": 160.0, "y": 0.0, "z": 135.0, "wait": True}),
                ("POST", "/api/arm_position", {"x": 250.0, "y": -12.0, "z": -14.0, "wait": True}),
                ("POST", "/api/pump", {"on": True}),
            ],
        )

    def test_02_release_drop_and_single_ssh_fast_suck_order(self):
        """grasp_descend single-SSH fast_suck and release.sh --mode drop execute every segment in strict order."""
        fast_suck_cmd = (
            f"{REAL_ROS2CAR_ROS_ENV} "
            "timeout 15 ros2 service call /set_arm_cup std_srvs/srv/SetBool '{data: true}' >/dev/null && "
            'timeout 15 ros2 topic pub --once /position geometry_msgs/msg/Point "{x: 268, y: -14, z: -15}" --keep-alive 1 >/dev/null && '
            "sleep 0.02 && "
            'timeout 15 ros2 topic pub --once /position geometry_msgs/msg/Point "{x: 268, y: -14, z: -15}" --keep-alive 1 >/dev/null && '
            "sleep 0.02 && "
            'timeout 15 ros2 topic pub --once /position geometry_msgs/msg/Point "{x: 268, y: -14, z: 72}" --keep-alive 2 >/dev/null'
        )
        rc_s, _, err_s = self._run(fast_suck_cmd)
        self.assertEqual(rc_s, 0, err_s)
        self.assertEqual(
            _RecordingSimHandler.records,
            [
                ("POST", "/api/pump", {"on": True}),
                ("POST", "/api/arm_position", {"x": 268.0, "y": -14.0, "z": -15.0, "wait": True}),
                ("POST", "/api/arm_position", {"x": 268.0, "y": -14.0, "z": -15.0, "wait": True}),
                ("POST", "/api/arm_position", {"x": 268.0, "y": -14.0, "z": 72.0, "wait": True}),
            ],
        )

        _RecordingSimHandler.records.clear()
        release_drop_cmd = (
            f"{REAL_ROS2CAR_ROS_ENV} "
            'timeout 15 ros2 topic pub --once /position geometry_msgs/msg/Point "{x: 295, y: 60, z: 75}" --keep-alive 2 >/dev/null && '
            "sleep 0.02 && "
            'timeout 15 ros2 topic pub --once /position geometry_msgs/msg/Point "{x: 295, y: 60, z: 22}" --keep-alive 2 >/dev/null && '
            "sleep 0.02 && "
            "timeout 15 ros2 service call /set_arm_cup std_srvs/srv/SetBool '{data: false}' >/dev/null && "
            "sleep 0.02 && "
            'timeout 15 ros2 topic pub --once /position geometry_msgs/msg/Point "{x: 250, y: 0, z: 110}" --keep-alive 2 >/dev/null && '
            "sleep 0.02 && "
            'timeout 15 ros2 topic pub --once /position geometry_msgs/msg/Point "{x: 250, y: 0, z: 110}" --keep-alive 2 >/dev/null'
        )
        rc_d, _, err_d = self._run(release_drop_cmd)
        self.assertEqual(rc_d, 0, err_d)
        self.assertEqual(
            _RecordingSimHandler.records,
            [
                ("POST", "/api/arm_position", {"x": 295.0, "y": 60.0, "z": 75.0, "wait": True}),
                ("POST", "/api/arm_position", {"x": 295.0, "y": 60.0, "z": 22.0, "wait": True}),
                ("POST", "/api/pump", {"on": False}),
                ("POST", "/api/arm_position", {"x": 250.0, "y": 0.0, "z": 110.0, "wait": True}),
                ("POST", "/api/arm_position", {"x": 250.0, "y": 0.0, "z": 110.0, "wait": True}),
            ],
        )

    def test_03_start_record_and_stop_sh_commands(self):
        """start.sh (health/pgrep/nohup launch/node list), record.sh pkill, and stop.sh e-stop all return rc=0."""
        rc_ok, out_ok, err_ok = self._run("echo ok")
        self.assertEqual(rc_ok, 0, err_ok)
        self.assertEqual(out_ok.strip(), "ok")

        rc_pg, out_pg, err_pg = self._run("pgrep -fc '[c]robot_control_node'")
        self.assertEqual(rc_pg, 0, err_pg)
        self.assertEqual(out_pg.strip(), "1")

        rc_ln, out_ln, err_ln = self._run(
            f"{REAL_ROS2CAR_ROS_ENV} "
            "nohup ros2 launch crobot_bringup crobot.launch.py > /tmp/bringup.log 2>&1 < /dev/null & "
            "sleep 0.02; "
            "nohup ros2 launch crobot_arm crobot_arm.launch.py > /tmp/arm.log 2>&1 < /dev/null & "
            "echo started"
        )
        self.assertEqual(rc_ln, 0, err_ln)
        self.assertIn("started", out_ln)

        rc_nl, out_nl, err_nl = self._run(f"{REAL_ROS2CAR_ROS_ENV} timeout 15 ros2 node list --no-daemon")
        self.assertEqual(rc_nl, 0, err_nl)
        for want in ("crobot_control", "crobot_arm", "camera"):
            self.assertIn(want, out_nl)

        rc_rec, _, err_rec = self._run("pkill -TERM -f '[a]gent_stream_recorder' 2>/dev/null || true")
        self.assertEqual(rc_rec, 0, err_rec)

        _RecordingSimHandler.records.clear()
        stop_cmd = (
            "ctrl_alive=0; arm_alive=0; "
            "pgrep -f '[c]robot_control_node' >/dev/null 2>&1 && ctrl_alive=1 || true; "
            "pgrep -f '[c]robot_arm_node' >/dev/null 2>&1 && arm_alive=1 || true; "
            f'if [ "$ctrl_alive" -eq 1 ] || [ "$arm_alive" -eq 1 ]; then {REAL_ROS2CAR_ROS_ENV} '
            'if [ "$ctrl_alive" -eq 1 ]; then timeout 2 ros2 topic pub --once /cmd_vel geometry_msgs/msg/Twist \'{}\' --keep-alive 1 >/dev/null 2>&1 || true; echo estop_cmd_vel=sent; fi; '
            'if [ "$arm_alive" -eq 1 ]; then timeout 4 ros2 service call /set_arm_cup std_srvs/srv/SetBool \'{data: false}\' >/dev/null 2>&1 || true; echo estop_pump_off=sent; fi; fi; '
            "rm -f /tmp/agent_*.png 2>/dev/null || true; "
            "for p in '[c]robot_control_node' '[c]robot_arm_node'; do pkill -TERM -f \"$p\" 2>/dev/null || true; done; "
            'rm -f /tmp/bringup.log /tmp/arm.log 2>/dev/null || true; rm -rf /dev/shm/rcllog 2>/dev/null || true; echo "remaining=$left"'
        )
        rc_st, out_st, err_st = self._run(stop_cmd)
        self.assertEqual(rc_st, 0, err_st)
        self.assertIn("estop_cmd_vel=sent", out_st)
        self.assertIn("estop_pump_off=sent", out_st)
        self.assertIn("remaining=0", out_st)
        self.assertEqual(
            _RecordingSimHandler.records,
            [
                ("POST", "/api/cmd_vel", {"vx": 0.0, "wz": 0.0, "ttl_s": 0.45}),
                ("POST", "/api/pump", {"on": False}),
            ],
        )

    def test_04_security_boundary_rejects_unknown_and_outside_mkdir(self):
        """Unsupported commands and non-/tmp|/dev/shm mkdir still fail with rc=2 and short-circuit."""
        rc1, _, err1 = self._run(
            "mkdir -p /etc/not_allowed && ros2 service call /set_arm_cup std_srvs/srv/SetBool '{data: true}'"
        )
        self.assertEqual(rc1, 2)
        self.assertIn("unsupported remote command", err1)
        self.assertEqual(_RecordingSimHandler.records, [])

        rc2, _, err2 = self._run(
            f"{REAL_ROS2CAR_ROS_ENV} totally_unknown_binary --flag && ros2 service call /set_arm_cup std_srvs/srv/SetBool '{{data: true}}'"
        )
        self.assertEqual(rc2, 2)
        self.assertIn("unsupported remote command", err2)
        self.assertEqual(_RecordingSimHandler.records, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)

#!/usr/bin/env python3
"""Bridge between ros2-car-pick `carssh.sh` (`sim://host:port`) and local sim_server."""
import http.client
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import urllib.parse


def sim_uri_to_http(uri):
    raw = str(uri or "").strip()
    if raw.startswith("sim://"):
        parsed = urllib.parse.urlsplit(raw)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or 8765
        return f"http://{host}:{port}", host, port
    if raw.startswith("http://") or raw.startswith("https://"):
        parsed = urllib.parse.urlsplit(raw)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or 8765
        return f"{parsed.scheme}://{host}:{port}", host, port
    raise ValueError(f"Unsupported sim URI: {uri!r}")


def http_json(host, port, method, path, payload=None, timeout=10.0):
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        body = None
        headers = {}
        if payload is not None:
            body = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
            headers["Content-Length"] = str(len(body))
        conn.request(method, path, body=body, headers=headers)
        resp = conn.getresponse()
        raw = resp.read()
        data = json.loads(raw.decode("utf-8")) if raw else {}
        return resp.status, data
    finally:
        conn.close()


def check_health(host, port):
    try:
        status, data = http_json(host, port, "GET", "/api/health", timeout=3.0)
        return status == 200 and bool(data.get("ok", True))
    except Exception:
        return False


def main(argv=None):
    args = sys.argv[1:] if argv is None else list(argv)
    if len(args) < 2:
        sys.stderr.write("usage: sim_bridge.py <sim://host:port> <remote_cmd...>\n")
        return 2

    sim_uri = args[0]
    remote_cmd = " ".join(args[1:])
    base_url, host, port = sim_uri_to_http(sim_uri)

    # 1. `python3 - ...` (snapshot_remote, pulse_remote, auto_approach_remote, calibrate_probe_remote, record_remote)
    m_py = re.search(r"(?:^|[;\s])python3\s+-(?=\s|$)", remote_cmd)
    if m_py:
        tail = remote_cmd[m_py.end():].strip()
        py_args = shlex.split(tail, posix=True) if tail else []
        fake_ros_dir = str(Path(__file__).resolve().parent / "fake_ros")
        env = os.environ.copy()
        prev_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = fake_ros_dir + (os.pathsep + prev_pp if prev_pp else "")
        env["ROS2CAR_SIM_URL"] = base_url
        proc = subprocess.run(
            [sys.executable, "-"] + py_args,
            stdin=sys.stdin,
            stdout=sys.stdout,
            stderr=sys.stderr,
            env=env,
        )
        return proc.returncode

    # 2. `ros2 topic pub ... /position ...`
    if "ros2 topic pub" in remote_cmd and "/position" in remote_cmd:
        mx = re.search(r"\bx\s*:\s*([-+]?\d+(?:\.\d+)?)", remote_cmd)
        my = re.search(r"\by\s*:\s*([-+]?\d+(?:\.\d+)?)", remote_cmd)
        mz = re.search(r"\bz\s*:\s*([-+]?\d+(?:\.\d+)?)", remote_cmd)
        if not (mx and my and mz):
            sys.stderr.write(f"sim_bridge: failed to parse x/y/z from command: {remote_cmd}\n")
            return 2
        x, y, z = float(mx.group(1)), float(my.group(1)), float(mz.group(1))
        try:
            status, data = http_json(
                host, port, "POST", "/api/arm_position",
                {"x": x, "y": y, "z": z, "wait": True},
                timeout=10.0,
            )
        except Exception as exc:
            sys.stderr.write(f"sim_bridge: arm_position failed: {exc}\n")
            return 1
        if status >= 400 or not data.get("ok", True):
            sys.stderr.write(f"sim_bridge: arm_position rejected: {data}\n")
            return 1
        print("publisher: beginning loop")
        print(f"publishing #1: geometry_msgs.msg.Point(x={x}, y={y}, z={z})")
        return 0

    # 3. `ros2 service call ... /set_arm_cup ...`
    if "ros2 service call" in remote_cmd and "/set_arm_cup" in remote_cmd:
        mval = re.search(r"\bdata\s*:\s*(true|false)\b", remote_cmd, re.IGNORECASE)
        if not mval:
            sys.stderr.write(f"sim_bridge: failed to parse pump state from command: {remote_cmd}\n")
            return 2
        on = mval.group(1).lower() == "true"
        try:
            status, data = http_json(
                host, port, "POST", "/api/pump", {"on": on}, timeout=5.0
            )
        except Exception as exc:
            sys.stderr.write(f"sim_bridge: pump failed: {exc}\n")
            return 1
        if status >= 400 or not data.get("ok", True):
            sys.stderr.write(f"sim_bridge: pump rejected: {data}\n")
            return 1
        print(f"requester: making request: std_srvs.srv.SetBool_Request(data={on})")
        print("response: std_srvs.srv.SetBool_Response(success=True, message='ok')")
        return 0

    # 4. `echo ok`
    if remote_cmd.strip() == "echo ok" or re.search(r"(?:^|[;\s])echo ok(?:$|[;\s])", remote_cmd):
        if check_health(host, port):
            print("ok")
            return 0
        return 1

    # 5. `pgrep -fc`
    if "pgrep -fc" in remote_cmd:
        if check_health(host, port):
            print("1")
            return 0
        print("0")
        return 1

    # 6. `ros2 node list`
    if "ros2 node list" in remote_cmd:
        if check_health(host, port):
            print("/crobot_control_node")
            print("/crobot_arm_node")
            print("/usb_cam_node")
            return 0
        return 1

    # 7. `pkill ... agent_stream_recorder` (without stop.sh cleanup)
    if "agent_stream_recorder" in remote_cmd and "pkill" in remote_cmd and "rm -f /tmp/agent_" not in remote_cmd:
        return 0

    # 8. `stop.sh` cleanup (`rm -f /tmp/agent_` or `pkill`)
    if "rm -f /tmp/agent_" in remote_cmd or "pkill" in remote_cmd:
        try:
            http_json(host, port, "POST", "/api/cmd_vel", {"vx": 0.0, "wz": 0.0, "ttl_s": 0.45}, timeout=2.0)
        except Exception:
            pass
        print("remaining=0")
        return 0

    sys.stderr.write(f"sim_bridge: unsupported remote command: {remote_cmd}\n")
    return 2


if __name__ == "__main__":
    sys.exit(main())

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
import time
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


def _split_shell_commands(cmd):
    """Split a shell command string on unquoted `&&`, `;`, standalone `&`, or newlines while preserving quotes."""
    parts = []
    buf = []
    in_single = False
    in_double = False
    escaped = False
    i = 0
    n = len(cmd)
    while i < n:
        ch = cmd[i]
        if escaped:
            buf.append(ch)
            escaped = False
            i += 1
            continue
        if ch == "\\" and not in_single:
            buf.append(ch)
            escaped = True
            i += 1
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            buf.append(ch)
            i += 1
            continue
        if ch == '"' and not in_single:
            in_double = not in_double
            buf.append(ch)
            i += 1
            continue
        if not in_single and not in_double:
            if ch == "&" and i + 1 < n and cmd[i + 1] == "&":
                seg = "".join(buf).strip()
                if seg:
                    parts.append(seg)
                buf = []
                i += 2
                continue
            if ch == "&":
                prev_ch = cmd[i - 1] if i > 0 else ""
                next_ch = cmd[i + 1] if i + 1 < n else ""
                # Keep redirection operators (`2>&1`, `<&0`, `&>/dev/null`) intact; split standalone background `&`
                if prev_ch not in (">", "<") and next_ch != ">":
                    seg = "".join(buf).strip()
                    if seg:
                        parts.append(seg)
                    buf = []
                    i += 1
                    continue
            if ch in (";", "\n"):
                seg = "".join(buf).strip()
                if seg:
                    parts.append(seg)
                buf = []
                i += 1
                continue
        buf.append(ch)
        i += 1
    seg = "".join(buf).strip()
    if seg:
        parts.append(seg)
    return parts


def _is_env_preamble(sub):
    """Return True for harmless shell environment/scratch-dir setup segments."""
    s = sub.strip()
    if not s or s in ("true", ":"):
        return True
    if re.match(r"^(?:source|\.|export|unset|set|cd)\s+", s):
        return True
    # Allow benign runtime/log directory creation under /dev/shm/ or /tmp/ (e.g. $ROS2CAR_ROS_ENV)
    if re.match(
        r"^mkdir\s+(?:-p\s+)?(?:/dev/shm/|/tmp/)[A-Za-z0-9_./-]+(?:\s+(?:/dev/shm/|/tmp/)[A-Za-z0-9_./-]+)*$",
        s,
    ):
        return True
    return False


def _exec_stop_sh_compound(host, port):
    """Execute stop.sh's e-stop sequence: zero cmd_vel -> pump off -> remaining=0."""
    try:
        http_json(host, port, "POST", "/api/cmd_vel", {"vx": 0.0, "wz": 0.0, "ttl_s": 0.45}, timeout=3.0)
    except Exception:
        pass
    print("estop_cmd_vel=sent")
    try:
        http_json(host, port, "POST", "/api/pump", {"on": False}, timeout=5.0)
    except Exception:
        pass
    print("estop_pump_off=sent")
    print("remaining=0")
    return 0


def _exec_subcommand(sub, host, port, stop_state):
    """Execute a single parsed shell subcommand against sim_server; returns integer exit code."""
    s = sub.strip()
    if not s:
        return 0

    # Strip trailing benign redirections / `|| true` for control-flow matching
    s_core = re.sub(r"\s*\|\|\s*true\s*$", "", s).strip()
    s_core = re.sub(
        r"\s*(?:\d*>\s*(?:/dev/null|/tmp/[A-Za-z0-9_./-]+)|<\s*/dev/null|2>&1|&>\s*/dev/null)\s*",
        " ",
        s_core,
    ).strip()

    # 0. Harmless environment preamble (`mkdir -p /dev/shm/rcllog`, `source ...`, `export ...`, etc.)
    if _is_env_preamble(s_core):
        return 0

    # 1. `sleep <sec>` — real wall-clock wait so MuJoCo physics steps settle (e.g. drop free-fall / pump settle)
    m_sleep = re.match(r"^sleep\s+([0-9]+(?:\.[0-9]+)?)(?:\s|$)", s_core)
    if m_sleep:
        dur = max(0.0, min(30.0, float(m_sleep.group(1))))
        if dur > 0.0:
            time.sleep(dur)
        return 0

    # 2. `ros2 service call ... /set_arm_cup ...`
    if "ros2 service call" in s_core and "/set_arm_cup" in s_core:
        mval = re.search(r"\bdata\s*:\s*(true|false)\b", s_core, re.IGNORECASE)
        if not mval:
            sys.stderr.write(f"sim_bridge: failed to parse pump state from command: {s}\n")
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

    # 3. `ros2 topic pub ... /position ...`
    if "ros2 topic pub" in s_core and "/position" in s_core:
        mx = re.search(r"\bx\s*:\s*([-+]?\d+(?:\.\d+)?)", s_core)
        my = re.search(r"\by\s*:\s*([-+]?\d+(?:\.\d+)?)", s_core)
        mz = re.search(r"\bz\s*:\s*([-+]?\d+(?:\.\d+)?)", s_core)
        if not (mx and my and mz):
            sys.stderr.write(f"sim_bridge: failed to parse x/y/z from command: {s}\n")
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

    # 3b. `ros2 topic pub ... /cmd_vel ...`
    if "ros2 topic pub" in s_core and "/cmd_vel" in s_core:
        mvx = re.search(r"linear\s*:\s*\{[^}]*\bx\s*:\s*([-+]?\d+(?:\.\d+)?)", s_core)
        mwz = re.search(r"angular\s*:\s*\{[^}]*\bz\s*:\s*([-+]?\d+(?:\.\d+)?)", s_core)
        vx = float(mvx.group(1)) if mvx else 0.0
        wz = float(mwz.group(1)) if mwz else 0.0
        try:
            status, data = http_json(
                host, port, "POST", "/api/cmd_vel",
                {"vx": vx, "wz": wz, "ttl_s": 0.45},
                timeout=5.0,
            )
        except Exception as exc:
            sys.stderr.write(f"sim_bridge: cmd_vel failed: {exc}\n")
            return 1
        if status >= 400 or not data.get("ok", True):
            sys.stderr.write(f"sim_bridge: cmd_vel rejected: {data}\n")
            return 1
        print("publisher: beginning loop")
        return 0

    # 4. `nohup ros2 launch ...` (start.sh bringup/arm launch — sim_server already hosts virtual nodes)
    if re.match(r"^(?:nohup\s+)?ros2\s+launch\s+", s_core):
        return 0 if check_health(host, port) else 1

    # 5. `echo ok` (health check) & generic `echo ...`
    if re.match(r"^echo\s+['\"]?ok['\"]?$", s_core):
        if check_health(host, port):
            print("ok")
            return 0
        return 1
    m_echo = re.match(r"^echo(?:\s+-n)?\s+(.*)$", s_core)
    if m_echo:
        msg = m_echo.group(1).strip()
        if len(msg) >= 2 and msg[0] == msg[-1] and msg[0] in ("'", '"'):
            msg = msg[1:-1]
        print(msg)
        return 0

    # 6. `pgrep -fc` / `pgrep -f`
    if "pgrep -fc" in s_core or re.match(r"^pgrep\s+-[A-Za-z]*f[A-Za-z]*\s+", s_core):
        if check_health(host, port):
            print("1")
            return 0
        print("0")
        return 1

    # 7. `ros2 node list`
    if "ros2 node list" in s_core:
        if check_health(host, port):
            print("/crobot_control_node")
            print("/crobot_arm_node")
            print("/camera/camera")
            print("/usb_cam_node")
            return 0
        return 1

    # 8. `pkill ... agent_stream_recorder` (without stop.sh cleanup)
    if "agent_stream_recorder" in s_core and "pkill" in s_core and "rm -f /tmp/agent_" not in s_core:
        return 0

    # 9. `stop.sh` cleanup (`rm -f /tmp/agent_` or `pkill`)
    if "rm -f /tmp/agent_" in s_core or "pkill" in s_core:
        if not stop_state.get("sent"):
            stop_state["sent"] = True
            try:
                http_json(host, port, "POST", "/api/cmd_vel", {"vx": 0.0, "wz": 0.0, "ttl_s": 0.45}, timeout=2.0)
            except Exception:
                pass
            if not stop_state.get("has_explicit_echo"):
                print("remaining=0")
        return 0

    # 10. Benign scratch log/shm cleanup (`rm -f /tmp/bringup.log ...`, `rm -rf /dev/shm/rcllog`)
    if re.match(
        r"^rm\s+-(?:rf|fr|f|r)\s+(?:/dev/shm/|/tmp/)[A-Za-z0-9_.*-]+(?:\s+(?:/dev/shm/|/tmp/)[A-Za-z0-9_.*-]+)*$",
        s_core,
    ):
        return 0

    sys.stderr.write(f"sim_bridge: unsupported remote command: {s}\n")
    return 2


def main(argv=None):
    args = sys.argv[1:] if argv is None else list(argv)
    if len(args) < 2:
        sys.stderr.write("usage: sim_bridge.py <sim://host:port> <remote_cmd...>\n")
        return 2

    sim_uri = args[0]
    remote_cmd = " ".join(args[1:])
    base_url, host, port = sim_uri_to_http(sim_uri)

    # 1. `python3 - ...` (snapshot_remote, pulse_remote, auto_approach_remote, calibrate_probe_remote, record_remote)
    m_py = re.search(r"(?:^|[;\s&])python3\s+-(?=\s|$)", remote_cmd)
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

    # 1b. Compound bash e-stop script from `stop.sh` (contains bash `if`/`for` around zero cmd_vel + pump off + pkill)
    if "estop_cmd_vel=sent" in remote_cmd and "estop_pump_off=sent" in remote_cmd and "pkill" in remote_cmd:
        return _exec_stop_sh_compound(host, port)

    # 2. Split compound shell commands (`&&`, `;`, standalone `&`, newlines) respecting quotes & execute strictly in order
    subcmds = _split_shell_commands(remote_cmd)
    if not subcmds:
        sys.stderr.write(f"sim_bridge: unsupported remote command: {remote_cmd}\n")
        return 2

    stop_state = {
        "sent": False,
        "has_explicit_echo": any("remaining=" in c for c in subcmds),
    }
    for sub in subcmds:
        rc = _exec_subcommand(sub, host, port, stop_state)
        if rc != 0:
            return rc
    return 0


if __name__ == "__main__":
    sys.exit(main())

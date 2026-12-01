import http.client
import json
import math
import os
import threading
import time
import urllib.parse

from crobot_control.srv import ArmPosition
from geometry_msgs.msg import Point, Quaternion, Twist
from nav_msgs.msg import Odometry, Pose, PoseWithCovariance
from sensor_msgs.msg import Image
from std_msgs.msg import Float32

_initialized = False


class _SimHTTP:
    """Persistent keep-alive HTTP client talking to ROS2CAR_SIM_URL."""

    def __init__(self, base_url=None):
        raw_url = (base_url or os.environ.get("ROS2CAR_SIM_URL") or "http://127.0.0.1:8765").strip()
        parsed = urllib.parse.urlsplit(raw_url)
        self.host = parsed.hostname or "127.0.0.1"
        self.port = parsed.port or (443 if parsed.scheme == "https" else 80)
        self._conn = None
        self._lock = threading.Lock()

    def _ensure_conn(self, timeout=10.0):
        if self._conn is None:
            self._conn = http.client.HTTPConnection(self.host, self.port, timeout=timeout)
        elif self._conn.sock is not None:
            try:
                self._conn.sock.settimeout(timeout)
            except OSError:
                pass
        return self._conn

    def close(self):
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                except Exception:
                    pass
                self._conn = None

    def request(self, method, path, payload=None, timeout=10.0):
        body = None
        headers = {"Connection": "keep-alive"}
        if payload is not None:
            body = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
            headers["Content-Length"] = str(len(body))
        with self._lock:
            last_exc = None
            for _ in range(2):
                try:
                    conn = self._ensure_conn(timeout=timeout)
                    conn.request(method, path, body=body, headers=headers)
                    resp = conn.getresponse()
                    data = resp.read()
                    hdrs = {k.lower(): v for k, v in resp.getheaders()}
                    return resp.status, hdrs, data
                except (http.client.HTTPException, OSError) as exc:
                    last_exc = exc
                    if self._conn is not None:
                        try:
                            self._conn.close()
                        except Exception:
                            pass
                        self._conn = None
            raise RuntimeError(f"sim HTTP {method} {path} failed: {last_exc}")


class Future:
    def __init__(self, res=None, exc=None):
        self._res = res
        self._exc = exc
        self._done = True

    def done(self):
        return self._done

    def result(self):
        if self._exc is not None:
            raise self._exc
        return self._res


class Publisher:
    def __init__(self, node, msg_type, topic, qos_profile=None):
        self._node = node
        self._msg_type = msg_type
        self._topic = topic
        self._qos = qos_profile

    def get_subscription_count(self):
        return 1 if self._node._check_health() else 0

    def publish(self, msg):
        if self._topic == "/cmd_vel":
            vx = float(getattr(getattr(msg, "linear", None), "x", 0.0))
            wz = float(getattr(getattr(msg, "angular", None), "z", 0.0))
            status, _, data = self._node._http.request(
                "POST", "/api/cmd_vel", {"vx": vx, "wz": wz, "ttl_s": 0.45}, timeout=5.0
            )
            if status >= 400:
                raise RuntimeError(f"/api/cmd_vel HTTP {status}: {data.decode('utf-8', 'replace')}")
        elif self._topic == "/position":
            x = float(getattr(msg, "x", 250.0))
            y = float(getattr(msg, "y", 0.0))
            z = float(getattr(msg, "z", 110.0))
            status, _, data = self._node._http.request(
                "POST", "/api/arm_position", {"x": x, "y": y, "z": z, "wait": False}, timeout=5.0
            )
            if status >= 400:
                raise RuntimeError(f"/api/arm_position HTTP {status}: {data.decode('utf-8', 'replace')}")


class Client:
    def __init__(self, node, srv_type, srv_name):
        self._node = node
        self._srv_type = srv_type
        self._srv_name = srv_name

    def service_is_ready(self):
        return self._node._check_health()

    def wait_for_service(self, timeout_sec=None):
        deadline = time.monotonic() + (0.0 if timeout_sec is None else max(0.0, float(timeout_sec)))
        while True:
            if self.service_is_ready():
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(min(0.05, max(0.005, deadline - time.monotonic())))

    def call_async(self, req):
        if self._srv_name == "/set_arm_position":
            payload = {
                "x": float(req.x),
                "y": float(req.y),
                "z": float(req.z),
                "wait": True,
            }
            try:
                status, _, data = self._node._http.request(
                    "POST", "/api/arm_position", payload, timeout=10.0
                )
                body = json.loads(data.decode("utf-8")) if data else {}
                ok = status < 400 and bool(body.get("ok", True))
                msg = str(body.get("message") or body.get("error") or ("ok" if ok else f"HTTP {status}"))
                return Future(ArmPosition.Response(success=ok, message=msg))
            except Exception as exc:
                return Future(ArmPosition.Response(success=False, message=str(exc)))
        return Future(ArmPosition.Response(success=False, message=f"unknown service {self._srv_name}"))


class Subscription:
    def __init__(self, topic, callback):
        self.topic = topic
        self.callback = callback


class Node:
    def __init__(self, node_name):
        self.node_name = str(node_name)
        self._http = _SimHTTP()
        self._subs = {}
        self._last_frame_seq = -1
        self._healthy_cached = False

    def _check_health(self):
        if self._healthy_cached:
            return True
        try:
            status, _, data = self._http.request("GET", "/api/health", timeout=2.0)
            if status == 200:
                info = json.loads(data.decode("utf-8")) if data else {}
                if info.get("ok", True):
                    self._healthy_cached = True
                    return True
        except Exception:
            pass
        return False

    def create_subscription(self, msg_type, topic, callback, qos_profile):
        sub = Subscription(topic, callback)
        self._subs.setdefault(topic, []).append(callback)
        return sub

    def create_publisher(self, msg_type, topic, qos_profile):
        return Publisher(self, msg_type, topic, qos_profile)

    def create_client(self, srv_type, srv_name):
        return Client(self, srv_type, srv_name)

    def destroy_node(self):
        self._http.close()


def init(args=None, *, context=None, signal_handler_options=None):
    global _initialized
    _initialized = True


def ok():
    return _initialized


def shutdown():
    global _initialized
    _initialized = False


def create_node(node_name):
    return Node(node_name)


def _deliver_state(node):
    need_odom = bool(node._subs.get("/odom"))
    need_us = bool(node._subs.get("/ultrasonic_range"))
    if not (need_odom or need_us):
        return False
    try:
        status, _, data = node._http.request("GET", "/api/state", timeout=3.0)
    except Exception:
        return False
    if status != 200 or not data:
        return False
    node._healthy_cached = True
    state = json.loads(data.decode("utf-8"))
    delivered = False
    if need_odom:
        odom = state.get("odom") or {}
        yaw = float(odom.get("yaw", odom.get("yaw_rad", 0.0)))
        msg = Odometry(
            pose=PoseWithCovariance(
                pose=Pose(
                    position=Point(
                        x=float(odom.get("x", 0.0)),
                        y=float(odom.get("y", 0.0)),
                        z=float(odom.get("z", 0.0)),
                    ),
                    orientation=Quaternion(
                        x=0.0,
                        y=0.0,
                        z=math.sin(yaw * 0.5),
                        w=math.cos(yaw * 0.5),
                    ),
                )
            )
        )
        for cb in list(node._subs.get("/odom", ())):
            cb(msg)
        delivered = True
    if need_us and state.get("ultrasonic_m") is not None:
        us_msg = Float32(data=float(state["ultrasonic_m"]))
        for cb in list(node._subs.get("/ultrasonic_range", ())):
            cb(us_msg)
        delivered = True
    return delivered


def _try_deliver_frame(node):
    if not node._subs.get("/camera/image_raw"):
        return False
    try:
        status, hdrs, body = node._http.request("GET", "/api/frame.yuy2", timeout=3.0)
    except Exception:
        return False
    if status != 200 or not body:
        return False
    node._healthy_cached = True
    seq_raw = hdrs.get("x-frame-seq")
    try:
        seq = int(seq_raw) if seq_raw is not None else (node._last_frame_seq + 1)
    except ValueError:
        seq = node._last_frame_seq + 1
    if seq <= node._last_frame_seq:
        return False
    w = int(hdrs.get("x-width") or 640)
    h = int(hdrs.get("x-height") or 480)
    if len(body) < w * h * 2:
        return False
    node._last_frame_seq = seq
    img_msg = Image(
        width=w,
        height=h,
        encoding="yuv422_yuy2",
        step=w * 2,
        data=body,
    )
    for cb in list(node._subs.get("/camera/image_raw", ())):
        cb(img_msg)
    return True


def spin_once(node, timeout_sec=0.1):
    timeout = 0.0 if timeout_sec is None else max(0.0, float(timeout_sec))
    deadline = time.monotonic() + timeout
    has_cam = bool(node._subs.get("/camera/image_raw"))

    if has_cam:
        if _try_deliver_frame(node):
            _deliver_state(node)
            return
        _deliver_state(node)
        while time.monotonic() < deadline:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            time.sleep(min(0.02, remaining))
            if _try_deliver_frame(node):
                _deliver_state(node)
                return
        return

    _deliver_state(node)
    remaining = deadline - time.monotonic()
    if remaining > 0:
        time.sleep(min(0.015, remaining))

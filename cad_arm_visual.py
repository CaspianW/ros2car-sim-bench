"""Optional C55 CAD display. Mesh coordinates and dimensions here are in metres."""
import hashlib
import math
from functools import lru_cache
from xml.etree import ElementTree as ET

import mujoco
import numpy as np


# The connected shells and hole coordinates below refer to these exact exports.
_DIGEST = {
    "motor2": "0a5b030380bc9cb06dd30e5577690c58e3ffdac6696c513cefc02ad95ee381c4",
    "motor3": "8f3e6e9685fb0408dbb30fff93fbc4f1333ae64b648a772ed2c23a351bde7783",
    "end": "c3d581e0da20d395e3f4b563724150c9e8f654e276865161b3e987873ea0c71f",
}
# XZ centres in the vendor frames, from the cylindrical bores.
_PEAK = (.0344044, .0240902)
_FRONT = (math.sqrt(.055**2 - .003**2), -.003)
_TAIL = (-.0523134, .0133908)
_POSTS = ((.0457269, .0009597), (.1130043, -.0220242))
_BLACK = "mat_c55_acrylic"
_STEEL = "mat_bolt_silver"
_BRASS = "mat_c55_brass"


def _shells(name, raw):
    if hashlib.sha256(raw).hexdigest() != _DIGEST[name]:
        raise ValueError(f"Unverified {name} STL for the optional C55 CAD display")
    count = int.from_bytes(raw[80:84], "little")
    xyz = np.ndarray((count, 9), "<f4", buffer=raw, offset=96, strides=(50, 4))
    vertices, ids = np.unique(xyz.reshape(-1, 3), axis=0, return_inverse=True)
    faces = ids.reshape(-1, 3)
    graph = [set() for _ in vertices]
    for i, j, k in faces.tolist():
        graph[i].update((j, k))
        graph[j].update((i, k))
        graph[k].update((i, j))
    labels = np.full(len(vertices), -1)
    for i in range(len(graph)):
        if labels[i] >= 0:
            continue
        stack = [i]
        labels[i] = i
        while stack:
            for v in graph[stack.pop()]:
                if labels[v] < 0:
                    labels[v] = i
                    stack.append(v)
    for i in np.unique(labels):
        yield vertices[faces[labels[faces[:, 0]] == i]].astype(float)


def _mesh(name, triangles):
    v, indices = np.unique(triangles.reshape(-1, 3), axis=0, return_inverse=True)
    vertex = " ".join(f"{x:.10g}" for x in v.ravel())
    face = " ".join(map(str, indices.ravel().tolist()))
    return f'<mesh name="b10_{name}" inertia="shell" vertex="{vertex}" face="{face}"/>'


@lru_cache(maxsize=1)
def _assets(motor2, motor3, end):
    upper = list(_shells("motor2", motor2))
    fore = list(_shells("motor3", motor3))
    wrist = list(_shells("end", end))

    def pair(parts, span):
        # Only the continuous side plates span the entire joint interval.
        plates = [t for t in parts if np.ptp(t[:, :, 0 if span == "x" else 2]) > .14]
        if len(plates) != 2:
            raise ValueError("C55 plate selection failed")
        return np.concatenate(plates)

    # The triangular bracket alone reaches the nose at +61 mm. The one-piece
    # 40 mm skirt is a separate shell extending down to -40.5 mm.
    bracket, = [t for t in wrist if t[:, :, 0].max() > .060]
    if bracket[:, :, 2].min() < -.00901:
        raise ValueError("unexpected geometry below the C55 wrist bracket")
    x = bracket[:, :, 0]
    x[x > .050] += _FRONT[0] - .055  # keep the rear axis, honour 55 mm centre distance
    spacers = [t for t in upper if np.ptp(t[:, :, 1]) > .019 and np.ptp(t[:, :, 2]) < .008]
    if len(spacers) != 2:
        raise ValueError("C55 upper spacer selection failed")
    return "\n".join((_mesh("upper", pair(upper, "z")), _mesh("fore", pair(fore, "x")),
                      _mesh("spacers", np.concatenate(spacers)), _mesh("bracket", bracket)))


def _hide_originals(fragment, keep):
    root = ET.fromstring("<parts>" + fragment + "</parts>")
    for g in root.findall("geom"):
        if not g.get("name").startswith(keep):
            g.attrib.pop("material", None)
            g.set("rgba", "0 0 0 0")
    return root


def _add(root, name, material=_BLACK, **attrs):
    ET.SubElement(root, "geom", name="b10_" + name, material=material, mass="0",
                  contype="0", conaffinity="0", **attrs)


def _pin(root, name, half, radius, pos="0 0 0", material=_STEEL):
    _add(root, name, material, type="cylinder", euler="1.570796327 0 0",
         size=f"{radius} {half}", pos=pos)


# Endpoints, Y layer and half width. Non-CAD link layers are display assumptions.
_BARS = {
    "ear": ("S", "S_rear", .0168, .005),
    "up_parallel": ("S_rear", "E_rear", .021, .0036),
    "rocker_back": ("E", "E_rear", .0168, .005),
    "rocker_front": ("E", "E_top", .0168, .005),
    "rocker_top": ("E_rear", "E_top", .0168, .004),
    "fore_parallel": ("E_top", "W_top", .021, .0036),
    "horn": ("S", "H", -.017, .005),
    "pushrod": ("H", "C", -.021, .0036),
}
# (centre Y, half length, radius)
_PINS = {
    "E": (.001, .0175, .0037), "E_rear": (.019, .0043, .0026),
    "E_top": (.019, .0043, .0026), "S_rear": (.019, .0043, .0026),
    "H": (-.019, .0043, .0026), "C": (-.006, .017, .0022),
}


def build(assets, fourbar_xml, wrist_xml, rear_x, rear_z):
    meshes = _assets(*(assets[name + "_link.STL"] for name in ("motor2", "motor3", "end")))
    links = _hide_originals(fourbar_xml, ("arm_tube_",))
    wrist = _hide_originals(wrist_xml, ("ee_fitting", "c55_pneu_", "wrist_clevis"))
    for name in ("upper", "fore", "spacers"):
        _add(links, name, _BRASS if name == "spacers" else _BLACK,
             type="mesh", mesh="b10_" + name)
    for name, (_, _, _, width) in _BARS.items():
        _add(links, name, type="box", size=f"0.08 0.00145 {width}")
    for key, (_, half, radius) in _PINS.items():
        _pin(links, "pin_" + key, half, radius)
    for i in range(len(_POSTS)):
        _add(links, f"post{i}", _BRASS, type="mesh", mesh="mesh_c55_fore_post_measured")
        for side in ("l", "r"):
            _pin(links, f"cap{i}{side}", .0008, .003)
    _add(wrist, "bracket", type="mesh", mesh="b10_bracket", pos=f"{rear_x} 0 {rear_z}")
    for name, (x, z) in {"rear": (0., 0.), "front": _FRONT, "peak": _PEAK}.items():
        def at(y):
            return f"{rear_x+x} {y} {rear_z+z}"
        if name == "peak":
            _pin(wrist, "peak_spacer", .0025, .0036, at(.0175), "mat_c55_spacer")
        _pin(wrist, name, .010, .003, at(0), _BRASS)
        for side, y in (("l", .0233 if name == "peak" else .0158), ("r", -.0158)):
            _pin(wrist, name + "_" + side, .0008, .0036, at(y))
    def xml(root):
        return "\n".join(ET.tostring(g, encoding="unicode") for g in root)
    return meshes, xml(links), xml(wrist)


def resolve(model):
    if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "b10_upper") < 0:
        return None
    return {model.geom(i).name[4:]: i for i in range(model.ngeom)
            if model.geom(i).name.startswith("b10_")}


def sync(model, gids, kp, upper_pitch, fore_pitch, place_bar):
    """Place the new visual geoms on the raised B1 IK branch, in turret coordinates."""
    def mesh(key, point, angle):
        g = gids[key]
        mid = model.geom_dataid[g]
        # MuJoCo recentres mesh vertices in the compiled principal-axis frame.
        q = np.array([math.cos(angle/2), 0., math.sin(angle/2), 0.])
        mujoco.mju_mulQuat(model.geom_quat[g], q, model.mesh_quat[mid])
        mujoco.mju_rotVecQuat(model.geom_pos[g], model.mesh_pos[mid], q)
        model.geom_pos[g, 0] += point[0]
        model.geom_pos[g, 2] += point[1]
        model.geom_sameframe[g] = mujoco.mjtSameFrame.mjSAMEFRAME_NONE

    def move(key, point, y):
        g = gids[key]
        model.geom_pos[g] = point[0], y, point[1]
        model.geom_sameframe[g] = mujoco.mjtSameFrame.mjSAMEFRAME_NONE

    upper = kp["q_sh"] + upper_pitch
    fore = kp["q_fa"] + fore_pitch
    mesh("upper", kp["S"], upper)
    mesh("spacers", kp["S"], upper)
    mesh("fore", kp["E"], fore)

    def shifted(point, offset, angle=0.):
        x, z = offset
        c, s = math.cos(angle), math.sin(angle)
        return point[0]+c*x+s*z, point[1]-s*x+c*z

    # Anchor the parallelograms on the CAD peak and rear crank bore. Retain
    # the IK endpoint under reach clipping, leaving any separation observable.
    points = dict(kp, E_top=shifted(kp["E"], _PEAK), W_top=shifted(kp["W_rear"], _PEAK),
                  H=shifted(kp["S"], _TAIL, fore), C=shifted(kp["E"], _TAIL, fore))
    for key, (a, b, y, _) in _BARS.items():
        place_bar(model, gids[key], *points[a], *points[b], y, True, .003)
    for key, (y, _, _) in _PINS.items():
        move("pin_" + key, points[key], y)
    for i, offset in enumerate(_POSTS):
        point = shifted(kp["E"], offset, fore)
        mesh(f"post{i}", point, fore)
        move(f"cap{i}l", point, .0098)
        move(f"cap{i}r", point, -.0098)

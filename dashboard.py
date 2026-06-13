#!/usr/bin/env python3
"""Rocket Telemetry Dashboard
CSV format: lat, lon, qw, qx, qy, qz, ax, ay, az, altitude
"""

import os
os.environ["QT_OPENGL"] = "desktop"

import sys
import csv
import math
import time
import queue
import threading
import gc
from datetime import datetime

import numpy as np
import serial
import serial.tools.list_ports

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QComboBox, QPushButton, QGroupBox, QGridLayout, QSplitter,
)
from PyQt6.QtCore import QThread, pyqtSignal, Qt, QTimer
from PyQt6.QtWebEngineWidgets import QWebEngineView
from PyQt6.QtGui import QFont, QSurfaceFormat, QQuaternion, QVector3D
from PyQt6.QtQuick import QQuickWindow, QSGRendererInterface
import pyqtgraph as pg
import pyqtgraph.opengl as gl

# ── 關掉 VSync ──
_fmt = QSurfaceFormat()
_fmt.setSwapInterval(0)
_fmt.setRenderableType(QSurfaceFormat.RenderableType.OpenGL)
QSurfaceFormat.setDefaultFormat(_fmt)

QQuickWindow.setGraphicsApi(QSGRendererInterface.GraphicsApi.OpenGL)
pg.setConfigOptions(antialias=False, useOpenGL=True)


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────

def quat_to_euler(w: float, x: float, y: float, z: float) -> tuple[float, float, float]:
    """Unit quaternion → (roll, pitch, yaw) in degrees, ZYX convention."""
    norm = math.sqrt(w*w + x*x + y*y + z*z)
    if norm < 1e-10:
        return 0.0, 0.0, 0.0
    w, x, y, z = w/norm, x/norm, y/norm, z/norm

    roll  = math.degrees(math.atan2(2*(w*x + y*z), 1 - 2*(x*x + y*y)))
    sinp  = 2*(w*y - z*x)
    pitch = math.degrees(math.copysign(math.pi/2, sinp) if abs(sinp) >= 1
                         else math.asin(sinp))
    yaw   = math.degrees(math.atan2(2*(w*z + x*y), 1 - 2*(y*y + z*z)))
    return roll, pitch, yaw


# ─────────────────────────────────────────────
# Flight recorder
# ─────────────────────────────────────────────

SAVE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "flights")

HEADERS = [
    "timestamp",
    "lat", "lon",
    "qw", "qx", "qy", "qz",
    "ax", "ay", "az",
    "altitude",
    "roll", "pitch", "yaw",
]


class FlightRecorder:
    _SENTINEL = object()

    def __init__(self, save_dir: str = SAVE_DIR):
        self.save_dir = save_dir
        self.filename: str = ""
        self.count: int = 0
        self._queue: queue.Queue = queue.Queue()
        self._thread: threading.Thread | None = None

    def start(self) -> str:
        os.makedirs(self.save_dir, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.filename = os.path.join(self.save_dir, f"flight_{ts}.csv")
        self.count = 0
        self._queue = queue.Queue()
        self._thread = threading.Thread(target=self._writer_loop,
                                        args=(self.filename,), daemon=True)
        self._thread.start()
        return self.filename

    def _writer_loop(self, path: str):
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(HEADERS)
            n = 0
            while True:
                item = self._queue.get()
                if item is self._SENTINEL:
                    break
                writer.writerow(item)
                n += 1
                if n % 50 == 0:
                    f.flush()
            f.flush()

    def record(self, d: dict):
        if self._thread is None or not self._thread.is_alive():
            return
        self.count += 1
        self._queue.put_nowait([
            datetime.now().isoformat(),
            d["lat"], d["lon"],
            d["qw"], d["qx"], d["qy"], d["qz"],
            d["ax"], d["ay"], d["az"],
            d["altitude"],
            d["roll"], d["pitch"], d["yaw"],
        ])

    def stop(self):
        if self._thread and self._thread.is_alive():
            self._queue.put(self._SENTINEL)
            self._thread.join()
        self._thread = None


# ─────────────────────────────────────────────
# Serial reader (background thread)
# ─────────────────────────────────────────────

class SerialReader(QThread):
    error_occurred = pyqtSignal(str)

    def __init__(self, port: str, baud_rate: int = 115200):
        super().__init__()
        self.port = port
        self.baud_rate = baud_rate
        self.running = False
        self.latest: dict | None = None   # written by reader, read by UI timer
        self._serial = None

    def run(self):
        try:
            self._serial = serial.Serial(self.port, self.baud_rate, timeout=0.1)
            self.running = True
            buf = b""
            while self.running:
                chunk = self._serial.read(max(1, self._serial.in_waiting))
                if not chunk:
                    continue
                buf += chunk

                lines = buf.split(b"\n")
                buf = lines[-1]   # possibly incomplete, keep for next iteration

                latest_data = None
                for raw_line in reversed(lines[:-1]):
                    line = raw_line.decode("utf-8", errors="ignore").strip()
                    if line:
                        data = self._parse(line)
                        if data:
                            latest_data = data
                            break

                if latest_data:
                    self.latest = latest_data

                if self._serial.in_waiting > 512:
                    self._serial.reset_input_buffer()
                    buf = b""

        except (serial.SerialException, TypeError) as e:
            if self.running:
                self.error_occurred.emit(str(e))
        finally:
            if self._serial and self._serial.is_open:
                self._serial.close()

    def _parse(self, line: str):
        # Expected order: lat, lon, qw, qx, qy, qz, ax, ay, az, altitude
        try:
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 10:
                keys = ["lat", "lon", "qw", "qx", "qy", "qz", "ax", "ay", "az", "altitude"]
                d = {k: float(v) for k, v in zip(keys, parts)}
                d["_ts"] = time.monotonic()
                return d
        except ValueError:
            pass
        return None

    def stop(self):
        self.running = False
        if self._serial and self._serial.is_open:
            self._serial.close()


# ─────────────────────────────────────────────
# Simulated reader (test mode — no hardware needed)
# ─────────────────────────────────────────────

class SimulatedReader(QThread):
    error_occurred = pyqtSignal(str)

    _BASE_LAT = 24.7977
    _BASE_LON = 120.9960

    def __init__(self):
        super().__init__()
        self.running = False
        self.latest: dict | None = None   # written by reader, read by UI timer

    def run(self):
        self.running = True
        t0 = time.time()
        while self.running:
            t = time.time() - t0

            phase = min(t / 60.0, 1.0)
            alt = 300.0 * math.sin(math.pi * phase)

            roll  = 20.0 * math.sin(0.4 * t)
            pitch = 15.0 * math.sin(0.25 * t + 0.5)
            yaw   = 30.0 * math.sin(0.1 * t)

            r, p, y = math.radians(roll), math.radians(pitch), math.radians(yaw)
            cr, sr = math.cos(r/2), math.sin(r/2)
            cp, sp = math.cos(p/2), math.sin(p/2)
            cy, sy = math.cos(y/2), math.sin(y/2)
            qw = cr*cp*cy + sr*sp*sy
            qx = sr*cp*cy - cr*sp*sy
            qy = cr*sp*cy + sr*cp*sy
            qz = cr*cp*sy - sr*sp*cy

            thrust = max(0.0, 30.0 * math.exp(-0.3 * t) if t < 10 else 0.0)
            ax = 0.5 * math.sin(0.7 * t)
            ay = 0.5 * math.cos(0.5 * t)
            az = 9.8 + thrust

            lat = self._BASE_LAT + t * 0.000015
            lon = self._BASE_LON + t * 0.000010

            self.latest = {
                "lat": lat, "lon": lon,
                "qw": qw, "qx": qx, "qy": qy, "qz": qz,
                "ax": ax, "ay": ay, "az": az,
                "altitude": alt,
                "_ts": time.monotonic(),
            }
            time.sleep(0.05)   # 20 Hz，比 UI timer 快確保不漏資料

    def stop(self):
        self.running = False


# ─────────────────────────────────────────────
# 3D rocket attitude widget  (pyqtgraph GLViewWidget)
# ─────────────────────────────────────────────

def _euler_to_matrix(roll_deg: float, pitch_deg: float, yaw_deg: float) -> np.ndarray:
    """ZYX Euler → 3×3 rotation matrix."""
    r, p, y = math.radians(roll_deg), math.radians(pitch_deg), math.radians(yaw_deg)
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    return np.array([
        [cy*cp,  cy*sp*sr - sy*cr,  cy*sp*cr + sy*sr],
        [sy*cp,  sy*sp*sr + cy*cr,  sy*sp*cr - cy*sr],
        [-sp,    cp*sr,             cp*cr            ],
    ])

# Rocket wireframe in model space (nose along +Z)
_BOT = np.array([[-0.13,-0.13,-1.1],[0.13,-0.13,-1.1],[0.13,0.13,-1.1],[-0.13,0.13,-1.1]])
_TOP = np.array([[-0.13,-0.13, 0.8],[0.13,-0.13, 0.8],[0.13,0.13, 0.8],[-0.13,0.13, 0.8]])
_TIP = np.array([0.0, 0.0, 1.55])
_FINS = [
    ([-0.04,-0.13,-1.1],[ 0.04,-0.13,-1.1],[ 0.0, -0.58,-1.6]),
    ([-0.04, 0.13,-1.1],[ 0.04, 0.13,-1.1],[ 0.0,  0.58,-1.6]),
    ([-0.13,-0.04,-1.1],[-0.13, 0.04,-1.1],[-0.58, 0.0, -1.6]),
    ([ 0.13,-0.04,-1.1],[ 0.13, 0.04,-1.1],[ 0.58, 0.0, -1.6]),
]

def _build_segments() -> list[tuple[np.ndarray, str]]:
    segs = []
    for i in range(4):                                          # body rings + struts
        segs.append((np.array([_BOT[i], _BOT[(i+1)%4]]), '#556677'))
        segs.append((np.array([_TOP[i], _TOP[(i+1)%4]]), '#556677'))
        segs.append((np.array([_BOT[i], _TOP[i]]),        '#556677'))
    for i in range(4):                                          # nose cone
        segs.append((np.array([_TOP[i], _TIP]),            '#ff8822'))
    for a, b, t in _FINS:                                       # fins
        a, b, t = np.array(a), np.array(b), np.array(t)
        segs.append((np.array([a, t]), '#cc2222'))
        segs.append((np.array([b, t]), '#cc2222'))
        segs.append((np.array([a, b]), '#cc2222'))
    return segs

_SEGMENTS = _build_segments()


# ─────────────────────────────────────────────
# 3D model loader
#   STEP/STP : pip install cadquery  ✓
#   STL      : built-in (no deps)   ✓
#   OBJ/PLY  : pip install trimesh
# ─────────────────────────────────────────────

try:
    from OCP.STEPControl import STEPControl_Reader
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
    from OCP.TopoDS import TopoDS
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.BRep import BRep_Tool
    from OCP.TopLoc import TopLoc_Location
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib
    _OCP = True
except ImportError:
    _OCP = False


def _normalize_verts(verts: np.ndarray) -> np.ndarray:
    center = verts.mean(axis=0)
    scale  = np.abs(verts - center).max() / 1.5
    return (verts - center) / (scale if scale > 1e-9 else 1.0)


def _auto_orient(verts: np.ndarray) -> np.ndarray:
    """Rotate so the model's longest dimension aligns with +Z (rocket long axis)."""
    extents = verts.max(axis=0) - verts.min(axis=0)
    longest = int(np.argmax(extents))
    if longest == 0:          # longest axis is X → swap X↔Z
        verts = verts[:, [2, 1, 0]]
    elif longest == 1:        # longest axis is Y → swap Y↔Z
        verts = verts[:, [0, 2, 1]]
    # longest == 2 → already correct
    return verts


def _stl_to_mesh(filepath: str) -> tuple[np.ndarray, np.ndarray]:
    """Pure-Python STL → (verts float32, faces int32)."""
    import struct, re
    with open(filepath, 'rb') as f:
        raw = f.read()
    try:
        head = raw[:256].decode('ascii', errors='replace')
    except Exception:
        head = ''
    if 'facet' in head.lower():
        text = raw.decode('utf-8', errors='ignore')
        vs = re.findall(r'vertex\s+([\S]+)\s+([\S]+)\s+([\S]+)', text)
        pts = np.array(vs, dtype=np.float32)
    else:
        n = struct.unpack_from('<I', raw, 80)[0]
        pts = np.frombuffer(raw, dtype=np.float32,
                            count=n * 9, offset=84 + 12).reshape(-1, 3)
        # Skip the 2-byte attrib after each triangle
        good = np.ones(len(raw) // 50 * 9, dtype=bool)  # rough; use proper parse
        pts_list = []
        off = 84
        for _ in range(n):
            for k in range(3):
                pts_list.append(struct.unpack_from('<3f', raw, off + 12 + k * 12))
            off += 50
        pts = np.array(pts_list, dtype=np.float32)

    pts = _auto_orient(_normalize_verts(pts))
    faces = np.arange(len(pts), dtype=np.int32).reshape(-1, 3)
    return pts, faces


def _step_to_mesh(filepath: str) -> tuple[np.ndarray, np.ndarray]:
    """STEP → triangulated (verts float32, faces int32) via OCP."""
    reader = STEPControl_Reader()
    if reader.ReadFile(str(filepath)) != IFSelect_RetDone:
        raise ValueError(f"無法讀取 STEP 檔案: {filepath}")
    reader.TransferRoots()
    shape = reader.OneShape()

    bbox = Bnd_Box()
    BRepBndLib.Add_s(shape, bbox)
    xmin, ymin, zmin, xmax, ymax, zmax = bbox.Get()
    cx = (xmin + xmax) / 2
    cy = (ymin + ymax) / 2
    cz = (zmin + zmax) / 2
    scale = max(xmax - xmin, ymax - ymin, zmax - zmin) / 3.0 or 1.0

    BRepMesh_IncrementalMesh(shape, 0.05, False, 0.3, True)

    all_verts, all_faces, offset = [], [], 0
    exp = TopExp_Explorer(shape, TopAbs_FACE)
    while exp.More():
        face = TopoDS.Face_s(exp.Current())
        loc  = TopLoc_Location()
        tri  = BRep_Tool.Triangulation_s(face, loc)
        if tri is not None:
            for i in range(1, tri.NbNodes() + 1):
                p = tri.Node(i)
                if not loc.IsIdentity():
                    p = p.Transformed(loc.Transformation())
                all_verts.append([(p.X()-cx)/scale,
                                  (p.Y()-cy)/scale,
                                  (p.Z()-cz)/scale])
            for i in range(1, tri.NbTriangles() + 1):
                n1, n2, n3 = tri.Triangle(i).Get()
                if face.Orientation() == TopAbs_REVERSED:
                    n1, n2 = n2, n1
                all_faces.append([n1-1+offset, n2-1+offset, n3-1+offset])
            offset += tri.NbNodes()
        exp.Next()

    if not all_verts:
        raise ValueError("STEP 無三角形資料，請確認檔案為實體模型")
    verts = _auto_orient(np.array(all_verts, dtype=np.float32))
    return verts, np.array(all_faces, dtype=np.int32)


def load_model_mesh(filepath: str) -> tuple[np.ndarray, np.ndarray]:
    """Return (verts float32 (N,3), faces int32 (M,3)) for any supported format."""
    ext = os.path.splitext(filepath)[1].lower()
    if ext in ('.step', '.stp'):
        if not _OCP:
            raise ImportError("STEP 格式需要 cadquery：pip install cadquery")
        return _step_to_mesh(filepath)
    if ext == '.stl':
        return _stl_to_mesh(filepath)
    raise ValueError(
        f"不支援 {ext} 格式\n"
        "支援：STEP/STP（需 cadquery）、STL（內建）"
    )


class RocketWidget(gl.GLViewWidget):
    # Default rocket-shaped mesh in model space (nose along +Z)
    _DEFAULT_VERTS = np.array([
        [-0.25,-0.25,-1.5], [ 0.25,-0.25,-1.5],
        [ 0.25, 0.25,-1.5], [-0.25, 0.25,-1.5],
        [-0.25,-0.25, 1.0], [ 0.25,-0.25, 1.0],
        [ 0.25, 0.25, 1.0], [-0.25, 0.25, 1.0],
        [ 0.0,  0.0,  2.0],  # nose tip
    ], dtype=np.float32)
    _DEFAULT_FACES = np.array([
        [0,2,1],[0,3,2],          # bottom cap
        [4,5,6],[4,6,7],          # top ring
        [0,1,5],[0,5,4],          # side
        [1,2,6],[1,6,5],
        [2,3,7],[2,7,6],
        [3,0,4],[3,4,7],
        [4,8,5],[5,8,6],[6,8,7],[7,8,4],  # nose cone
    ], dtype=np.int32)

    def __init__(self):
        super().__init__()
        self.setMinimumSize(400, 400)
        self.setBackgroundColor('#0d0d1a')
        self.setCameraPosition(distance=8, elevation=20, azimuth=45)

        grid = gl.GLGridItem()
        grid.setSize(x=6, y=6)
        grid.setSpacing(x=1, y=1)
        self.addItem(grid)
        self.addItem(gl.GLAxisItem())

        self._mesh: gl.GLMeshItem | None = None
        self._set_mesh(self._DEFAULT_VERTS, self._DEFAULT_FACES,
                       color=(0.2, 0.6, 1.0, 0.85))

        self._pending: tuple | None = None
        self._timer = QTimer()
        self._timer.setInterval(40)
        self._timer.timeout.connect(self._flush)
        self._timer.start()

    def _set_mesh(self, verts: np.ndarray, faces: np.ndarray,
                  color=(0.2, 0.6, 1.0, 0.85)):
        if self._mesh is not None:
            self.removeItem(self._mesh)
        md = gl.MeshData(vertexes=verts, faces=faces)
        self._mesh = gl.GLMeshItem(meshdata=md, smooth=True,
                                   shader='shaded', color=color,
                                   drawFaces=True, drawEdges=False)
        self.addItem(self._mesh)

    def set_attitude(self, qw: float, qx: float, qy: float, qz: float):
        self._pending = (qw, qx, qy, qz)

    def _flush(self):
        if self._pending is None or self._mesh is None:
            return
        qw, qx, qy, qz = self._pending
        self._pending = None
        self._mesh.resetTransform()
        q = QQuaternion(qw, qx, qy, qz)
        axis, angle = q.getAxisAndAngle()
        if not (math.isnan(angle) or math.isnan(axis.x())):
            self._mesh.rotate(angle, axis.x(), axis.y(), axis.z())

    def load_model(self, filepath: str):
        verts, faces = load_model_mesh(filepath)
        self._set_mesh(verts, faces, color=(0.75, 0.75, 0.8, 0.9))
        self._pending = (1.0, 0.0, 0.0, 0.0)   # identity quaternion


# ─────────────────────────────────────────────
# GPU-accelerated rolling 3-channel plot (pyqtgraph)
# ─────────────────────────────────────────────

class _RollingPlot(pg.PlotWidget):
    _MAX_PTS = 600

    _COLORS   = ('#ff5555', '#55ff55', '#5599ff')
    _CH_NAMES: tuple[str, str, str] = ('A', 'B', 'C')
    _Y_LABEL  = ''

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(160)
        self.setBackground('#0d0d1a')
        self.showGrid(x=True, y=True, alpha=0.25)
        self.getAxis('left').setTextPen('#889')
        self.getAxis('bottom').setTextPen('#889')
        self.setLabel('left', self._Y_LABEL, color='#889', size='8pt')
        self.setLabel('bottom', '時間 (s)', color='#889', size='8pt')

        n_ch = len(self._CH_NAMES)
        self._buf   = np.zeros((self._MAX_PTS, 1 + n_ch), dtype=np.float32)
        self._out   = np.empty((self._MAX_PTS, 1 + n_ch), dtype=np.float32)
        self._n     = 0
        self._dirty = False
        self._t0: float | None = None

        self._curves = [
            self.plot(pen=pg.mkPen(c, width=1.5), name=n)
            for c, n in zip(self._COLORS, self._CH_NAMES)
        ]
        legend = self.addLegend(offset=(5, 5))
        legend.setLabelTextColor('#ccc')

    def push(self, *values: float):
        now = time.monotonic()
        if self._t0 is None:
            self._t0 = now
        idx = self._n % self._MAX_PTS
        self._buf[idx, 0] = now - self._t0
        self._buf[idx, 1:] = values
        self._n += 1
        self._dirty = True

    def flush(self):
        if not self._dirty or self._n == 0:
            return
        self._dirty = False
        if self._n < self._MAX_PTS:
            data = self._buf[:self._n]
        else:
            idx = self._n % self._MAX_PTS
            tail = self._MAX_PTS - idx
            self._out[:tail] = self._buf[idx:]
            self._out[tail:] = self._buf[:idx]
            data = self._out
        t = data[:, 0]
        for i, curve in enumerate(self._curves):
            curve.setData(t, data[:, i + 1])

    def reset(self):
        self._buf[:] = 0
        self._n = 0
        self._dirty = False
        self._t0 = None
        for curve in self._curves:
            curve.setData([], [])


class AccelPlotWidget(_RollingPlot):
    _CH_NAMES = ('|a|',)
    _COLORS   = ('#ff5555',)
    _Y_LABEL  = 'm/s²'

    def append(self, ax_v: float, ay_v: float, az_v: float):
        self.push(math.sqrt(ax_v**2 + ay_v**2 + (az_v - 9.81)**2))


class VelocityPlotWidget(_RollingPlot):
    _CH_NAMES = ('|v|',)
    _COLORS   = ('#55ff55',)
    _Y_LABEL  = 'm/s'

    def __init__(self):
        super().__init__()
        self._vx = self._vy = self._vz = 0.0
        self._last_t: float | None = None

    def append(self, ax_v: float, ay_v: float, az_v: float):
        now = time.monotonic()
        if self._last_t is not None:
            dt = now - self._last_t
            vx = self._vx + ax_v * dt
            vy = self._vy + ay_v * dt
            vz = self._vz + (az_v - 9.81) * dt
            if math.sqrt(vx**2 + vy**2 + vz**2) > 1000:
                self._last_t = now
                return
            self._vx, self._vy, self._vz = vx, vy, vz
        self._last_t = now
        self.push(math.sqrt(self._vx**2 + self._vy**2 + self._vz**2))

    @property
    def current(self) -> tuple[float, float, float]:
        return self._vx, self._vy, self._vz

    def reset(self):
        super().reset()
        self._vx = self._vy = self._vz = 0.0
        self._last_t = None


# ─────────────────────────────────────────────
# GPS map widget
# ─────────────────────────────────────────────

class MapWidget(QWebEngineView):
    def __init__(self):
        super().__init__()
        self.setMinimumSize(400, 350)
        self._ready = False
        self._last_update = 0.0
        self._MAP_INTERVAL = 1.0   # seconds between JS updates
        self.setHtml(self._html())
        self.loadFinished.connect(lambda ok: setattr(self, "_ready", ok))

    def _html(self) -> str:
        return """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8"/>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
  html,body{margin:0;padding:0;height:100%;background:#0d0d1a;}
  #map{width:100%;height:100vh;}
</style>
</head>
<body>
<div id="map"></div>
<script>
var map = L.map('map').setView([25.0, 121.5], 14);
L.tileLayer('https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png', {
  attribution: '&copy; OpenStreetMap contributors &copy; CARTO',
  subdomains: 'abcd', maxZoom: 19
}).addTo(map);

var rocketIcon = L.divIcon({
  className: '',
  html: '<div style="font-size:22px;line-height:1;transform:translate(-50%,-50%)">🚀</div>',
  iconSize: [22,22], iconAnchor: [11,11]
});
var marker = L.marker([25.0,121.5], {icon: rocketIcon}).addTo(map);
var trail  = L.polyline([], {color:'#ff4444', weight:2.5, opacity:0.85}).addTo(map);
var pts = [], firstFix = false, lastPan = 0;
var MAX_TRAIL = 800;

function update(lat, lon) {
  var ll = [lat, lon];
  marker.setLatLng(ll);
  pts.push(ll);
  if (pts.length > MAX_TRAIL) pts.shift();
  trail.setLatLngs(pts);
  if (!firstFix) { map.setView(ll, 15, {animate: false}); firstFix = true; }
  else {
    var now = Date.now();
    if (now - lastPan > 2000) { map.panTo(ll, {animate: false}); lastPan = now; }
  }
}
function clearTrail() { pts=[]; trail.setLatLngs([]); firstFix=false; lastPan=0; }
</script>
</body>
</html>"""

    def update_position(self, lat: float, lon: float):
        if not self._ready:
            return
        now = time.monotonic()
        if now - self._last_update < self._MAP_INTERVAL:
            return
        self._last_update = now
        self.page().runJavaScript(f"update({lat},{lon});")


# ─────────────────────────────────────────────
# Main dashboard window
# ─────────────────────────────────────────────

class Dashboard(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Rocket Telemetry Dashboard")
        self.resize(1560, 920)
        self._reader: SerialReader | SimulatedReader | None = None
        self._recorder = FlightRecorder()
        self._tick_count = 0
        self._build_ui()

        # 提升 Windows 計時器精度到 1ms（預設 15ms，會讓 QTimer 嚴重抖動）
        try:
            import ctypes
            ctypes.windll.winmm.timeBeginPeriod(1)
            self._timer_period_set = True
        except Exception:
            self._timer_period_set = False

        self._ui_timer = QTimer()
        self._ui_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._ui_timer.setInterval(33)   # ~30 Hz — drives all UI updates
        self._ui_timer.timeout.connect(self._update_ui)
        self._ui_timer.start()

        # Freeze all long-lived objects so GC never scans them again.
        # Only new short-lived allocations in the hot loop remain trackable.
        gc.freeze()
        self._gc_timer = QTimer()
        self._gc_timer.setInterval(5000)  # manual gen-0 collect every 5 s
        self._gc_timer.timeout.connect(lambda: gc.collect(0))
        self._gc_timer.start()

    # ── Layout ──────────────────────────────

    def _build_ui(self):
        root = QWidget()
        self.setCentralWidget(root)
        vbox = QVBoxLayout(root)
        vbox.setSpacing(6)
        vbox.addLayout(self._conn_bar())

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self._data_panel())

        # Middle column: 3D attitude on top, a-t plot on bottom
        mid_split = QSplitter(Qt.Orientation.Vertical)

        att_box = QGroupBox("3D 姿態可視化")
        att_box.setLayout(QVBoxLayout())
        self.rocket_view = RocketWidget()
        att_box.layout().addWidget(self.rocket_view)
        mid_split.addWidget(att_box)

        accel_box = QGroupBox("加速度大小 |a|-t 圖")
        accel_box.setLayout(QVBoxLayout())
        self.accel_plot = AccelPlotWidget()
        accel_box.layout().addWidget(self.accel_plot)
        mid_split.addWidget(accel_box)

        vel_box = QGroupBox("速度大小 |v|-t 圖")
        vel_box.setLayout(QVBoxLayout())
        self.vel_plot = VelocityPlotWidget()
        vel_box.layout().addWidget(self.vel_plot)
        mid_split.addWidget(vel_box)

        mid_split.setSizes([500, 210, 210])
        splitter.addWidget(mid_split)

        map_box = QGroupBox("GPS 軌跡地圖")
        map_box.setLayout(QVBoxLayout())
        self.map_view = MapWidget()
        map_box.layout().addWidget(self.map_view)
        splitter.addWidget(map_box)

        splitter.setSizes([280, 580, 560])
        vbox.addWidget(splitter, 1)

        self._status = self.statusBar()
        self._status.showMessage("未連線  |  CSV: lat, lon, qw, qx, qy, qz, ax, ay, az, altitude")

    def _conn_bar(self) -> QHBoxLayout:
        hbox = QHBoxLayout()

        hbox.addWidget(QLabel("Port:"))
        self.port_cb = QComboBox()
        self.port_cb.setMinimumWidth(140)
        self._refresh_ports()
        hbox.addWidget(self.port_cb)

        hbox.addWidget(QLabel("Baud:"))
        self.baud_cb = QComboBox()
        self.baud_cb.addItems(["9600","19200","38400","57600","115200","230400"])
        self.baud_cb.setCurrentText("115200")
        hbox.addWidget(self.baud_cb)

        refresh_btn = QPushButton("重新整理 Port")
        refresh_btn.clicked.connect(self._refresh_ports)
        hbox.addWidget(refresh_btn)

        self.conn_btn = QPushButton("連線")
        self.conn_btn.clicked.connect(self._toggle_conn)
        hbox.addWidget(self.conn_btn)

        self.test_btn = QPushButton("測試模式")
        self.test_btn.setStyleSheet(
            "QPushButton{background:#1a6040;}"
            "QPushButton:hover{background:#22884a;}"
            "QPushButton:checked{background:#aa5500;}"
        )
        self.test_btn.clicked.connect(self._toggle_test)
        hbox.addWidget(self.test_btn)

        clear_btn = QPushButton("清除軌跡")
        clear_btn.clicked.connect(
            lambda: self.map_view.page().runJavaScript("clearTrail();")
        )
        hbox.addWidget(clear_btn)

        open_btn = QPushButton("開啟飛行資料夾")
        open_btn.clicked.connect(self._open_flights_folder)
        hbox.addWidget(open_btn)

        model_btn = QPushButton("載入 3D 模型 (STEP/STL)")
        model_btn.setStyleSheet(
            "QPushButton{background:#3a2a6a;}"
            "QPushButton:hover{background:#5a3a9a;}"
        )
        model_btn.clicked.connect(self._load_model)
        hbox.addWidget(model_btn)

        hbox.addStretch()

        # Packet counter label (right side)
        self._pkt_label = QLabel("封包: 0")
        self._pkt_label.setStyleSheet("color:#888;font-size:11px;")
        hbox.addWidget(self._pkt_label)

        return hbox

    def _data_panel(self) -> QWidget:
        panel = QWidget()
        panel.setMaximumWidth(285)
        vbox = QVBoxLayout(panel)
        vbox.setSpacing(8)
        self._lbl: dict[str, QLabel] = {}

        def add_group(title, fields, value_font_size=12):
            box = QGroupBox(title)
            grid = QGridLayout(box)
            grid.setColumnStretch(1, 1)
            for i, (key, unit) in enumerate(fields):
                grid.addWidget(QLabel(key), i, 0)
                lbl = QLabel("---")
                lbl.setFont(QFont("Courier New", value_font_size, QFont.Weight.Bold))
                lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                lbl.setStyleSheet(
                    "color:#00ff99;background:#111122;"
                    "padding:2px 6px;border-radius:4px;min-width:88px;"
                )
                grid.addWidget(lbl, i, 1)
                grid.addWidget(QLabel(unit), i, 2)
                self._lbl[key] = lbl
            vbox.addWidget(box)

        add_group("姿態 Attitude (from quat)", [
            ("Roll",  "°"), ("Pitch", "°"), ("Yaw",   "°"),
        ])
        add_group("四元數 Quaternion", [
            ("Qw", ""), ("Qx", ""), ("Qy", ""), ("Qz", ""),
        ], value_font_size=11)
        add_group("加速度 Acceleration", [
            ("Ax", "m/s²"), ("Ay", "m/s²"), ("Az", "m/s²"),
            ("|a|", "m/s²"),
        ])
        add_group("速度 Velocity", [
            ("Vx", "m/s"), ("Vy", "m/s"), ("Vz", "m/s"),
            ("|v|", "m/s"),
        ])
        add_group("位置 Position", [
            ("Lat", "°"), ("Lon", "°"), ("Alt", "m"),
        ])

        # Recording status indicator
        self._rec_label = QLabel("● 未錄製")
        self._rec_label.setStyleSheet("color:#555;font-size:11px;padding:4px;")
        vbox.addWidget(self._rec_label)

        vbox.addStretch()
        return panel

    # ── Serial control ───────────────────────

    def _refresh_ports(self):
        self.port_cb.clear()
        ports = serial.tools.list_ports.comports()
        for p in ports:
            self.port_cb.addItem(p.device)
        if not ports:
            self.port_cb.addItem("（找不到 Port）")

    def _toggle_conn(self):
        if self._reader and self._reader.isRunning():
            self._reader.stop()
            self._reader.wait()
            self._recorder.stop()
            self.conn_btn.setText("連線")
            self._rec_label.setText("● 未錄製")
            self._rec_label.setStyleSheet("color:#555;font-size:11px;padding:4px;")
            self._status.showMessage(
                f"已斷線  |  已儲存 {self._recorder.count} 筆資料 → {self._recorder.filename}"
            )
        else:
            port = self.port_cb.currentText()
            baud = int(self.baud_cb.currentText())
            self._reader = SerialReader(port, baud)
            self._reader.error_occurred.connect(self._on_error)
            self._reader.start()
            save_path = self._recorder.start()
            self.accel_plot.reset()
            self.vel_plot.reset()
            self.conn_btn.setText("斷線")
            self._rec_label.setText("● 錄製中")
            self._rec_label.setStyleSheet(
                "color:#ff4444;font-size:11px;font-weight:bold;padding:4px;"
            )
            self._pkt_label.setText("封包: 0")
            self._status.showMessage(f"已連線: {port} @ {baud}  |  儲存至: {save_path}")

    # ── UI tick: poll reader + render ─────────

    def _update_ui(self):
        self._tick_count += 1

        if self._reader is None or not self._reader.isRunning():
            return

        d = self._reader.latest
        if d is None:
            return
        self._reader.latest = None

        roll, pitch, yaw = quat_to_euler(d["qw"], d["qx"], d["qy"], d["qz"])
        d["roll"], d["pitch"], d["yaw"] = roll, pitch, yaw

        self._lbl["Roll"].setText(f"{roll:+.2f}")
        self._lbl["Pitch"].setText(f"{pitch:+.2f}")
        self._lbl["Yaw"].setText(f"{yaw:+.2f}")
        self._lbl["Qw"].setText(f"{d['qw']:+.4f}")
        self._lbl["Qx"].setText(f"{d['qx']:+.4f}")
        self._lbl["Qy"].setText(f"{d['qy']:+.4f}")
        self._lbl["Qz"].setText(f"{d['qz']:+.4f}")
        self._lbl["Ax"].setText(f"{d['ax']:+.3f}")
        self._lbl["Ay"].setText(f"{d['ay']:+.3f}")
        self._lbl["Az"].setText(f"{d['az']:+.3f}")
        a_mag = math.sqrt(d['ax']**2 + d['ay']**2 + d['az']**2)
        self._lbl["|a|"].setText(f"{a_mag:.3f}")

        vx, vy, vz = self.vel_plot.current
        self._lbl["Vx"].setText(f"{vx:+.2f}")
        self._lbl["Vy"].setText(f"{vy:+.2f}")
        self._lbl["Vz"].setText(f"{vz:+.2f}")
        v_mag = math.sqrt(vx**2 + vy**2 + vz**2)
        self._lbl["|v|"].setText(f"{v_mag:.2f}")

        self._lbl["Lat"].setText(f"{d['lat']:.6f}")
        self._lbl["Lon"].setText(f"{d['lon']:.6f}")
        self._lbl["Alt"].setText(f"{d['altitude']:.1f}")

        self.rocket_view.set_attitude(d["qw"], d["qx"], d["qy"], d["qz"])

        self.accel_plot.append(d["ax"], d["ay"], d["az"])
        self.vel_plot.append(d["ax"], d["ay"], d["az"])
        if self._tick_count % 5 == 0:
            self.accel_plot.flush()
            self.vel_plot.flush()
            if d["lat"] != 0.0 or d["lon"] != 0.0:
                self.map_view.update_position(d["lat"], d["lon"])

        self._recorder.record(d)
        self._pkt_label.setText(f"封包: {self._recorder.count}")

    def _toggle_test(self):
        if self._reader and self._reader.isRunning():
            self._reader.stop()
            self._reader.wait()
            self._recorder.stop()
            self.test_btn.setText("測試模式")
            self.conn_btn.setEnabled(True)
            self._rec_label.setText("● 未錄製")
            self._rec_label.setStyleSheet("color:#555;font-size:11px;padding:4px;")
            self._status.showMessage(
                f"測試模式結束  |  已儲存 {self._recorder.count} 筆資料 → {self._recorder.filename}"
            )
        else:
            # Stop any live serial connection first
            if self._reader and self._reader.isRunning():
                self._reader.stop(); self._reader.wait()
            self._reader = SimulatedReader()
            self._reader.error_occurred.connect(self._on_error)
            self._reader.start()
            save_path = self._recorder.start()
            self.accel_plot.reset()
            self.vel_plot.reset()
            self.test_btn.setText("停止測試")
            self.conn_btn.setEnabled(False)
            self._rec_label.setText("● 錄製中 (模擬)")
            self._rec_label.setStyleSheet(
                "color:#ffaa00;font-size:11px;font-weight:bold;padding:4px;"
            )
            self._pkt_label.setText("封包: 0")
            self._status.showMessage(f"測試模式運行中  |  儲存至: {save_path}")

    def _on_error(self, msg: str):
        self._recorder.stop()
        self._rec_label.setText("● 未錄製")
        self._rec_label.setStyleSheet("color:#555;font-size:11px;padding:4px;")
        self.conn_btn.setText("連線")
        self._status.showMessage(f"錯誤: {msg}")

    def _load_model(self):
        from PyQt6.QtWidgets import QFileDialog, QMessageBox
        path, _ = QFileDialog.getOpenFileName(
            self, "選擇 3D 模型", "",
            "3D 模型 (*.step *.stp *.stl *.obj *.ply);;STEP (*.step *.stp);;STL (*.stl);;All Files (*)"
        )
        if not path:
            return
        try:
            self.rocket_view.load_model(path)
            self._status.showMessage(f"已載入模型: {os.path.basename(path)}")
        except Exception as e:
            QMessageBox.warning(self, "載入失敗", str(e))

    def _open_flights_folder(self):
        os.makedirs(SAVE_DIR, exist_ok=True)
        os.startfile(SAVE_DIR)

    def closeEvent(self, event):
        if self._reader and self._reader.isRunning():
            self._reader.stop()
            self._reader.wait()
        self._recorder.stop()
        if getattr(self, '_timer_period_set', False):
            try:
                import ctypes
                ctypes.windll.winmm.timeEndPeriod(1)
            except Exception:
                pass
        event.accept()


# ─────────────────────────────────────────────

DARK_STYLE = """
    QMainWindow, QWidget      { background: #0d0d1a; color: #ddd; }
    QGroupBox {
        border: 1px solid #2a2a4a; border-radius: 6px;
        margin-top: 10px; padding-top: 8px;
        font-weight: bold; font-size: 12px;
    }
    QGroupBox::title { subcontrol-origin: margin; left: 10px; color: #44aaff; }
    QPushButton {
        background: #1a4a80; color: white; border: none;
        padding: 5px 14px; border-radius: 4px; font-size: 12px;
    }
    QPushButton:hover   { background: #2266aa; }
    QPushButton:pressed { background: #aa3333; }
    QComboBox {
        background: #181830; color: #eee;
        border: 1px solid #336; padding: 4px 8px; border-radius: 3px;
    }
    QLabel      { color: #bbb; font-size: 12px; }
    QStatusBar  { color: #555; background: #08080f; }
    QSplitter::handle { background: #1a1a2e; width: 3px; }
"""

if __name__ == "__main__":
    QApplication.setAttribute(Qt.ApplicationAttribute.AA_UseDesktopOpenGL)
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(DARK_STYLE)
    w = Dashboard()
    w.show()
    sys.exit(app.exec())

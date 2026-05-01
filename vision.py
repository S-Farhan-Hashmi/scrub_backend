"""
ASV Navigation System - Vision System
======================================
YOLOv5-based object detection. Runs in a background daemon thread.

YOLO class routing:
  'obstacle' → position-based signal → sensor_hub.inject_obstacle_signal()
  'debris'   → debris_count++ (collection metric, no nav action)
  'trash'    → trash_count++  (collection metric, no nav action)

Position mapping for 'obstacle' class:
  x < 1/3  → OBSTACLE_LEFT
  1/3–2/3  → OBSTACLE_FRONT
  x > 2/3  → OBSTACLE_RIGHT
"""

import sys
import time
import logging
import threading
from typing import Optional, List
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch

log = logging.getLogger(__name__)

# ── Constants ─────────────────────────────────────────────────────────────────
CONFIDENCE_THRESHOLD = 0.4
NMS_IOU_THRESHOLD    = 0.5
FRAME_WIDTH          = 640
FRAME_HEIGHT         = 480
INFERENCE_HZ         = 5        # run YOLO at this rate

OBSTACLE_CLASS = "obstacle"
DEBRIS_CLASS   = "debris"
TRASH_CLASS    = "trash"


@dataclass
class Detection:
    class_name: str
    confidence: float
    x_norm: float   # centre x, normalised [0, 1]
    y_norm: float
    w_norm: float
    h_norm: float
    signal: str = "NONE"   # only set for obstacle class


@dataclass
class VisionSnapshot:
    detections:      List[Detection] = field(default_factory=list)
    obstacle_signal: str   = "NONE"
    debris_count:    int   = 0
    trash_count:     int   = 0
    fps:             float = 0.0
    timestamp:       float = 0.0


class VisionSystem:
    """
    Wraps YOLOv5 model + camera. Runs entirely in a daemon thread.

    Usage:
        vs = VisionSystem(model_path="best_fixed.pt")
        vs.start(sensor_hub=sensor_hub)
        frame_bytes = vs.get_latest_frame()   # for MJPEG stream
        snap        = vs.get_snapshot()       # for dashboard
        vs.stop()
    """

    def __init__(self,
                 model_path:    str   = "best_fixed.pt",
                 camera_device: str   = "/dev/video0",
                 conf_thresh:   float = CONFIDENCE_THRESHOLD,
                 iou_thresh:    float = NMS_IOU_THRESHOLD):
        self._model_path    = model_path
        self._camera_device = camera_device
        self._conf          = conf_thresh
        self._iou           = iou_thresh

        self._model         = None
        self._device        = None
        self._cap           = None
        self._names: list   = []

        self._lock          = threading.Lock()
        self._latest_frame: Optional[bytes] = None
        self._snapshot      = VisionSnapshot()
        self._running       = False
        self._sensor_hub    = None

        # Cumulative mission counters
        self._total_debris  = 0
        self._total_trash   = 0

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def start(self, sensor_hub=None) -> None:
        self._sensor_hub = sensor_hub
        self._load_model()    # graceful — sets self._model = None if missing
        self._open_camera()
        self._running = True
        threading.Thread(target=self._inference_loop,
                         name="VisionSystem", daemon=True).start()
        log.info("VisionSystem started (model=%s, cam=%s, yolo=%s).",
                 self._model_path, self._camera_device,
                 "ON" if self._model else "OFF — raw feed only")

    def stop(self) -> None:
        self._running = False
        if self._cap:
            self._cap.release()
        log.info("VisionSystem stopped. debris=%d trash=%d",
                 self._total_debris, self._total_trash)

    # ── Consumer API ──────────────────────────────────────────────────────────

    def get_latest_frame(self) -> Optional[bytes]:
        """Return latest annotated JPEG bytes for MJPEG streaming."""
        with self._lock:
            return self._latest_frame

    def get_snapshot(self) -> VisionSnapshot:
        with self._lock:
            return self._snapshot

    # ── Setup ─────────────────────────────────────────────────────────────────

    def _load_model(self) -> None:
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if not Path(self._model_path).exists():
            log.warning("YOLO model not found at '%s' — streaming raw camera feed (no detection).",
                        self._model_path)
            self._model = None
            return
        log.info("Loading YOLO model on %s …", self._device)
        try:
            sys.path.insert(0, str(Path(__file__).parent))
            from models.experimental import attempt_load
            self._model = attempt_load(self._model_path, device=self._device)
            self._model.eval()
            self._names = list(self._model.names.values()) \
                if isinstance(self._model.names, dict) else self._model.names
        except ImportError:
            log.warning("YOLOv5 repo not found — trying torch.hub fallback.")
            try:
                self._model = torch.hub.load(
                    "ultralytics/yolov5", "custom",
                    path=self._model_path, device=self._device, force_reload=False
                )
                self._names = self._model.names
            except Exception as exc:
                log.warning("torch.hub load failed (%s) — raw feed only.", exc)
                self._model = None
                return
        except Exception as exc:
            log.warning("Model load error (%s) — raw feed only.", exc)
            self._model = None
            return
        log.info("Model loaded. Classes: %s", self._names)

    def _open_camera(self) -> None:
        # Accept both integer index (e.g. 0 for Windows webcam)
        # and string device path (e.g. '/dev/video0' for Linux)
        try:
            cam_id = int(self._camera_device)   # works for '0', '1', etc.
        except (ValueError, TypeError):
            cam_id = self._camera_device         # string path — Linux

        if isinstance(cam_id, int):
            self._cap = cv2.VideoCapture(cam_id)  # no CAP_V4L2 on Windows
        else:
            self._cap = cv2.VideoCapture(cam_id, cv2.CAP_V4L2)
            self._cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))

        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_WIDTH)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
        if not self._cap.isOpened():
            raise RuntimeError(f"Cannot open camera: {self._camera_device}")
        log.info("Camera opened: %s", self._camera_device)

    # ── Inference loop ────────────────────────────────────────────────────────

    def _inference_loop(self) -> None:
        interval    = 1.0 / INFERENCE_HZ
        fps_frames  = 0
        fps_timer   = time.monotonic()
        fps         = 0.0

        while self._running:
            t0 = time.monotonic()

            ret, frame = self._cap.read()
            if not ret:
                log.warning("Camera read failed — retrying.")
                time.sleep(0.2)
                continue

            fps_frames += 1
            now = time.monotonic()
            if now - fps_timer >= 1.0:
                fps       = fps_frames / (now - fps_timer)
                fps_frames = 0
                fps_timer  = now

            # Skip inference if model not loaded (raw feed mode)
            try:
                detections = self._run_inference(frame) if self._model else []
            except Exception as exc:
                log.warning("Inference error: %s", exc)
                detections = []

            # Route detections by class
            obstacle_signal = "NONE"
            frame_debris = 0
            frame_trash  = 0

            for d in detections:
                if d.class_name == OBSTACLE_CLASS:
                    if d.signal != "NONE":
                        obstacle_signal = d.signal   # last one wins; priority below
                elif d.class_name == DEBRIS_CLASS:
                    frame_debris += 1
                elif d.class_name == TRASH_CLASS:
                    frame_trash += 1

            # Priority: FRONT > LEFT > RIGHT
            obs_signals = [d.signal for d in detections
                           if d.class_name == OBSTACLE_CLASS and d.signal != "NONE"]
            if "OBSTACLE_FRONT" in obs_signals:
                obstacle_signal = "OBSTACLE_FRONT"
            elif "OBSTACLE_LEFT" in obs_signals:
                obstacle_signal = "OBSTACLE_LEFT"
            elif "OBSTACLE_RIGHT" in obs_signals:
                obstacle_signal = "OBSTACLE_RIGHT"

            # Inject into nav system
            if obstacle_signal != "NONE" and self._sensor_hub:
                self._sensor_hub.inject_obstacle_signal(obstacle_signal)

            self._total_debris += frame_debris
            self._total_trash  += frame_trash

            # Annotate and encode frame
            annotated  = self._annotate(frame, detections, obstacle_signal)
            ok, buf    = cv2.imencode(".jpg", annotated,
                                      [cv2.IMWRITE_JPEG_QUALITY, 80])
            jpeg_bytes = buf.tobytes() if ok else None

            snap = VisionSnapshot(
                detections      = detections,
                obstacle_signal = obstacle_signal,
                debris_count    = self._total_debris,
                trash_count     = self._total_trash,
                fps             = fps,
                timestamp       = now,
            )

            with self._lock:
                self._latest_frame = jpeg_bytes
                self._snapshot     = snap

            time.sleep(max(0.0, interval - (time.monotonic() - t0)))

    # ── Inference helpers ─────────────────────────────────────────────────────

    def _run_inference(self, frame: np.ndarray) -> List[Detection]:
        try:
            from utils.augmentations import letterbox
            from utils.general import non_max_suppression
            img = letterbox(frame, new_shape=640)[0]
            img = img[:, :, ::-1].transpose(2, 0, 1)
            img = np.ascontiguousarray(img)
            img = torch.from_numpy(img).to(self._device).float() / 255.0
            img = img.unsqueeze(0)
            with torch.no_grad():
                pred = self._model(img)[0]
            pred = non_max_suppression(pred, self._conf, self._iou)
            return self._parse_pred(pred, frame.shape)
        except ImportError:
            results = self._model(frame)
            return self._parse_hub(results, frame.shape)

    def _parse_pred(self, pred, shape) -> List[Detection]:
        h, w = shape[:2]
        out  = []
        for det in pred:
            if not len(det):
                continue
            for *xyxy, conf, cls in det:
                x1, y1, x2, y2 = (float(v) for v in xyxy)
                cx = (x1 + x2) / 2 / w
                cy = (y1 + y2) / 2 / h
                cw = (x2 - x1) / w
                ch = (y2 - y1) / h
                name   = self._names[int(cls)] if self._names else str(int(cls))
                signal = self._pos_to_signal(cx) if name == OBSTACLE_CLASS else "NONE"
                out.append(Detection(name, float(conf), cx, cy, cw, ch, signal))
        return out

    def _parse_hub(self, results, shape) -> List[Detection]:
        h, w = shape[:2]
        out  = []
        for *xyxy, conf, cls in results.xyxy[0].cpu().numpy():
            cx = (xyxy[0] + xyxy[2]) / 2 / w
            cy = (xyxy[1] + xyxy[3]) / 2 / h
            cw = (xyxy[2] - xyxy[0]) / w
            ch = (xyxy[3] - xyxy[1]) / h
            name   = self._names[int(cls)] if self._names else str(int(cls))
            signal = self._pos_to_signal(cx) if name == OBSTACLE_CLASS else "NONE"
            out.append(Detection(name, float(conf), cx, cy, cw, ch, signal))
        return out

    @staticmethod
    def _pos_to_signal(x_norm: float) -> str:
        if x_norm < 1/3:
            return "OBSTACLE_LEFT"
        elif x_norm > 2/3:
            return "OBSTACLE_RIGHT"
        return "OBSTACLE_FRONT"

    # ── Frame annotation ──────────────────────────────────────────────────────

    def _annotate(self, frame: np.ndarray,
                  detections: List[Detection],
                  signal: str) -> np.ndarray:
        out = frame.copy()
        h, w = out.shape[:2]

        # Guide lines
        cv2.line(out, (w // 3, 0),     (w // 3, h),     (60, 60, 60), 1)
        cv2.line(out, (2 * w // 3, 0), (2 * w // 3, h), (60, 60, 60), 1)

        COLOR = {
            OBSTACLE_CLASS: (0, 0, 255),    # red
            DEBRIS_CLASS:   (0, 165, 255),  # orange
            TRASH_CLASS:    (0, 255, 255),  # yellow
        }

        for d in detections:
            x1 = int((d.x_norm - d.w_norm / 2) * w)
            y1 = int((d.y_norm - d.h_norm / 2) * h)
            x2 = int((d.x_norm + d.w_norm / 2) * w)
            y2 = int((d.y_norm + d.h_norm / 2) * h)
            color = COLOR.get(d.class_name, (200, 200, 200))
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
            cv2.putText(out, f"{d.class_name} {d.confidence:.2f}",
                        (x1, max(y1 - 6, 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

        # Status bar
        sig_color = (0, 0, 255) if signal != "NONE" else (0, 255, 0)
        cv2.putText(out, f"NAV: {signal}",       (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, sig_color, 2)
        cv2.putText(out,
                    f"Debris:{self._total_debris}  Trash:{self._total_trash}",
                    (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        return out

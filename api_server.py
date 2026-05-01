"""
ASV Navigation System - REST API + WebSocket Server
=====================================================
Flask + SocketIO server that exposes mission state, sensor data,
live video feed and manual controls to a dashboard / ground station.

Runs in a background daemon thread — never blocks the 10 Hz control loop.

Routes:
    GET  /                            Dashboard HTML
    GET  /video_feed                  MJPEG live stream (annotated)
    GET  /api/mission                 Navigation status JSON
    GET  /api/sensors                 Water quality JSON
    GET  /api/vision                  Vision / detection stats JSON
    POST /api/inject_obstacle/<sig>   Manual obstacle injection (testing)

SocketIO events (pushed every 1 s):
    sensor_update   → water quality readings
    mission_update  → nav progress + state
    vision_update   → obstacle signal + collection counts
"""

import time
import logging
import threading
from typing import Optional

from flask import Flask, Response, jsonify, render_template_string
from flask_socketio import SocketIO

log = logging.getLogger(__name__)

PUSH_INTERVAL_S = 1.0

# ── Minimal dashboard HTML ────────────────────────────────────────────────────
DASHBOARD_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>SCRUB — Mission Dashboard</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/socket.io/4.5.4/socket.io.js"></script>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { background: #0d1117; color: #e6edf3; font-family: 'Segoe UI', sans-serif; padding: 20px; }
  h1 { color: #58a6ff; margin-bottom: 16px; font-size: 1.4rem; }
  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
  .card { background: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 16px; }
  .card h2 { font-size: 0.85rem; color: #8b949e; text-transform: uppercase; margin-bottom: 12px; }
  .val { font-size: 1.5rem; font-weight: 600; color: #58a6ff; }
  .label { font-size: 0.75rem; color: #8b949e; margin-top: 2px; }
  .row { margin-bottom: 10px; }
  .badge { display: inline-block; padding: 2px 10px; border-radius: 12px;
           font-size: 0.75rem; font-weight: 600; }
  .badge-ok   { background: #1a4731; color: #3fb950; }
  .badge-warn { background: #3d2b1f; color: #f0883e; }
  .badge-err  { background: #3d1a1a; color: #f85149; }
  #video-feed { width: 100%; border-radius: 6px; margin-top: 10px; }
  .full { grid-column: 1 / -1; }
</style>
</head>
<body>
<h1>🚤 SCRUB — Mission Dashboard</h1>
<div class="grid">

  <!-- Mission -->
  <div class="card">
    <h2>Navigation</h2>
    <div class="row"><div class="val" id="nav-progress">—</div><div class="label">Progress</div></div>
    <div class="row"><div class="val" id="nav-wp">—</div><div class="label">Waypoint</div></div>
    <div class="row"><div class="val" id="nav-state">—</div><div class="label">State</div></div>
    <div class="row"><div class="val" id="nav-hdg">—</div><div class="label">Heading Error</div></div>
  </div>

  <!-- Vision -->
  <div class="card">
    <h2>Vision</h2>
    <div class="row"><div class="val" id="vis-signal">—</div><div class="label">Obstacle Signal</div></div>
    <div class="row"><div class="val" id="vis-debris">—</div><div class="label">Debris Collected</div></div>
    <div class="row"><div class="val" id="vis-trash">—</div><div class="label">Trash Collected</div></div>
    <div class="row"><div class="val" id="vis-fps">—</div><div class="label">Camera FPS</div></div>
  </div>

  <!-- Water Quality -->
  <div class="card">
    <h2>Water Quality</h2>
    <div class="row"><div class="val" id="wq-ph">—</div><div class="label">pH</div></div>
    <div class="row"><div class="val" id="wq-tds">—</div><div class="label">TDS (ppm)</div></div>
    <div class="row"><div class="val" id="wq-turb">—</div><div class="label">Turbidity (NTU)</div></div>
    <div class="row"><div class="val" id="wq-aq">—</div><div class="label">Air Quality (ppm)</div></div>
  </div>

  <!-- Camera Feed -->
  <div class="card">
    <h2>Live Feed</h2>
    <img id="video-feed" src="/video_feed" alt="Camera feed">
  </div>

</div>

<script>
var socket = io();

socket.on("mission_update", function(d) {
  document.getElementById("nav-progress").innerText = (d.progress * 100).toFixed(1) + "%";
  document.getElementById("nav-wp").innerText = d.waypoint_index + " / " + d.waypoint_total;
  document.getElementById("nav-state").innerText = d.state;
  document.getElementById("nav-hdg").innerText = d.heading_error !== null
    ? d.heading_error.toFixed(1) + "°" : "—";
});

socket.on("vision_update", function(d) {
  document.getElementById("vis-signal").innerText = d.obstacle_signal;
  document.getElementById("vis-debris").innerText = d.debris_count;
  document.getElementById("vis-trash").innerText  = d.trash_count;
  document.getElementById("vis-fps").innerText    = d.fps.toFixed(1);
});

socket.on("sensor_update", function(d) {
  document.getElementById("wq-ph").innerText   = d.pH    !== null ? parseFloat(d.pH).toFixed(2)   : "—";
  document.getElementById("wq-tds").innerText  = d.TDS   !== null ? parseFloat(d.TDS).toFixed(0)  : "—";
  document.getElementById("wq-turb").innerText = d.Turbidity !== null
    ? parseFloat(d.Turbidity).toFixed(1) : "—";
  document.getElementById("wq-aq").innerText   = d.AirQuality !== null
    ? parseFloat(d.AirQuality).toFixed(0) : "—";
});
</script>
</body>
</html>
"""


class ApiServer:
    """
    REST + WebSocket API server for the ASV mission.

    Usage:
        server = ApiServer(
            mission_controller = mc,
            water_quality      = wqs,
            vision             = vs,
        )
        server.start(host="0.0.0.0", port=5000)
    """

    def __init__(self,
                 mission_controller=None,
                 water_quality=None,
                 vision=None):
        self._mc      = mission_controller
        self._wq      = water_quality
        self._vis     = vision
        self._running = False

        self._app = Flask(__name__)
        self._sio = SocketIO(self._app, cors_allowed_origins="*",
                             async_mode="threading", logger=False,
                             engineio_logger=False)
        self._register_routes()

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def start(self, host: str = "0.0.0.0", port: int = 5000) -> None:
        self._running = True

        threading.Thread(target=self._push_loop,
                         name="API-Push", daemon=True).start()
        threading.Thread(
            target=lambda: self._sio.run(
                self._app, host=host, port=port,
                debug=False, use_reloader=False, log_output=False
            ),
            name="API-Flask", daemon=True
        ).start()

        log.info("ApiServer running at http://%s:%d", host, port)

    def stop(self) -> None:
        self._running = False

    # ── SocketIO push loop ────────────────────────────────────────────────────

    def _push_loop(self) -> None:
        while self._running:
            try:
                if self._wq:
                    self._sio.emit("sensor_update",
                                   self._wq.get_latest().to_dict())
                if self._mc:
                    self._sio.emit("mission_update",
                                   self._mission_dict())
                if self._vis:
                    snap = self._vis.get_snapshot()
                    self._sio.emit("vision_update", {
                        "obstacle_signal": snap.obstacle_signal,
                        "debris_count":    snap.debris_count,
                        "trash_count":     snap.trash_count,
                        "fps":             round(snap.fps, 1),
                    })
            except Exception as exc:
                log.debug("Push loop error: %s", exc)
            time.sleep(PUSH_INTERVAL_S)

    # ── Routes ────────────────────────────────────────────────────────────────

    def _register_routes(self) -> None:
        app = self._app

        @app.route("/")
        def index():
            return render_template_string(DASHBOARD_HTML)

        @app.route("/video_feed")
        def video_feed():
            return Response(self._mjpeg_stream(),
                            mimetype="multipart/x-mixed-replace; boundary=frame")

        @app.route("/api/mission")
        def api_mission():
            return jsonify(self._mission_dict())

        @app.route("/api/sensors")
        def api_sensors():
            if self._wq:
                return jsonify(self._wq.get_latest().to_dict())
            return jsonify({"error": "Water quality sensor not available"}), 503

        @app.route("/api/vision")
        def api_vision():
            if self._vis:
                snap = self._vis.get_snapshot()
                return jsonify({
                    "obstacle_signal": snap.obstacle_signal,
                    "debris_count":    snap.debris_count,
                    "trash_count":     snap.trash_count,
                    "fps":             round(snap.fps, 1),
                    "detections":      len(snap.detections),
                    "timestamp":       snap.timestamp,
                })
            return jsonify({"error": "Vision system not available"}), 503

        @app.route("/api/inject_obstacle/<signal>", methods=["POST"])
        def api_inject(signal):
            valid = {"OBSTACLE_FRONT", "OBSTACLE_LEFT",
                     "OBSTACLE_RIGHT", "CLEAR", "NONE"}
            sig = signal.upper()
            if sig not in valid:
                return jsonify({"error": f"Invalid signal '{sig}'",
                                "valid": list(valid)}), 400
            if self._mc:
                self._mc.inject_obstacle_signal(sig)
                return jsonify({"injected": sig})
            return jsonify({"error": "Mission controller not available"}), 503

    # ── MJPEG generator ───────────────────────────────────────────────────────

    def _mjpeg_stream(self):
        while True:
            frame = self._vis.get_latest_frame() if self._vis else None
            if frame:
                yield (b"--frame\r\n"
                       b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n")
            else:
                time.sleep(0.1)

    # ── Mission status helper ─────────────────────────────────────────────────

    def _mission_dict(self) -> dict:
        if not self._mc:
            return {"error": "Mission controller not available"}
        nav = self._mc.navigator
        return {
            "state":          nav.state.name,
            "progress":       round(nav.progress, 4),
            "waypoint_index": nav.current_idx,
            "waypoint_total": len(nav.waypoints),
            "dist_to_wp":     round(nav.dist_to_wp, 2),
            "heading_error":  round(nav.heading_err, 2),
            "is_complete":    nav.is_complete,
            "lat":            nav.current_lat,
            "lon":            nav.current_lon,
        }

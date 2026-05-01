"""
ASV Navigation System - Water Quality Sensor
=============================================
Reads pH, TDS, Turbidity, AirQuality from the Arduino sensor board
via UART serial in a background daemon thread.

Arduino sends a comma-separated line every ~2 s:
    "7.2,450,12.5,350\n"
     pH  TDS Turb  AQ

Port is separate from the STM32 port (/dev/ttyAMA0).
Defaults to /dev/serial0 — override in config or via constructor.

Fails gracefully: if the port isn't available the mission still runs.
"""

import time
import threading
import logging
from dataclasses import dataclass
from typing import Optional

log = logging.getLogger(__name__)

DEFAULT_PORT = "/dev/serial0"
DEFAULT_BAUD = 9600
READ_INTERVAL = 2.0     # seconds between reads


@dataclass
class WaterQualityReading:
    ph:              Optional[float] = None
    tds_ppm:         Optional[float] = None
    turbidity_ntu:   Optional[float] = None
    air_quality_ppm: Optional[float] = None
    timestamp:       float           = 0.0
    valid:           bool            = False

    def to_dict(self) -> dict:
        return {
            "pH":         self.ph,
            "TDS":        self.tds_ppm,
            "Turbidity":  self.turbidity_ntu,
            "AirQuality": self.air_quality_ppm,
            "timestamp":  self.timestamp,
            "valid":      self.valid,
        }


class WaterQualitySensor:
    """
    Background reader for onboard water quality sensors.

    Usage:
        wqs = WaterQualitySensor()
        wqs.start()
        reading = wqs.get_latest()   # WaterQualityReading
        wqs.stop()
    """

    def __init__(self, port: str = DEFAULT_PORT, baud: int = DEFAULT_BAUD):
        self._port    = port
        self._baud    = baud
        self._ser     = None
        self._lock    = threading.Lock()
        self._latest  = WaterQualityReading()
        self._running = False

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def start(self) -> None:
        try:
            import serial
            self._ser = serial.Serial(self._port, self._baud, timeout=1)
            log.info("WaterQualitySensor: opened %s @ %d baud.",
                     self._port, self._baud)
        except Exception as exc:
            log.warning("WaterQualitySensor: cannot open %s (%s) — disabled.",
                        self._port, exc)
            return   # sensor is optional — mission continues

        self._running = True
        threading.Thread(target=self._read_loop,
                         name="WaterQuality", daemon=True).start()

    def stop(self) -> None:
        self._running = False
        if self._ser and self._ser.is_open:
            self._ser.close()
        log.info("WaterQualitySensor stopped.")

    # ── Consumer API ──────────────────────────────────────────────────────────

    def get_latest(self) -> WaterQualityReading:
        with self._lock:
            return self._latest

    # ── Background thread ─────────────────────────────────────────────────────

    def _read_loop(self) -> None:
        log.debug("WaterQuality reader thread started.")
        while self._running:
            try:
                raw = self._ser.readline().decode("ascii", errors="ignore").strip()
                if not raw:
                    continue
                parts = raw.split(",")
                if len(parts) == 4:
                    reading = WaterQualityReading(
                        ph              = float(parts[0]),
                        tds_ppm         = float(parts[1]),
                        turbidity_ntu   = float(parts[2]),
                        air_quality_ppm = float(parts[3]),
                        timestamp       = time.monotonic(),
                        valid           = True,
                    )
                    with self._lock:
                        self._latest = reading
                    log.debug("Water: pH=%.2f TDS=%.0f Turb=%.1f AQ=%.0f",
                              reading.ph, reading.tds_ppm,
                              reading.turbidity_ntu, reading.air_quality_ppm)
                else:
                    log.debug("WaterQuality: unexpected format: %r", raw)
            except ValueError as exc:
                log.debug("WaterQuality parse error: %s", exc)
            except Exception as exc:
                if self._running:
                    log.warning("WaterQuality read error: %s", exc)
                    time.sleep(READ_INTERVAL)

            time.sleep(READ_INTERVAL)

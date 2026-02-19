"""DoaPlugin — Direction of Arrival head tracking via XVF3800 mic array.

Wraps the existing HeadTracker (doa_tracker.py) and publishes
HeadTarget updates to the shared HeadTargetBus.
"""

import asyncio
import logging
import time

from ..doa_tracker import HeadTracker
from ..head_target import HeadTarget
from ..plugin import Plugin

logger = logging.getLogger(__name__)


class DoaPlugin(Plugin):
    """XVF3800 DOA-based head tracking plugin."""

    name = "doa"

    def __init__(self, app):
        super().__init__(app)
        doa_cfg = app.config.plugins.doa
        self._tracker = HeadTracker(
            poll_interval=doa_cfg.poll_interval,
            smoothing=doa_cfg.smoothing,
            max_yaw=doa_cfg.max_yaw,
            no_speech_timeout=doa_cfg.no_speech_timeout,
        )
        self._poll_interval = doa_cfg.poll_interval
        self._enabled_mode = doa_cfg.enabled  # "auto" | "true" | "false"

    def setup(self) -> bool:
        """Try to open XVF3800 USB device."""
        if not self._tracker.start():
            if self._enabled_mode == "true":
                raise RuntimeError("DOA plugin required but XVF3800 not found")
            return False
        return True

    async def start(self):
        logger.info("DOA plugin started")
        try:
            while self._running:
                # Pause during TTS to avoid tracking robot's own voice
                if self.app.is_speaking:
                    self._tracker.pause()
                else:
                    self._tracker.resume()

                yaw = self._tracker.update()
                if yaw is not None:
                    self.app.head_targets.publish(HeadTarget(
                        yaw=yaw,
                        pitch=0.0,
                        confidence=0.8,
                        source="doa",
                        timestamp=time.monotonic(),
                    ))

                await asyncio.sleep(self._poll_interval)
        finally:
            self._tracker.stop()
            logger.info("DOA plugin stopped")

    async def stop(self):
        self._running = False

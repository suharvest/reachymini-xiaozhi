"""MotionPlugin — robot expression execution and head tracking fusion.

Consumes the HeadTargetBus for fused head tracking (face + DOA),
processes emotion queue, and plays idle animations.
"""

import asyncio
import logging
import time

from ..plugin import Plugin

logger = logging.getLogger(__name__)


class MotionPlugin(Plugin):
    """Execute robot expressions and fused head tracking."""

    name = "motion"

    def __init__(self, app):
        super().__init__(app)
        # Head tracking EMA state
        self._current_yaw = 0.0
        self._current_pitch = 0.0
        self._smoothing = app.config.motion.head_tracking_smoothing
        self._min_angle_change = 3.0  # degrees
        self._last_applied_yaw = 0.0
        self._last_applied_pitch = 0.0
        # Neutral decay rate when no tracking data
        self._neutral_decay = 0.05

    async def start(self):
        await asyncio.gather(
            self._motion_loop(),
            self._head_tracking_loop(),
        )

    async def _motion_loop(self):
        """Process queued expressions and idle animations."""
        logger.info("Motion loop started")
        last_idle = time.monotonic()
        config = self.app.config.motion

        while self._running:
            expr = self.app.emotions.get_next_expression()
            if expr:
                self.app.robot.execute_expression(expr)
                await asyncio.sleep(expr.head.duration if expr.head else 0.5)
                last_idle = time.monotonic()
            elif (
                config.idle_animation
                and not self.app.is_speaking
                and time.monotonic() - last_idle > config.idle_animation_interval
            ):
                idle_expr = self.app.emotions.get_idle_expression()
                self.app.robot.execute_expression(idle_expr)
                last_idle = time.monotonic()
                await asyncio.sleep(idle_expr.head.duration if idle_expr.head else 1.0)
            else:
                await asyncio.sleep(0.1)

        logger.info("Motion loop stopped")

    async def _head_tracking_loop(self):
        """Consume fused head targets and drive the robot head."""
        logger.info("Head tracking fusion loop started")
        poll_interval = self.app.config.motion.head_tracking_poll_interval

        while self._running:
            if self.app.is_speaking:
                # Freeze head position during TTS
                await asyncio.sleep(poll_interval)
                continue

            target = self.app.head_targets.get_fused_target()

            if target.source == "none":
                # No tracking data — gradual decay to neutral
                self._current_yaw += self._neutral_decay * (0.0 - self._current_yaw)
                self._current_pitch += self._neutral_decay * (0.0 - self._current_pitch)
            else:
                # EMA smoothing toward target
                self._current_yaw += self._smoothing * (target.yaw - self._current_yaw)
                self._current_pitch += self._smoothing * (target.pitch - self._current_pitch)

            # Only send update if change is significant
            delta_yaw = abs(self._current_yaw - self._last_applied_yaw)
            delta_pitch = abs(self._current_pitch - self._last_applied_pitch)

            if delta_yaw >= self._min_angle_change or delta_pitch >= self._min_angle_change:
                self.app.robot.set_head_pose(self._current_yaw, self._current_pitch)
                self._last_applied_yaw = self._current_yaw
                self._last_applied_pitch = self._current_pitch

            await asyncio.sleep(poll_interval)

        logger.info("Head tracking fusion loop stopped")

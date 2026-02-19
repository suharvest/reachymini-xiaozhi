"""Central application context and plugin orchestrator.

BridgeApp holds shared state (config, robot, head targets, emotions)
and manages the lifecycle of registered plugins.
"""

import asyncio
import logging
from typing import List

from .config import BridgeConfig
from .emotion_mapper import EmotionMapper
from .head_target import HeadTargetBus
from .plugin import Plugin
from .robot_controller import RobotController

logger = logging.getLogger(__name__)


class BridgeApp:
    """Central application that orchestrates all plugins."""

    def __init__(self, config: BridgeConfig) -> None:
        self.config = config
        self.robot = RobotController(media_backend=config.audio.media_backend)
        self.head_targets = HeadTargetBus()
        self.emotions = EmotionMapper(intensity=config.motion.emotion_intensity)

        # Shared flags for inter-plugin coordination
        self.is_speaking = False

        self._plugins: List[Plugin] = []

    def register(self, plugin: Plugin) -> bool:
        """Register a plugin. Calls setup() and skips if it returns False.

        For plugins with enabled="auto", setup() failure is silent.
        For plugins with enabled="true", setup() failure raises an error.
        """
        try:
            if not plugin.setup():
                logger.info(f"Plugin '{plugin.name}' skipped (setup returned False)")
                return False
        except Exception as e:
            logger.warning(f"Plugin '{plugin.name}' setup failed: {e}")
            return False

        self._plugins.append(plugin)
        logger.info(f"Plugin '{plugin.name}' registered")
        return True

    async def run(self) -> None:
        """Start all registered plugins concurrently."""
        if not self._plugins:
            logger.warning("No plugins registered, nothing to run")
            return

        plugin_names = [p.name for p in self._plugins]
        logger.info(f"Starting plugins: {', '.join(plugin_names)}")

        tasks = []
        for plugin in self._plugins:
            plugin._running = True
            tasks.append(asyncio.create_task(plugin.start(), name=plugin.name))

        try:
            await asyncio.gather(*tasks)
        except asyncio.CancelledError:
            logger.info("Plugins cancelled")
        except Exception as e:
            logger.error(f"Plugin error: {e}")
        finally:
            await self.shutdown()

    async def shutdown(self) -> None:
        """Stop all plugins in reverse registration order."""
        logger.info("Shutting down plugins...")
        for plugin in reversed(self._plugins):
            try:
                await plugin.stop()
                logger.debug(f"Plugin '{plugin.name}' stopped")
            except Exception as e:
                logger.warning(f"Error stopping plugin '{plugin.name}': {e}")
        self._plugins.clear()

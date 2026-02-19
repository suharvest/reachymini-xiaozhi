"""Plugin base class for the Reachy Mini bridge.

All feature modules (DOA tracking, face tracking, xiaozhi protocol, etc.)
extend this base class to plug into the BridgeApp lifecycle.
"""

import logging
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .app import BridgeApp

logger = logging.getLogger(__name__)


class Plugin(ABC):
    """Base class for bridge plugins.

    Lifecycle:
      1. __init__(app) — store reference to shared app context
      2. setup() — check hardware / deps, return False to gracefully skip
      3. start() — main async coroutine, gathered with other plugins
      4. stop() — signal shutdown (called in reverse registration order)
    """

    name: str = "unnamed"

    def __init__(self, app: "BridgeApp") -> None:
        self.app = app
        self._running = False

    def setup(self) -> bool:
        """Check hardware availability and prerequisites.

        Returns True if the plugin can run, False to skip gracefully.
        Called synchronously before the async event loop starts.
        """
        return True

    @abstractmethod
    async def start(self) -> None:
        """Main async entry point. Runs until stop() is called.

        Plugins needing multiple concurrent loops should use
        asyncio.gather() internally.
        """
        ...

    async def stop(self) -> None:
        """Signal the plugin to shut down gracefully."""
        self._running = False

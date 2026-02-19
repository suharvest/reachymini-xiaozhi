"""Main entry point for the Reachy Mini <-> Xiaozhi bridge.

Plugin-based architecture:
  - MotionPlugin: emotions, idle animations, fused head tracking
  - DoaPlugin: XVF3800 DOA-based head tracking (auto-detect)
  - FaceTrackerPlugin: Hailo NPU face tracking (auto-detect)
  - XiaozhiPlugin: protocol connection, audio, MCP, watchdog
"""

import argparse
import asyncio
import logging
import signal

from .app import BridgeApp
from .config import BridgeConfig
from .plugins.motion_plugin import MotionPlugin
from .plugins.xiaozhi_plugin import XiaozhiPlugin

logger = logging.getLogger(__name__)


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Reachy Mini <-> Xiaozhi LLM Conversation Bridge"
    )
    parser.add_argument(
        "-c", "--config",
        type=str,
        default="bridge_config.yaml",
        help="Path to YAML config file (default: bridge_config.yaml)",
    )
    parser.add_argument(
        "-u", "--url",
        type=str,
        default=None,
        help="Xiaozhi WebSocket server URL (overrides config)",
    )
    parser.add_argument(
        "-t", "--token",
        type=str,
        default=None,
        help="Authorization token (overrides config)",
    )
    parser.add_argument(
        "--backend",
        type=str,
        choices=["default_no_video", "gstreamer_no_video", "webrtc"],
        default=None,
        help="Reachy Mini media backend (overrides config)",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable debug logging",
    )
    parser.add_argument(
        "--generate-config",
        action="store_true",
        help="Generate a default config file and exit",
    )

    args = parser.parse_args()

    # Load or generate config
    config = BridgeConfig.from_yaml(args.config)

    if args.generate_config:
        config.to_yaml(args.config)
        print(f"Generated default config: {args.config}")
        return

    # Apply CLI overrides
    if args.url:
        config.server.websocket_url = args.url
    if args.token:
        config.server.token = args.token
    if args.backend:
        config.audio.media_backend = args.backend
    if args.verbose:
        config.log_level = "DEBUG"

    # Setup logging
    logging.basicConfig(
        level=getattr(logging, config.log_level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    # Create app
    app = BridgeApp(config)

    # Connect to robot
    logger.info("Connecting to Reachy Mini...")
    if not app.robot.connect():
        logger.error("Failed to connect to Reachy Mini")
        return

    # Always register motion plugin (emotions + fused head tracking)
    app.register(MotionPlugin(app))

    # Auto-detect and register DOA tracking plugin
    if config.plugins.doa.enabled != "false":
        try:
            from .plugins.doa_plugin import DoaPlugin
            app.register(DoaPlugin(app))
        except ImportError as e:
            logger.debug(f"DOA plugin unavailable: {e}")

    # Auto-detect and register face tracking plugin
    if config.plugins.face_tracker.enabled != "false":
        try:
            from .plugins.face_tracker_plugin import FaceTrackerPlugin
            app.register(FaceTrackerPlugin(app))
        except ImportError as e:
            logger.debug(f"Face tracker plugin unavailable: {e}")

    # Xiaozhi conversation plugin (protocol + audio + MCP + watchdog)
    app.register(XiaozhiPlugin(app))

    # Run with signal handling
    loop = asyncio.new_event_loop()

    def signal_handler():
        logger.info("Received stop signal")
        for task in asyncio.all_tasks(loop):
            task.cancel()

    loop.add_signal_handler(signal.SIGINT, signal_handler)
    loop.add_signal_handler(signal.SIGTERM, signal_handler)

    try:
        loop.run_until_complete(app.run())
    except KeyboardInterrupt:
        loop.run_until_complete(app.shutdown())
    finally:
        app.robot.look_neutral()
        app.robot.disconnect()
        loop.close()


if __name__ == "__main__":
    main()

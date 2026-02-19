"""XiaozhiPlugin — conversation protocol, audio, MCP, and watchdog.

Moves all protocol connection, audio capture/send/playback, MCP tool
handling, timeout watchdog, and wake word logic from the old monolithic
ReachyXiaozhiBridge into a single plugin.
"""

import asyncio
import logging
import time
from typing import Optional

import numpy as np
import scipy.signal

from ..audio_bridge import AudioBridge
from ..mcp_server import McpServer
from ..plugin import Plugin
from ..wake_word_detector import WakeWordDetector
from ..xiaozhi_protocol import (
    XiaozhiProtocolClient,
    DeviceState,
    ListeningMode,
    AbortReason,
)

logger = logging.getLogger(__name__)


def create_protocol(config):
    """Create protocol client based on config."""
    if config.protocol == "mqtt" and config.mqtt.endpoint:
        try:
            from ..mqtt_protocol import MqttProtocolClient
            logger.info("Using MQTT+UDP protocol (primary)")
            return MqttProtocolClient(config.mqtt, config.audio)
        except ImportError as e:
            logger.warning(f"MQTT dependencies missing ({e}), falling back to WebSocket")

    logger.info("Using WebSocket protocol")
    return XiaozhiProtocolClient(config.server, config.audio)


class XiaozhiPlugin(Plugin):
    """Xiaozhi conversation protocol + audio pipeline plugin."""

    name = "xiaozhi"

    def __init__(self, app):
        super().__init__(app)
        config = app.config

        self._protocol = create_protocol(config)
        self._audio = AudioBridge(config.audio)
        self._mcp = McpServer()

        # Wake word detector (only when mode == "wake_word")
        self._wake_word: Optional[WakeWordDetector] = None
        if config.wake_word.mode == "wake_word":
            self._wake_word = WakeWordDetector(
                keyword=config.wake_word.keyword,
                model_dir=config.wake_word.model_dir,
                sample_rate=config.audio.input_sample_rate,
                sensitivity=config.wake_word.sensitivity,
            )
            self._wake_word.on_detected = self._on_wake_word_detected

        # In wake_word mode, audio is only forwarded after detection
        self._audio_forwarding = config.wake_word.mode != "wake_word"

        # Wire up protocol callbacks
        self._protocol.on_audio(self._on_server_audio)
        self._protocol.on_tts_start(self._on_tts_start)
        self._protocol.on_tts_stop(self._on_tts_stop)
        self._protocol.on_tts_sentence(self._on_tts_sentence)
        self._protocol.on_stt_text(self._on_stt_text)
        self._protocol.on_emotion(self._on_emotion)
        self._protocol.on_state_change(self._on_state_change)
        self._protocol.on_mcp(self._on_mcp_message)
        self._protocol.on_system_command(self._on_system_command)
        self._protocol.on_alert(self._on_alert)

        # MCP send callback
        self._mcp_send_queue: asyncio.Queue[str] = asyncio.Queue()
        self._mcp.set_send_callback(self._queue_mcp_response)

    def setup(self) -> bool:
        # Setup MCP tools
        self._mcp.add_reachy_mini_tools(self.app.robot, self._audio)
        return True

    async def start(self):
        config = self.app.config

        # Connect to xiaozhi server
        logger.info(f"Connecting to Xiaozhi server (protocol={config.protocol})...")
        if not await self._protocol.connect():
            logger.error("Failed to connect to Xiaozhi server")
            return

        # For MQTT protocol, open the audio channel (UDP) separately
        if hasattr(self._protocol, "open_audio_channel"):
            logger.info("Opening audio channel (UDP)...")
            if not await self._protocol.open_audio_channel():
                logger.error("Failed to open audio channel")
                await self._protocol.disconnect()
                return

        # Start audio bridge
        self._audio.start()

        # Tell server we're listening
        mode = self._get_listening_mode()
        await self._protocol.send_start_listening(mode)
        self._protocol.set_listening_mode(mode)

        # Start playback on the robot
        self.app.robot.start_playing()

        logger.info("Xiaozhi plugin running - speak to interact!")

        try:
            await asyncio.gather(
                self._protocol.receive_loop(),
                self._audio_capture_loop(),
                self._audio_send_loop(),
                self._playback_loop(),
                self._mcp_send_loop(),
                self._timeout_watchdog_loop(),
            )
        except asyncio.CancelledError:
            logger.info("Xiaozhi plugin tasks cancelled")
        finally:
            await self._cleanup()

    async def stop(self):
        self._running = False

    async def _cleanup(self):
        """Clean up resources."""
        self._audio.stop()
        if self._wake_word:
            self._wake_word.stop()
        self.app.robot.stop_recording()
        self.app.robot.stop_playing()
        await self._protocol.disconnect()

    # -- Protocol callbacks --

    def _on_server_audio(self, opus_data: bytes):
        self._audio.on_server_audio(opus_data)

    def _on_tts_start(self):
        logger.info("TTS started - begin playback")
        self.app.is_speaking = True
        self.app.robot.start_playing()

    def _on_tts_stop(self):
        logger.info("TTS stopped")
        self.app.is_speaking = False
        if self._wake_word:
            self._audio_forwarding = False
        asyncio.get_event_loop().call_soon(self._flush_playback)

    def _on_tts_sentence(self, text: str):
        logger.info(f"Speaking: {text}")

    def _on_stt_text(self, text: str):
        logger.info(f"User said: {text}")

    def _on_emotion(self, emotion: str):
        if self.app.config.motion.enable_emotions:
            self.app.emotions.queue_emotion(emotion)

    def _on_state_change(self, state: DeviceState):
        logger.debug(f"Device state: {state.value}")

    def _on_mcp_message(self, payload: dict):
        self._mcp.parse_message(payload)

    def _on_system_command(self, command: str):
        if command == "reboot":
            logger.warning("Server requested reboot - ignoring (not an embedded device)")
        else:
            logger.warning(f"Unknown system command: {command}")

    def _on_alert(self, status: str, message: str, emotion: str):
        logger.info(f"ALERT [{status}]: {message}")
        if emotion and self.app.config.motion.enable_emotions:
            self.app.emotions.queue_emotion(emotion)

    def _on_wake_word_detected(self, keyword: str):
        logger.info(f"Wake word detected: '{keyword}'")
        self._audio_forwarding = True
        loop = asyncio.get_event_loop()
        if self.app.is_speaking:
            loop.call_soon_threadsafe(
                asyncio.ensure_future,
                self._protocol.send_abort_speaking(AbortReason.WAKE_WORD_DETECTED),
            )
        loop.call_soon_threadsafe(
            asyncio.ensure_future,
            self._protocol.send_wake_word_detected(keyword),
        )

    def _queue_mcp_response(self, payload: str):
        try:
            self._mcp_send_queue.put_nowait(payload)
        except asyncio.QueueFull:
            logger.warning("MCP send queue full, dropping response")

    def _flush_playback(self):
        remaining = self._audio.drain_playback()
        if len(remaining) > 0:
            self.app.robot.push_audio(remaining)
        time.sleep(0.3)
        self.app.robot.stop_playing()

    def _get_listening_mode(self) -> ListeningMode:
        mode = self.app.config.wake_word.mode
        if mode == "always_on":
            return ListeningMode.REALTIME
        return ListeningMode.AUTO_STOP

    # -- Async loops --

    async def _audio_capture_loop(self):
        """Capture mic audio and feed to audio bridge."""
        logger.info("Audio capture loop started")
        self.app.robot.start_recording()

        if self._wake_word:
            if not self._wake_word.start():
                logger.warning("Wake word detector failed to start, falling back to always_on")
                self._wake_word = None
                self._audio_forwarding = True

        config = self.app.config
        while self._running:
            sample = self.app.robot.get_audio_sample()
            if sample is not None:
                robot_rate = self.app.robot.get_audio_sample_rate()
                if robot_rate != config.audio.input_sample_rate:
                    sample = scipy.signal.resample(
                        sample,
                        int(len(sample) * config.audio.input_sample_rate / robot_rate),
                    )
                if self._wake_word and not self._audio_forwarding:
                    self._wake_word.feed_audio(sample)
                if self._audio_forwarding:
                    self._audio.feed_captured_audio(sample)
            else:
                await asyncio.sleep(0.02)

        if self._wake_word:
            self._wake_word.stop()
        self.app.robot.stop_recording()
        logger.info("Audio capture loop stopped")

    async def _audio_send_loop(self):
        """Send encoded OPUS frames to the server."""
        logger.info("Audio send loop started")
        while self._running:
            try:
                opus_data = await asyncio.wait_for(
                    self._audio.send_queue.get(), timeout=0.1
                )
                await self._protocol.send_audio(opus_data)
            except asyncio.TimeoutError:
                continue
            except Exception as e:
                logger.error(f"Send loop error: {e}")
                await asyncio.sleep(0.1)
        logger.info("Audio send loop stopped")

    async def _playback_loop(self):
        """Push decoded audio to the robot speaker."""
        logger.info("Playback loop started")
        config = self.app.config
        while self._running:
            samples = self._audio.get_playback_samples()
            if samples is not None:
                robot_out_rate = self.app.robot.get_output_sample_rate()
                if config.audio.output_sample_rate != robot_out_rate:
                    samples = scipy.signal.resample(
                        samples,
                        int(len(samples) * robot_out_rate / config.audio.output_sample_rate),
                    )
                self.app.robot.push_audio(samples)
            else:
                await asyncio.sleep(0.02)
        logger.info("Playback loop stopped")

    async def _mcp_send_loop(self):
        """Send queued MCP responses to the server."""
        logger.info("MCP send loop started")
        while self._running:
            try:
                payload = await asyncio.wait_for(
                    self._mcp_send_queue.get(), timeout=0.5
                )
                await self._protocol.send_mcp_message(payload)
            except asyncio.TimeoutError:
                continue
            except Exception as e:
                logger.error(f"MCP send error: {e}")
                await asyncio.sleep(0.1)
        logger.info("MCP send loop stopped")

    async def _timeout_watchdog_loop(self):
        """Monitor connection timeout and handle reconnection."""
        logger.info("Timeout watchdog started")
        while self._running:
            if self._protocol.is_connected and self._protocol.is_timeout():
                logger.warning("Connection timeout detected")
                await self._protocol.disconnect()
                logger.info("Attempting reconnection...")
                if await self._protocol.connect():
                    mode = self._get_listening_mode()
                    await self._protocol.send_start_listening(mode)
                    logger.info("Reconnected successfully")
                else:
                    logger.error("Reconnection failed, will retry in 5s")
                    await asyncio.sleep(5.0)
            await asyncio.sleep(5.0)
        logger.info("Timeout watchdog stopped")

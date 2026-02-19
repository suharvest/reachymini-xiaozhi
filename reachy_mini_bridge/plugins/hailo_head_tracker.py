"""Hailo 8 NPU accelerated face tracker using SCRFD model.

Ported from reachy_mini_conversation_app. Provides face detection
using the Hailo 8 NPU for hardware-accelerated inference.

Requirements:
- HailoRT >= 4.20.0
- hailo_platform Python package
- scrfd_10g.hef model file
"""

import logging
import os
import queue
import threading
from typing import Dict, List, Tuple

import cv2
import numpy as np
from numpy.typing import NDArray

try:
    from hailo_platform import HailoSchedulingAlgorithm, VDevice
    HAILO_AVAILABLE = True
except ImportError:
    HAILO_AVAILABLE = False

logger = logging.getLogger(__name__)


class HailoHeadTracker:
    """Hailo 8 NPU accelerated face tracker using SCRFD model."""

    DEFAULT_HEF_PATH = os.path.expanduser("~/hailo_models/scrfd_10g.hef")
    INPUT_SIZE = (640, 640)

    STRIDES = [8, 16, 32]

    OUTPUT_MAPPING = {
        8: {"cls": "scrfd_10g/conv41", "bbox": "scrfd_10g/conv42", "kps": "scrfd_10g/conv43"},
        16: {"cls": "scrfd_10g/conv49", "bbox": "scrfd_10g/conv50", "kps": "scrfd_10g/conv51"},
        32: {"cls": "scrfd_10g/conv56", "bbox": "scrfd_10g/conv57", "kps": "scrfd_10g/conv58"},
    }

    def __init__(
        self,
        hef_path: str | None = None,
        confidence_threshold: float = 0.5,
        nms_threshold: float = 0.4,
    ) -> None:
        if not HAILO_AVAILABLE:
            raise ImportError(
                "hailo_platform not installed. "
                "Install HailoRT and run: pip install hailo_platform"
            )

        self.hef_path = hef_path or self.DEFAULT_HEF_PATH
        self.confidence_threshold = confidence_threshold
        self.nms_threshold = nms_threshold

        if not os.path.exists(self.hef_path):
            raise FileNotFoundError(
                f"HEF model not found: {self.hef_path}\n"
                f"Please copy scrfd_10g.hef to ~/hailo_models/"
            )

        params = VDevice.create_params()
        params.scheduling_algorithm = HailoSchedulingAlgorithm.ROUND_ROBIN
        self.device = VDevice(params)

        self.infer_model = self.device.create_infer_model(self.hef_path)

        vstream_infos = self.infer_model.hef.get_output_vstream_infos()
        self.quant_infos: Dict[str, Tuple[float, float]] = {
            info.name: (info.quant_info.qp_scale, info.quant_info.qp_zp)
            for info in vstream_infos
        }

        input_shape = self.infer_model.input().shape
        self.model_h = int(input_shape[0])
        self.model_w = int(input_shape[1])

        self.input_queue: queue.Queue = queue.Queue(maxsize=5)
        self.output_queue: queue.Queue = queue.Queue(maxsize=5)

        self._running = True
        self.inference_thread = threading.Thread(target=self._inference_loop, daemon=True)
        self.inference_thread.start()

        self._generate_anchors()

        logger.info(f"Hailo SCRFD face detector loaded: {self.hef_path}")
        logger.info(f"Model input: {self.model_h}x{self.model_w}")

    def _generate_anchors(self) -> None:
        self.anchor_centers: Dict[int, NDArray] = {}
        for stride in self.STRIDES:
            fh = self.model_h // stride
            fw = self.model_w // stride
            x_centers = (np.arange(fw) + 0.5) * stride
            y_centers = (np.arange(fh) + 0.5) * stride
            xv, yv = np.meshgrid(x_centers, y_centers)
            centers = np.stack([xv, yv], axis=-1).reshape(-1, 2)
            self.anchor_centers[stride] = np.repeat(centers, 2, axis=0)

    def _inference_loop(self) -> None:
        def callback(completion_info: object) -> None:
            if hasattr(completion_info, "exception") and completion_info.exception:
                logger.error(f"Inference error: {completion_info.exception}")

        with self.infer_model.configure() as configured_model:
            while self._running:
                try:
                    batch_data = self.input_queue.get(timeout=0.5)
                    if batch_data is None:
                        break

                    orig_shape, preprocessed = batch_data

                    output_buffers = {
                        info.name: np.empty(info.shape, dtype=np.uint8)
                        for info in self.infer_model.outputs
                    }

                    bindings = configured_model.create_bindings(output_buffers=output_buffers)
                    bindings.input().set_buffer(preprocessed)

                    configured_model.wait_for_async_ready(timeout_ms=10000)
                    job = configured_model.run_async([bindings], callback)
                    job.wait(10000)

                    self.output_queue.put((orig_shape, output_buffers))

                except queue.Empty:
                    continue
                except Exception as e:
                    logger.error(f"Inference loop error: {e}")
                    self.output_queue.put((None, e))

    def get_head_position(
        self,
        img: NDArray[np.uint8],
    ) -> Tuple[NDArray[np.float32] | None, float | None]:
        """Get head position from image using Hailo NPU inference.

        Returns (eye_center, roll) where eye_center is in [-1, 1] coords,
        or (None, None) if no face detected.
        """
        try:
            orig_h, orig_w = img.shape[:2]
            preprocessed, scale, offset = self._preprocess_image(img)

            self.input_queue.put(((orig_h, orig_w, scale, offset), preprocessed))

            try:
                result = self.output_queue.get(timeout=5.0)
                orig_shape, raw_outputs = result

                if isinstance(raw_outputs, Exception):
                    raise raw_outputs

                orig_h, orig_w, scale, offset = orig_shape
                detections = self._parse_results(raw_outputs, (orig_h, orig_w), scale, offset)

                if not detections:
                    return None, None

                best = max(detections, key=lambda d: d["score"])

                bbox = best["bbox"]
                center_x = (bbox[0] + bbox[2]) / 2 / orig_w * 2 - 1
                center_y = (bbox[1] + bbox[3]) / 2 / orig_h * 2 - 1

                eye_center = np.array([center_x, center_y], dtype=np.float32)
                return eye_center, 0.0

            except queue.Empty:
                logger.warning("Inference timeout")
                return None, None

        except Exception as e:
            logger.error(f"Hailo inference error: {e}")
            return None, None

    def _preprocess_image(self, image: NDArray) -> Tuple[NDArray, float, Tuple[int, int]]:
        h, w = image.shape[:2]
        scale = min(self.model_w / w, self.model_h / h)
        new_w, new_h = int(w * scale), int(h * scale)

        resized = cv2.resize(image, (new_w, new_h))

        padded = np.zeros((self.model_h, self.model_w, 3), dtype=np.uint8)
        top = (self.model_h - new_h) // 2
        left = (self.model_w - new_w) // 2
        padded[top:top + new_h, left:left + new_w] = resized

        return padded, scale, (left, top)

    def _parse_results(
        self,
        raw_outputs: Dict[str, NDArray],
        original_shape: Tuple[int, int],
        scale: float,
        offset: Tuple[int, int],
    ) -> List[Dict]:
        all_proposals = []

        for stride in self.STRIDES:
            mapping = self.OUTPUT_MAPPING[stride]

            scores_raw = raw_outputs.get(mapping["cls"])
            bbox_raw = raw_outputs.get(mapping["bbox"])

            if scores_raw is None or bbox_raw is None:
                continue

            score_scale, score_zp = self.quant_infos[mapping["cls"]]
            bbox_scale, bbox_zp = self.quant_infos[mapping["bbox"]]

            scores = (scores_raw.astype(np.float32) - score_zp) * score_scale
            bbox_deltas = (bbox_raw.astype(np.float32) - bbox_zp) * bbox_scale

            scores = scores.reshape(-1)
            bbox_deltas = bbox_deltas.reshape(-1, 4)

            keep_idx = np.where(scores >= self.confidence_threshold)[0]
            if keep_idx.shape[0] == 0:
                continue

            scores = scores[keep_idx]
            bbox_deltas = bbox_deltas[keep_idx]
            anchors = self.anchor_centers[stride][keep_idx]

            anchor_cx = anchors[:, 0]
            anchor_cy = anchors[:, 1]

            x1 = anchor_cx - bbox_deltas[:, 0] * stride
            y1 = anchor_cy - bbox_deltas[:, 1] * stride
            x2 = anchor_cx + bbox_deltas[:, 2] * stride
            y2 = anchor_cy + bbox_deltas[:, 3] * stride

            boxes = np.stack([x1, y1, x2, y2], axis=-1)
            proposals = np.concatenate([boxes, scores.reshape(-1, 1)], axis=1)
            all_proposals.append(proposals)

        if not all_proposals:
            return []

        all_proposals = np.concatenate(all_proposals, axis=0)
        boxes_nms = all_proposals[:, :4]
        scores_nms = all_proposals[:, 4]

        keep = self._nms(boxes_nms, scores_nms, self.nms_threshold)
        final_proposals = all_proposals[keep]

        h_orig, w_orig = original_shape
        offset_x, offset_y = offset

        detections = []
        for prop in final_proposals:
            x1 = max(0, min(w_orig, (prop[0] - offset_x) / scale))
            y1 = max(0, min(h_orig, (prop[1] - offset_y) / scale))
            x2 = max(0, min(w_orig, (prop[2] - offset_x) / scale))
            y2 = max(0, min(h_orig, (prop[3] - offset_y) / scale))

            area = (x2 - x1) * (y2 - y1)
            confidence = float(prop[4])
            combined_score = confidence * 0.7 + min(area / (w_orig * h_orig), 1.0) * 0.3

            detections.append({
                "bbox": [x1, y1, x2, y2],
                "confidence": confidence,
                "score": combined_score,
            })

        return detections

    def _nms(self, boxes: NDArray, scores: NDArray, threshold: float) -> List[int]:
        if boxes.shape[0] == 0:
            return []

        idxs = scores.argsort()[::-1]
        x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        area = (x2 - x1) * (y2 - y1)

        keep = []
        while idxs.size > 0:
            i = idxs[0]
            keep.append(int(i))

            xx1 = np.maximum(x1[i], x1[idxs[1:]])
            yy1 = np.maximum(y1[i], y1[idxs[1:]])
            xx2 = np.minimum(x2[i], x2[idxs[1:]])
            yy2 = np.minimum(y2[i], y2[idxs[1:]])

            w = np.maximum(0.0, xx2 - xx1)
            h = np.maximum(0.0, yy2 - yy1)

            intersection = w * h
            union = area[i] + area[idxs[1:]] - intersection
            iou = intersection / union

            remaining = np.where(iou <= threshold)[0]
            idxs = idxs[remaining + 1]

        return keep

    def close(self) -> None:
        self._running = False
        try:
            self.input_queue.put(None, timeout=1)
        except queue.Full:
            pass

        if hasattr(self, "inference_thread") and self.inference_thread.is_alive():
            self.inference_thread.join(timeout=2)

        if hasattr(self, "device") and self.device is not None:
            try:
                self.device.release()
                self.device = None
            except Exception as e:
                logger.warning(f"Error releasing Hailo device: {e}")

    def __del__(self) -> None:
        self.close()


def is_hailo_available() -> bool:
    """Check if Hailo NPU is available and properly configured."""
    if not HAILO_AVAILABLE:
        return False
    try:
        params = VDevice.create_params()
        device = VDevice(params)
        device.release()
        return True
    except Exception:
        return False

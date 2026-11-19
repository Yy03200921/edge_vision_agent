"""Minimal TensorRT 8.x runtime for YOLO11 detection engines on JetPack 5."""

from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

def letterbox(image: np.ndarray, size: int, color: Tuple[int, int, int] = (114, 114, 114)):
    height, width = image.shape[:2]
    ratio = min(float(size) / height, float(size) / width)
    resized_width = int(round(width * ratio))
    resized_height = int(round(height * ratio))
    resized = cv2.resize(image, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)

    pad_width = size - resized_width
    pad_height = size - resized_height
    left = pad_width // 2
    right = pad_width - left
    top = pad_height // 2
    bottom = pad_height - top
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return padded, ratio, (left, top)


def preprocess(image: np.ndarray, size: int) -> Tuple[np.ndarray, float, Tuple[int, int]]:
    padded, ratio, pad = letterbox(image, size)
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    tensor = rgb.transpose(2, 0, 1)[None]
    tensor = np.ascontiguousarray(tensor, dtype=np.float32) / 255.0
    return tensor, ratio, pad


def xywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    output = np.empty_like(boxes, dtype=np.float32)
    output[:, 0] = boxes[:, 0] - boxes[:, 2] / 2.0
    output[:, 1] = boxes[:, 1] - boxes[:, 3] / 2.0
    output[:, 2] = boxes[:, 0] + boxes[:, 2] / 2.0
    output[:, 3] = boxes[:, 1] + boxes[:, 3] / 2.0
    return output


def box_iou_one_to_many(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    intersection = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_box = np.maximum(0.0, box[2] - box[0]) * np.maximum(0.0, box[3] - box[1])
    area_boxes = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
    union = area_box + area_boxes - intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)


def class_aware_nms(
    boxes: np.ndarray, scores: np.ndarray, class_ids: np.ndarray, threshold: float
) -> List[int]:
    kept: List[int] = []
    for class_id in np.unique(class_ids):
        indices = np.where(class_ids == class_id)[0]
        order = indices[np.argsort(scores[indices])[::-1]]
        while order.size:
            current = int(order[0])
            kept.append(current)
            if order.size == 1:
                break
            remaining = order[1:]
            ious = box_iou_one_to_many(boxes[current], boxes[remaining])
            order = remaining[ious <= threshold]
    return sorted(kept, key=lambda index: float(scores[index]), reverse=True)


def scale_boxes(
    boxes: np.ndarray,
    ratio: float,
    pad: Tuple[int, int],
    original_shape: Tuple[int, int],
) -> np.ndarray:
    boxes = boxes.copy().astype(np.float32)
    boxes[:, [0, 2]] -= float(pad[0])
    boxes[:, [1, 3]] -= float(pad[1])
    boxes /= ratio
    height, width = original_shape
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, width - 1)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, height - 1)
    return boxes


def orient_yolo_output(output: np.ndarray, num_classes: Optional[int] = None) -> np.ndarray:
    prediction = np.asarray(output)
    while prediction.ndim > 2 and prediction.shape[0] == 1:
        prediction = prediction[0]
    if prediction.ndim != 2:
        raise ValueError("Expected a 2D YOLO output after squeeze, got %s" % (prediction.shape,))

    expected_features = 4 + num_classes if num_classes is not None else None
    if expected_features is not None:
        if prediction.shape[0] == expected_features and prediction.shape[1] != expected_features:
            prediction = prediction.T
        elif prediction.shape[1] != expected_features and prediction.shape[0] < prediction.shape[1]:
            prediction = prediction.T
    elif prediction.shape[1] < 5 and prediction.shape[0] >= 5:
        prediction = prediction.T
    elif prediction.shape[0] < prediction.shape[1] and prediction.shape[0] <= 512:
        prediction = prediction.T
    return prediction


def select_detection_output(outputs: Sequence[np.ndarray], num_classes: Optional[int] = None) -> np.ndarray:
    candidates = []
    expected_features = 4 + num_classes if num_classes is not None else None
    for output in outputs:
        try:
            prediction = orient_yolo_output(output, num_classes)
        except ValueError:
            continue
        features = prediction.shape[1]
        if expected_features is not None and features not in (expected_features, 6):
            continue
        if expected_features is None and features < 5:
            continue
        exact_match = int(expected_features is not None and features == expected_features)
        candidates.append((exact_match, prediction.shape[0], output))

    if not candidates:
        shapes = [tuple(value.shape) for value in outputs]
        raise ValueError("No supported YOLO detection output found. Engine outputs: %s" % shapes)
    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return candidates[0][2]


def decode_yolo_output(
    output: np.ndarray,
    confidence_threshold: float,
    iou_threshold: float,
    ratio: float,
    pad: Tuple[int, int],
    original_shape: Tuple[int, int],
    num_classes: Optional[int] = None,
    integrated_nms: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    prediction = orient_yolo_output(output, num_classes)

    # Support an engine exported with integrated NMS: [N, 6] = xyxy, score, class.
    # This must be explicit because a raw two-class detector also has six features.
    if integrated_nms:
        if prediction.shape[1] != 6:
            raise ValueError("Integrated-NMS output must have shape [N, 6], got %s" % (prediction.shape,))
        boxes = prediction[:, :4].astype(np.float32)
        scores = prediction[:, 4].astype(np.float32)
        class_ids = prediction[:, 5].astype(np.int32)
        mask = scores >= confidence_threshold
        boxes, scores, class_ids = boxes[mask], scores[mask], class_ids[mask]
    else:
        if prediction.shape[1] < 5:
            raise ValueError("Unsupported YOLO output shape: %s" % (prediction.shape,))
        boxes = xywh_to_xyxy(prediction[:, :4])
        class_scores = prediction[:, 4:]
        if num_classes is not None and class_scores.shape[1] != num_classes:
            raise ValueError(
                "Expected %d class scores, got output shape %s"
                % (num_classes, prediction.shape)
            )
        class_ids = np.argmax(class_scores, axis=1).astype(np.int32)
        scores = class_scores[np.arange(class_scores.shape[0]), class_ids].astype(np.float32)
        mask = scores >= confidence_threshold
        boxes, scores, class_ids = boxes[mask], scores[mask], class_ids[mask]

    if not boxes.size:
        return (
            np.empty((0, 4), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
            np.empty((0,), dtype=np.int32),
        )

    keep = class_aware_nms(boxes, scores, class_ids, iou_threshold)
    boxes = scale_boxes(boxes[keep], ratio, pad, original_shape)
    return boxes, scores[keep], class_ids[keep]


class TensorRTRunner:
    def __init__(self, engine_path: Path, device_index: int = 0) -> None:
        try:
            import pycuda.driver as cuda
            import tensorrt as trt
        except ImportError as exc:
            raise RuntimeError("TensorRT and pycuda are required on Jetson") from exc

        major_version = int(str(trt.__version__).split(".")[0])
        if major_version >= 10:
            raise RuntimeError("This runtime targets JetPack 5 / TensorRT 8.x, got TensorRT %s" % trt.__version__)

        self.cuda = cuda
        self.trt = trt
        self.cuda_context = None
        self.engine = None
        self.host_buffers: Dict[int, np.ndarray] = {}
        self.device_buffers: Dict[int, Any] = {}
        self.bindings: List[int] = []
        self.allocated_input_shape: Optional[Tuple[int, ...]] = None
        try:
            cuda.init()
            self.cuda_context = cuda.Device(device_index).make_context()
            self.stream = cuda.Stream()
            self.logger = trt.Logger(trt.Logger.WARNING)
            self.runtime = trt.Runtime(self.logger)
            self.engine = self.runtime.deserialize_cuda_engine(engine_path.read_bytes())
            if self.engine is None:
                raise RuntimeError("Failed to deserialize engine: %s" % engine_path)
            self.context = self.engine.create_execution_context()
            if self.context is None:
                raise RuntimeError("Failed to create TensorRT execution context")
            self.input_indices = [
                index for index in range(self.engine.num_bindings) if self.engine.binding_is_input(index)
            ]
            self.output_indices = [
                index for index in range(self.engine.num_bindings) if not self.engine.binding_is_input(index)
            ]
            if len(self.input_indices) != 1:
                raise RuntimeError("Expected one input binding, got %d" % len(self.input_indices))
            if not self.output_indices:
                raise RuntimeError("TensorRT engine has no output bindings")
            self.bindings = [0] * self.engine.num_bindings
        except Exception:
            self.close()
            raise

    def input_shape(self) -> Tuple[int, ...]:
        return tuple(int(value) for value in self.engine.get_binding_shape(self.input_indices[0]))

    def _release_buffers(self) -> None:
        for allocation in self.device_buffers.values():
            allocation.free()
        self.host_buffers.clear()
        self.device_buffers.clear()
        self.bindings = [0] * self.engine.num_bindings if self.engine is not None else []

    def _allocate(self, input_shape: Tuple[int, ...]) -> None:
        if self.allocated_input_shape == input_shape:
            return
        self._release_buffers()
        input_index = self.input_indices[0]
        engine_input_shape = tuple(int(value) for value in self.engine.get_binding_shape(input_index))
        if any(value < 0 for value in engine_input_shape):
            if not self.context.set_binding_shape(input_index, input_shape):
                raise RuntimeError("TensorRT rejected input shape %s" % (input_shape,))
        elif engine_input_shape != input_shape:
            raise ValueError(
                "Engine expects input %s, but preprocessing produced %s"
                % (engine_input_shape, input_shape)
            )

        for index in range(self.engine.num_bindings):
            shape = tuple(int(value) for value in self.context.get_binding_shape(index))
            if any(value < 0 for value in shape):
                raise RuntimeError("Unresolved binding shape for %s: %s" % (self.engine.get_binding_name(index), shape))
            dtype = self.trt.nptype(self.engine.get_binding_dtype(index))
            host = self.cuda.pagelocked_empty(self.trt.volume(shape), dtype)
            device = self.cuda.mem_alloc(host.nbytes)
            self.host_buffers[index] = host
            self.device_buffers[index] = device
            self.bindings[index] = int(device)
        self.allocated_input_shape = input_shape

    def infer(self, tensor: np.ndarray) -> List[np.ndarray]:
        input_index = self.input_indices[0]
        self._allocate(tuple(int(value) for value in tensor.shape))
        expected_dtype = self.host_buffers[input_index].dtype
        flat_input = np.ascontiguousarray(tensor, dtype=expected_dtype).ravel()
        if flat_input.size != self.host_buffers[input_index].size:
            raise ValueError("Input size mismatch")
        np.copyto(self.host_buffers[input_index], flat_input)
        self.cuda.memcpy_htod_async(self.device_buffers[input_index], self.host_buffers[input_index], self.stream)

        if not self.context.execute_async_v2(bindings=self.bindings, stream_handle=self.stream.handle):
            raise RuntimeError("TensorRT execution failed")

        outputs = []
        for index in self.output_indices:
            self.cuda.memcpy_dtoh_async(self.host_buffers[index], self.device_buffers[index], self.stream)
        self.stream.synchronize()
        for index in self.output_indices:
            shape = tuple(int(value) for value in self.context.get_binding_shape(index))
            outputs.append(np.array(self.host_buffers[index]).reshape(shape))
        return outputs

    def close(self) -> None:
        if getattr(self, "cuda_context", None) is None:
            return
        try:
            if getattr(self, "stream", None) is not None:
                self.stream.synchronize()
            self._release_buffers()
            self.allocated_input_shape = None
            self.context = None
            self.engine = None
            self.runtime = None
            self.logger = None
            self.stream = None
            gc.collect()
        finally:
            self.cuda_context.pop()
            self.cuda_context.detach()
            self.cuda_context = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


class YoloTensorRT:
    def __init__(self, engine_path: str, metadata: Optional[str] = None, device_index: int = 0) -> None:
        self.engine_path = Path(engine_path).expanduser().resolve()
        if not self.engine_path.is_file():
            raise FileNotFoundError("Engine not found: %s" % self.engine_path)
        meta_path = (
            Path(metadata).expanduser().resolve()
            if metadata
            else self.engine_path.with_suffix(self.engine_path.suffix + ".json")
        )
        self.metadata = (
            json.loads(meta_path.read_text(encoding="utf-8"))
            if meta_path.is_file()
            else {}
        )
        self.names = {int(key): str(value) for key, value in self.metadata.get("names", {}).items()}
        self.imgsz = int(self.metadata.get("imgsz", 640))
        self.integrated_nms = bool(self.metadata.get("nms", False))
        self.runner = TensorRTRunner(self.engine_path, device_index=device_index)

    def infer(
        self, frame: np.ndarray, confidence: float = 0.45, iou: float = 0.45
    ) -> List[Dict[str, Any]]:
        tensor, ratio, pad = preprocess(frame, self.imgsz)
        outputs = self.runner.infer(tensor)
        if not outputs:
            raise RuntimeError("TensorRT engine returned no outputs")
        num_classes = len(self.names) if self.names else None
        output = select_detection_output(outputs, num_classes)
        boxes, scores, class_ids = decode_yolo_output(
            output, confidence, iou, ratio, pad, frame.shape[:2], num_classes, self.integrated_nms
        )
        detections = []
        for box, score, class_id in zip(boxes, scores, class_ids):
            detections.append(
                {
                    "class_id": int(class_id),
                    "class_name": self.names.get(int(class_id), str(int(class_id))),
                    "confidence": float(score),
                    "bbox": [float(value) for value in box],
                }
            )
        return detections

    def close(self) -> None:
        self.runner.close()


def draw_detections(frame: np.ndarray, detections: Sequence[Dict[str, Any]]) -> np.ndarray:
    output = frame.copy()
    for item in detections:
        x1, y1, x2, y2 = [int(round(value)) for value in item["bbox"]]
        label = "%s %.2f" % (item["class_name"], item["confidence"])
        cv2.rectangle(output, (x1, y1), (x2, y2), (0, 200, 255), 2)
        cv2.putText(
            output, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2
        )
    return output


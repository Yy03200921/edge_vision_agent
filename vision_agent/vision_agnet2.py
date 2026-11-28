import base64
import json
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from enum import Enum
from pathlib import Path

import cv2
from ultralytics import YOLO


ENGINE_PATH = "/home/ubuntu/yolo_deploy/models/best.engine"
TRACKER_CONFIG = "bytetrack.yaml"

CAMERA_INDEX = 0
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
CAMERA_FPS = 30
CAMERA_WARMUP_FRAMES = 30
TRACK_OUTPUT_HZ = 5.0

GIMBAL_ENABLED = True
GIMBAL_PORT = "/dev/ttyUSB0"
GIMBAL_BAUD = 115200
GIMBAL_SEND_HZ = 20.0
GIMBAL_FILTER_ALPHA = 0.85
GIMBAL_INVERT_X = False
GIMBAL_INVERT_Y = False
GIMBAL_MAX_PIXEL_ERROR = 2000.0
GIMBAL_STOP_FRAMES = 3
GIMBAL_STOP_INTERVAL_SECONDS = 0.03
GIMBAL_MAX_FRAME_BYTES = 30

CONFIDENCE = 0.25
IOU = 0.45
CANDIDATE_STABLE_FRAMES = 5
TRACK_MISSING_FRAMES = 10
LOST_REACQUIRE_SECONDS = 2.0
REJECT_COOLDOWN_SECONDS = 20.0
ROI_PADDING = 0.12
VLM_MATCH_CONFIDENCE = 0.60

OLLAMA_CHAT_URL = "http://127.0.0.1:11434/api/chat"
VLM_MODEL = "qwen3-vl:2b-instruct"
LLM_MODEL = "deepseek-r1"

OUTPUT_DIR = Path("/home/ubuntu/yolo_deploy/evidence")

# 只负责把自然语言映射到自定义YOLO类别，不参与目标属性判断。
CLASS_ALIASES = {
    "person": ["人", "人物", "行人"],
    "Goodman": ["人物立牌", "立牌", "卡通人物", "人物牌"],
    "Trash_can_recyclable_open": ["蓝色垃圾桶", "可回收垃圾桶", "垃圾桶", "可回收桶"],
}


class AgentState(Enum):
    PLAN = "PLAN"
    SEARCH = "SEARCH"
    VERIFY = "VERIFY"
    TRACK = "TRACK"
    LOST = "LOST"
    ERROR = "ERROR"


class GimbalOutput:
    """Send the pixel error format used by the existing STM32 project."""

    def __init__(self, enabled, port, baud):
        self.enabled = bool(enabled)
        self.port_name = port
        self.baud = int(baud)
        self.serial_port = None
        self.last_send_time = 0.0
        self.filtered_pixel_x = 0.0
        self.filtered_pixel_y = 0.0
        self.error_x = 0.0
        self.error_y = 0.0
        self.pixel_error_x = 0.0
        self.pixel_error_y = 0.0
        self.mode = "STOP"

        if not self.enabled:
            print("Gimbal: disabled")
            return

        try:
            import serial
        except ImportError as exc:
            raise RuntimeError(
                "pyserial is required: python -m pip install pyserial"
            ) from exc

        try:
            self.serial_port = serial.Serial(
                port=self.port_name,
                baudrate=self.baud,
                bytesize=serial.EIGHTBITS,
                parity=serial.PARITY_NONE,
                stopbits=serial.STOPBITS_ONE,
                timeout=0.0,
                write_timeout=0.1,
            )
        except (OSError, serial.SerialException) as exc:
            raise RuntimeError(
                "Unable to open gimbal serial port %s: %s"
                % (self.port_name, exc)
            ) from exc

        print("Gimbal: connected %s @ %d" % (self.port_name, self.baud))
        self.stop(force=True)

    def _filter_pixel_error(self, pixel_x, pixel_y):
        alpha = GIMBAL_FILTER_ALPHA
        self.filtered_pixel_x = (
            alpha * self.filtered_pixel_x + (1.0 - alpha) * float(pixel_x)
        )
        self.filtered_pixel_y = (
            alpha * self.filtered_pixel_y + (1.0 - alpha) * float(pixel_y)
        )
        return self.filtered_pixel_x, self.filtered_pixel_y

    def _send_pixel_error(self, pixel_x, pixel_y, force=False):
        if self.serial_port is None:
            return False

        now = time.monotonic()
        period = 1.0 / GIMBAL_SEND_HZ
        if not force and now - self.last_send_time < period:
            return False

        pixel_x = max(
            -GIMBAL_MAX_PIXEL_ERROR,
            min(GIMBAL_MAX_PIXEL_ERROR, float(pixel_x)),
        )
        pixel_y = max(
            -GIMBAL_MAX_PIXEL_ERROR,
            min(GIMBAL_MAX_PIXEL_ERROR, float(pixel_y)),
        )
        encoded = build_gimbal_frame(pixel_x, pixel_y)

        try:
            written = self.serial_port.write(encoded)
        except Exception as exc:
            raise RuntimeError("Gimbal serial write failed: %s" % exc) from exc
        if written != len(encoded):
            raise RuntimeError(
                "Incomplete gimbal serial write: %d/%d" % (written, len(encoded))
            )

        self.last_send_time = now
        return True

    def request_search(self):
        self.mode = "SEARCH"
        self.error_x = 0.0
        self.error_y = 0.0
        self.pixel_error_x = 0.0
        self.pixel_error_y = 0.0
        self.filtered_pixel_x = 0.0
        self.filtered_pixel_y = 0.0
        self._send_pixel_error(0.0, 0.0)

    def update_tracking(self, error_x, error_y, pixel_x, pixel_y):
        self.error_x = max(-1.0, min(1.0, float(error_x)))
        self.error_y = max(-1.0, min(1.0, float(error_y)))
        if GIMBAL_INVERT_X:
            pixel_x = -pixel_x
        if GIMBAL_INVERT_Y:
            pixel_y = -pixel_y
        filtered_x, filtered_y = self._filter_pixel_error(pixel_x, pixel_y)
        self.pixel_error_x = filtered_x
        self.pixel_error_y = filtered_y
        self.mode = "TRACK"
        self._send_pixel_error(filtered_x, filtered_y)

    def stop(self, force=False):
        self.error_x = 0.0
        self.error_y = 0.0
        self.pixel_error_x = 0.0
        self.pixel_error_y = 0.0
        self.filtered_pixel_x = 0.0
        self.filtered_pixel_y = 0.0
        self.mode = "STOP"
        self._send_pixel_error(0.0, 0.0, force=force)

    def close(self):
        try:
            for _ in range(GIMBAL_STOP_FRAMES):
                self.stop(force=True)
                time.sleep(GIMBAL_STOP_INTERVAL_SECONDS)
        except RuntimeError as exc:
            print("WARNING: failed to send final gimbal stop: %s" % exc)
        finally:
            if self.serial_port is not None:
                try:
                    self.serial_port.close()
                except Exception as exc:
                    print("WARNING: failed to close gimbal serial port: %s" % exc)
                self.serial_port = None


def open_camera():
    camera = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_V4L2)
    if not camera.isOpened():
        raise RuntimeError("Unable to open camera: /dev/video%d" % CAMERA_INDEX)

    camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    camera.set(cv2.CAP_PROP_FPS, CAMERA_FPS)
    camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if hasattr(cv2, "CAP_PROP_AUTOFOCUS"):
        camera.set(cv2.CAP_PROP_AUTOFOCUS, 1)

    fourcc_value = int(camera.get(cv2.CAP_PROP_FOURCC))
    fourcc = "".join(chr((fourcc_value >> (8 * index)) & 0xFF) for index in range(4))
    print(
        "Camera: %dx%d @ %.1f FPS, format=%s"
        % (
            int(camera.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(camera.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            camera.get(cv2.CAP_PROP_FPS),
            fourcc,
        )
    )
    return camera


def warmup_camera(camera):
    frame = None
    for _ in range(CAMERA_WARMUP_FRAMES):
        ok, frame = camera.read()
        if not ok or frame is None:
            raise RuntimeError("Unable to read camera frame")
    return frame


def encode_jpeg_base64(frame):
    ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise RuntimeError("Failed to encode image")
    return base64.b64encode(encoded.tobytes()).decode("ascii")


def normalize_class_names(names):
    if isinstance(names, dict):
        items = sorted(names.items(), key=lambda item: int(item[0]))
        return [str(value) for _, value in items]
    return [str(value) for value in names]


def class_name_at(names, class_id):
    if isinstance(names, dict):
        if class_id in names:
            return str(names[class_id])
        return str(names[str(class_id)])
    return str(names[class_id])


def parse_bool(value, default=False):
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in ("true", "1", "yes", "y"):
            return True
        if normalized in ("false", "0", "no", "n", ""):
            return False
    return default


def parse_confidence(value):
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return 0.0


def build_gimbal_frame(pixel_x, pixel_y):
    frame = "%.2f,%.2f\n" % (float(pixel_x), float(pixel_y))
    encoded = frame.encode("ascii")
    if len(encoded) > GIMBAL_MAX_FRAME_BYTES:
        raise ValueError("Gimbal frame exceeds STM32 receive buffer")
    return encoded


def run_detector(model, frame):
    result = model.predict(
        source=frame,
        imgsz=640,
        conf=CONFIDENCE,
        iou=IOU,
        verbose=False,
    )[0]
    return result.names


def run_tracker(model, frame):
    result = model.track(
        source=frame,
        persist=True,
        tracker=TRACKER_CONFIG,
        imgsz=640,
        conf=CONFIDENCE,
        iou=IOU,
        verbose=False,
    )[0]

    detections = []
    boxes = result.boxes
    if boxes is not None and len(boxes) > 0:
        xyxy_values = boxes.xyxy.cpu().tolist()
        score_values = boxes.conf.cpu().tolist()
        class_values = boxes.cls.int().cpu().tolist()
        if boxes.id is None:
            track_values = [None] * len(xyxy_values)
        else:
            track_values = boxes.id.int().cpu().tolist()

        for bbox, score, class_id, track_id in zip(
            xyxy_values, score_values, class_values, track_values
        ):
            detections.append(
                {
                    "track_id": int(track_id) if track_id is not None else None,
                    "class_id": int(class_id),
                    "class_name": class_name_at(result.names, int(class_id)),
                    "confidence": float(score),
                    "bbox": [float(value) for value in bbox],
                }
            )

    return detections, result.plot(), result.speed


def ollama_chat(model, messages, timeout, num_predict, json_mode=False, keep_alive="5m"):
    limits = (num_predict, max(1024, num_predict * 2))

    for attempt, predict_limit in enumerate(limits):
        body = {
            "model": model,
            "stream": False,
            "think": False,
            "keep_alive": keep_alive,
            "options": {
                "temperature": 0.1,
                "top_p": 0.9,
                "repeat_penalty": 1.1,
                "num_ctx": 4096,
                "num_predict": predict_limit,
            },
            "messages": messages,
        }
        if json_mode:
            body["format"] = "json"

        request = urllib.request.Request(
            OLLAMA_CHAT_URL,
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                result = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError("Ollama HTTP %d: %s" % (exc.code, detail)) from exc
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise RuntimeError("Ollama request failed: %s" % exc) from exc

        message = result.get("message", {})
        content = message.get("content", "").strip()
        done_reason = result.get("done_reason", "unknown")
        if content and done_reason != "length":
            return content

        diagnostic = (
            "model=%s, done_reason=%s, eval_count=%s, thinking_chars=%d, "
            "content_chars=%d, num_predict=%d"
            % (
                model,
                done_reason,
                result.get("eval_count", "unknown"),
                len(message.get("thinking", "")),
                len(content),
                predict_limit,
            )
        )
        if attempt == 0:
            print("Ollama response incomplete; retrying: %s" % diagnostic)
            continue
        if content:
            print("WARNING: Ollama response reached length limit: %s" % diagnostic)
            return content
        raise RuntimeError("Ollama returned empty content after retry: %s" % diagnostic)

    raise RuntimeError("Ollama request failed without a response")


def local_plan(command, class_names):
    command_lower = command.lower()
    matches = []
    for class_name in class_names:
        candidates = [class_name] + CLASS_ALIASES.get(class_name, [])
        for candidate in candidates:
            if candidate.lower() in command_lower:
                matches.append((len(candidate), class_name, candidate))

    if matches:
        _, class_name, matched_alias = max(matches, key=lambda item: item[0])
        return {
            "action": "search_and_track",
            "candidate_class": class_name,
            "target_description": command,
            "visual_criteria": command,
            "needs_vlm": True,
            "supported": True,
            "reason": "local alias match: %s" % matched_alias,
        }

    return {
        "action": "unsupported",
        "candidate_class": None,
        "target_description": command,
        "visual_criteria": command,
        "needs_vlm": True,
        "supported": False,
        "reason": "当前YOLO模型没有与该目标对应的检测类别",
    }


def plan_task(command, names):
    class_names = normalize_class_names(names)
    local_result = local_plan(command, class_names)
    if local_result["supported"]:
        print("Planner: local rule matched; skipping %s" % LLM_MODEL)
        return local_result

    alias_catalog = {
        class_name: CLASS_ALIASES[class_name]
        for class_name in class_names
        if class_name in CLASS_ALIASES
    }
    prompt = (
        "你是主动视觉系统的任务规划器，只负责生成计划，不回答视觉结果。"
        "系统先用YOLO检测基础类别，再用VLM判断颜色、衣着、状态等属性。"
        "candidate_class必须严格选自YOLO类别；如果没有可作为候选的基础类别，"
        "supported必须为false。只输出JSON："
        '{"action":"search_and_track或unsupported",'
        '"candidate_class":"类别或null",'
        '"target_description":"目标中文描述",'
        '"visual_criteria":"交给VLM的属性判断条件",'
        '"needs_vlm":true,"supported":true,"reason":"简短原因"}'
        "\n用户命令：%s\nYOLO类别：%s\n类别别名：%s"
        % (
            command,
            json.dumps(class_names, ensure_ascii=False),
            json.dumps(alias_catalog, ensure_ascii=False),
        )
    )

    try:
        content = ollama_chat(
            LLM_MODEL,
            [{"role": "user", "content": prompt}],
            timeout=240,
            num_predict=768,
            json_mode=True,
            keep_alive=0,
        )
        plan = json.loads(content)
    except (RuntimeError, json.JSONDecodeError, TypeError) as exc:
        print("LLM planning failed, using local fallback: %s" % exc)
        return local_plan(command, class_names)

    candidate_class = plan.get("candidate_class")
    if candidate_class not in class_names:
        if local_result["supported"]:
            print("Planner returned an invalid class; using validated local class")
            return local_result
        return {
            "action": "unsupported",
            "candidate_class": None,
            "target_description": str(plan.get("target_description", command)),
            "visual_criteria": str(plan.get("visual_criteria", command)),
            "needs_vlm": True,
            "supported": False,
            "reason": "规划结果没有匹配到当前YOLO类别",
        }

    return {
        "action": "search_and_track",
        "candidate_class": str(candidate_class),
        "target_description": str(plan.get("target_description", command)),
        "visual_criteria": str(plan.get("visual_criteria", command)),
        "needs_vlm": parse_bool(plan.get("needs_vlm", True), default=True),
        "supported": parse_bool(plan.get("supported", True), default=True),
        "reason": str(plan.get("reason", "")),
    }


def crop_candidate(frame, bbox):
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    box_width = max(1.0, x2 - x1)
    box_height = max(1.0, y2 - y1)
    pad_x = box_width * ROI_PADDING
    pad_y = box_height * ROI_PADDING

    left = max(0, int(round(x1 - pad_x)))
    top = max(0, int(round(y1 - pad_y)))
    right = min(width, int(round(x2 + pad_x)))
    bottom = min(height, int(round(y2 + pad_y)))
    if right <= left or bottom <= top:
        raise ValueError("Invalid candidate bbox: %s" % bbox)
    return frame[top:bottom, left:right].copy()


def verify_candidate(plan, candidate, roi):
    track_id = candidate["track_id"]
    prompt = (
        "你是目标属性验证器。图片只包含一个YOLO候选目标。"
        "判断它是否符合目标描述和视觉条件。YOLO类别名来自自定义数据集，"
        "不要因为英文标签与中文名称不同而否定。只输出JSON："
        '{"match":true,"confidence":0.0,"reason":"不超过30个汉字"}'
        "\n候选track_id：%s\nYOLO类别：%s\n目标描述：%s\n视觉条件：%s"
        % (
            track_id,
            candidate["class_name"],
            plan["target_description"],
            plan["visual_criteria"],
        )
    )
    content = ollama_chat(
        VLM_MODEL,
        [
            {
                "role": "user",
                "content": prompt,
                "images": [encode_jpeg_base64(roi)],
            }
        ],
        timeout=180,
        num_predict=256,
        json_mode=True,
        keep_alive="5m",
    )
    result = json.loads(content)
    confidence = parse_confidence(result.get("confidence", 0.0))
    model_match = parse_bool(result.get("match", False))
    verification = {
        "track_id": track_id,
        "match": model_match and confidence >= VLM_MATCH_CONFIDENCE,
        "confidence": confidence,
        "reason": str(result.get("reason", ""))[:100],
    }
    if model_match and confidence < VLM_MATCH_CONFIDENCE:
        verification["reason"] = "VLM confidence too low: %.2f" % confidence

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    crop_path = OUTPUT_DIR / ("%s_track_%s.jpg" % (timestamp, track_id))
    json_path = OUTPUT_DIR / ("%s_track_%s.json" % (timestamp, track_id))
    cv2.imwrite(str(crop_path), roi)
    payload = {
        "plan": plan,
        "candidate": candidate,
        "verification": verification,
        "evidence": str(crop_path),
    }
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    verification["evidence"] = str(json_path)
    return verification


def update_candidate_hits(detections, candidate_class, hit_counts):
    visible_ids = set()
    for detection in detections:
        track_id = detection["track_id"]
        if detection["class_name"] != candidate_class or track_id is None:
            continue
        visible_ids.add(track_id)
        hit_counts[track_id] = hit_counts.get(track_id, 0) + 1

    for track_id in list(hit_counts):
        if track_id not in visible_ids:
            del hit_counts[track_id]


def select_candidate(detections, plan, hit_counts, rejected_until):
    now = time.monotonic()
    candidates = []
    for detection in detections:
        track_id = detection["track_id"]
        if detection["class_name"] != plan["candidate_class"] or track_id is None:
            continue
        if hit_counts.get(track_id, 0) < CANDIDATE_STABLE_FRAMES:
            continue
        if rejected_until.get(track_id, 0.0) > now:
            continue
        x1, y1, x2, y2 = detection["bbox"]
        area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        candidates.append((float(detection["confidence"]), area, detection))

    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return candidates[0][2]


def find_track(detections, track_id):
    for detection in detections:
        if detection["track_id"] == track_id:
            return detection
    return None


def tracking_error(detection, frame_shape):
    height, width = frame_shape[:2]
    x1, y1, x2, y2 = detection["bbox"]
    center_x = (x1 + x2) / 2.0
    center_y = (y1 + y2) / 2.0
    error_x = (center_x - width / 2.0) / (width / 2.0)
    error_y = (center_y - height / 2.0) / (height / 2.0)
    return center_x, center_y, error_x, error_y


def emit_tracking_output(
    detection,
    error_x,
    error_y,
    pixel_error_x,
    pixel_error_y,
):
    payload = {
        "type": "track_error",
        "timestamp": round(time.time(), 3),
        "track_id": detection["track_id"],
        "class_name": detection["class_name"],
        "confidence": round(float(detection["confidence"]), 4),
        "bbox": [round(float(value), 2) for value in detection["bbox"]],
        "error_x": round(float(error_x), 4),
        "error_y": round(float(error_y), 4),
        "pixel_error_x": round(float(pixel_error_x), 2),
        "pixel_error_y": round(float(pixel_error_y), 2),
    }
    print("TRACK_OUTPUT %s" % json.dumps(payload, ensure_ascii=False), flush=True)


def draw_runtime_overlay(image, state, plan, fps, inference_ms, locked_id, gimbal, message):
    lines = [
        "State: %s | FPS: %.1f | TRT: %.1f ms" % (state.value, fps, inference_ms),
        "Candidate class: %s | Locked ID: %s"
        % (plan["candidate_class"], locked_id if locked_id is not None else "-"),
        "Gimbal: %s | error=(%+.3f, %+.3f)"
        % (gimbal.mode, gimbal.error_x, gimbal.error_y),
        "STM32 pixel error=(%+.1f, %+.1f)"
        % (gimbal.pixel_error_x, gimbal.pixel_error_y),
    ]
    if message:
        lines.append(message[:100])

    for index, text in enumerate(lines):
        cv2.putText(
            image,
            text,
            (18, 30 + index * 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (0, 255, 255),
            2,
        )


def main():
    command = input("请输入主动视觉任务：").strip()
    if not command:
        command = "寻找蓝色垃圾桶并持续追踪"

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model = YOLO(ENGINE_PATH, task="detect")
    gimbal = GimbalOutput(GIMBAL_ENABLED, GIMBAL_PORT, GIMBAL_BAUD)
    camera = None
    executor = ThreadPoolExecutor(max_workers=1)

    state = AgentState.PLAN
    verify_future = None
    pending_candidate = None
    locked_track_id = None
    candidate_hits = {}
    rejected_until = {}
    missing_frames = 0
    lost_started = None
    message = ""
    fps = 0.0
    last_tracking_output = 0.0

    try:
        camera = open_camera()
        frame = warmup_camera(camera)
        print("Loading YOLO TensorRT and reading class metadata...")
        names = run_detector(model, frame)

        print("Planning task with %s..." % LLM_MODEL)
        plan = plan_task(command, names)
        print("Plan: %s" % json.dumps(plan, ensure_ascii=False))
        if not plan["supported"]:
            raise RuntimeError("Task is unsupported: %s" % plan["reason"])

        state = AgentState.SEARCH
        gimbal.request_search()
        print("State SEARCH: waiting for YOLO/ByteTrack candidates")
        print("Keys: q=quit, r=restart search")

        while True:
            ok, frame = camera.read()
            if not ok or frame is None:
                raise RuntimeError("Unable to read camera frame")

            started = time.perf_counter()
            detections, annotated, speed = run_tracker(model, frame)
            elapsed = time.perf_counter() - started
            current_fps = 1.0 / elapsed if elapsed > 0 else 0.0
            fps = current_fps if fps == 0.0 else fps * 0.9 + current_fps * 0.1

            update_candidate_hits(detections, plan["candidate_class"], candidate_hits)

            if state == AgentState.SEARCH:
                gimbal.request_search()
                candidate = select_candidate(detections, plan, candidate_hits, rejected_until)
                if candidate is not None:
                    if plan["needs_vlm"]:
                        roi = crop_candidate(frame, candidate["bbox"])
                        pending_candidate = dict(candidate)
                        verify_future = executor.submit(
                            verify_candidate,
                            dict(plan),
                            dict(candidate),
                            roi,
                        )
                        state = AgentState.VERIFY
                        message = "Verifying candidate ID %s" % candidate["track_id"]
                        print("State VERIFY: track_id=%s" % candidate["track_id"])
                    else:
                        locked_track_id = candidate["track_id"]
                        state = AgentState.TRACK
                        message = "Target locked without VLM"

            elif state == AgentState.VERIFY:
                gimbal.stop()
                if verify_future is not None and verify_future.done():
                    try:
                        verification = verify_future.result()
                        print("VLM verification: %s" % json.dumps(verification, ensure_ascii=False))
                        message = verification["reason"]
                        if verification["match"]:
                            locked_track_id = verification["track_id"]
                            missing_frames = 0
                            state = AgentState.TRACK
                            print("State TRACK: locked track_id=%s" % locked_track_id)
                        else:
                            rejected_until[verification["track_id"]] = (
                                time.monotonic() + REJECT_COOLDOWN_SECONDS
                            )
                            state = AgentState.SEARCH
                            gimbal.request_search()
                            print("State SEARCH: candidate rejected")
                    except Exception as exc:
                        rejected_id = pending_candidate["track_id"] if pending_candidate else None
                        if rejected_id is not None:
                            rejected_until[rejected_id] = time.monotonic() + 5.0
                        message = "VLM error: %s" % exc
                        print(message)
                        state = AgentState.SEARCH
                        gimbal.request_search()
                    finally:
                        verify_future = None
                        pending_candidate = None

            elif state == AgentState.TRACK:
                target = find_track(detections, locked_track_id)
                if target is None:
                    gimbal.stop(force=missing_frames == 0)
                    missing_frames += 1
                    if missing_frames >= TRACK_MISSING_FRAMES:
                        state = AgentState.LOST
                        lost_started = time.monotonic()
                        gimbal.stop()
                        message = "Target lost; waiting for tracker recovery"
                        print("State LOST: track_id=%s" % locked_track_id)
                else:
                    missing_frames = 0
                    center_x, center_y, error_x, error_y = tracking_error(target, frame.shape)
                    pixel_error_x = center_x - frame.shape[1] / 2.0
                    pixel_error_y = center_y - frame.shape[0] / 2.0
                    gimbal.update_tracking(
                        error_x,
                        error_y,
                        pixel_error_x,
                        pixel_error_y,
                    )
                    now = time.monotonic()
                    if now - last_tracking_output >= 1.0 / TRACK_OUTPUT_HZ:
                        emit_tracking_output(
                            target,
                            error_x,
                            error_y,
                            gimbal.pixel_error_x,
                            gimbal.pixel_error_y,
                        )
                        last_tracking_output = now
                    cv2.circle(
                        annotated,
                        (int(round(center_x)), int(round(center_y))),
                        8,
                        (0, 255, 0),
                        -1,
                    )
                    x1, y1, x2, y2 = [int(round(value)) for value in target["bbox"]]
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 4)
                    message = "Tracking target ID %s" % locked_track_id

            elif state == AgentState.LOST:
                gimbal.stop()
                target = find_track(detections, locked_track_id)
                if target is not None:
                    state = AgentState.TRACK
                    missing_frames = 0
                    lost_started = None
                    message = "Target reacquired"
                    print("State TRACK: target reacquired")
                elif (
                    lost_started is not None
                    and time.monotonic() - lost_started >= LOST_REACQUIRE_SECONDS
                ):
                    print("Agent replan: keep the same task and restart visual search")
                    locked_track_id = None
                    candidate_hits.clear()
                    state = AgentState.SEARCH
                    gimbal.request_search()
                    message = "Restarting search"

            draw_runtime_overlay(
                annotated,
                state,
                plan,
                fps,
                float(speed.get("inference", 0.0)),
                locked_track_id,
                gimbal,
                message,
            )
            cv2.imshow("OrinEye Active Vision", annotated)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                if verify_future is not None:
                    verify_future.cancel()
                break
            if key == ord("r"):
                print("Manual replan: restart search")
                if verify_future is not None:
                    verify_future.cancel()
                    verify_future = None
                    pending_candidate = None
                locked_track_id = None
                candidate_hits.clear()
                rejected_until.clear()
                missing_frames = 0
                lost_started = None
                state = AgentState.SEARCH
                gimbal.request_search()

    finally:
        gimbal.close()
        if verify_future is not None:
            verify_future.cancel()
        executor.shutdown(wait=False)
        if camera is not None:
            camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

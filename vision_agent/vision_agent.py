import base64
import json
import time
import urllib.error
import urllib.request
# 调用线程池
from concurrent.futures import ThreadPoolExecutor
from enum import Enum
from pathlib import Path

import cv2
from ultralytics import YOLO

# 模型配置
ENGINE_PATH = "/home/ubuntu/yolo_deploy/models/best.engine"
# bytetrack追踪器配置文件
TRACKER_CONFIG = "bytetrack.yaml"

# 摄像头配置
CAMERA_INDEX = 0
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
CAMERA_FPS = 30
CAMERA_WARMUP_FRAMES = 30

# 检测和agent参数
CONFIDENCE = 0.25                   
IOU = 0.45
CANDIDATE_STABLE_FRAMES = 5         # 目标至少连续出现5帧
TRACK_MISSING_FRAMES = 10           # 超过10帧未出现 则判定丢失
LOST_REACQUIRE_SECONDS = 2.0        # 丢失后等待2s再重新搜索
REJECT_COOLDOWN_SECONDS = 20.0      # 被VLM拒绝的目标20秒内不再复核
ROI_PADDING = 0.12                  # 候选目标裁剪框向外扩展12%
VLM_MATCH_CONFIDENCE = 0.60         # VLM 复核置信度最低要求

# ollama配置
OLLAMA_CHAT_URL = "http://127.0.0.1:11434/api/chat"
VLM_MODEL = "qwen3-vl:2b-instruct"
LLM_MODEL = "deepseek-r1"

# 结果保存
OUTPUT_DIR = Path("/home/ubuntu/yolo_deploy/evidence")

# 把自然语言映射到自定义YOLO类别 不参与目标属性判断 节省算力
CLASS_MAP = {
    "person": ["人", "人物", "行人"],
    "Goodman": ["人物立牌", "立牌", "卡通人物", "人物牌"],
    "Trash_can_recyclable_open": ["蓝色垃圾桶", "可回收垃圾桶", "垃圾桶", "可回收桶"],
}

# agent任务状态机
class AgentState(Enum):
    # LLM任务规划
    PLAN = "PLAN"
    # yolo搜索
    SEARCH = "SEARCH"
    # VLM复核
    VERIFY = "VERIFY"
    # 追踪目标
    TRACK = "TRACK"
    # 目标丢失
    LOST = "LOST"
    # 报错异常
    ERROR = "ERROR"

# 云台任务状态机
class GimbalMode(Enum):
    # 停止
    STOP = "STOP"
    # 搜索
    SEARCH = "SEARCH"
    # 追踪
    TRACK = "TRACK"

# 云台控制接口
class GimbalOutput:
    # 初始化各种参数
    def __init__(self):
        self.error_x = 0.0
        self.error_y = 0.0
        self.mode = GimbalMode.STOP

    def request_search(self):
        self.mode = GimbalMode.SEARCH

    def update_tracking(self, error_x, error_y):
        self.error_x = max(-1.0, min(1.0, float(error_x)))
        self.error_y = max(-1.0, min(1.0, float(error_y)))
        self.mode = GimbalMode.TRACK

    def stop(self):
        self.error_x = 0.0
        self.error_y = 0.0
        self.mode = GimbalMode.STOP

def open_camera():
    camera = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_V4L2)
    if not camera.isOpened():
        raise RuntimeError("Unable to open camera: /dev/video%d" % CAMERA_INDEX)

    # 原始JPG压缩为MJPG后可以降低USB摄像头的数据传输压力
    camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    camera.set(cv2.CAP_PROP_FPS, CAMERA_FPS)
    camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    # 打开自动对焦
    if hasattr(cv2, "CAP_PROP_AUTOFOCUS"):
        camera.set(cv2.CAP_PROP_AUTOFOCUS, 1)

    # 读取摄像头实际参数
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

# 预热摄像头
def warmup_camera(camera):
    frame = None
    for _ in range(CAMERA_WARMUP_FRAMES):
        ok, frame = camera.read()
        if not ok or frame is None:
            raise RuntimeError("Unable to read camera frame")
    return frame

# 把图片转换为base64 才可传入VLM
def encode_jpeg_base64(frame):
    ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise RuntimeError("Failed to encode image")
    return base64.b64encode(encoded.tobytes()).decode("ascii")

# 统一不同模型返回的数据格式 统一为列表
def normalize_class_names(names):
    if isinstance(names, dict):
        items = sorted(names.items(), key=lambda item: int(item[0]))
        return [str(value) for _, value in items]
    return [str(value) for value in names]

# 根据类别ID获取类别名称
def class_name_at(names, class_id):
    if isinstance(names, dict):
        if class_id in names:
            return str(names[class_id])
        return str(names[str(class_id)])
    return str(names[class_id])

# 不同格式的输入统一解析为布尔值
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

# 置信度转换为浮点数  限制在0-1
def parse_confidence(value):
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return 0.0

# 调用yolo返回支持的类别 让LLM确认
def run_detector(model, frame):
    result = model.predict(
        source=frame,
        imgsz=640,
        conf=CONFIDENCE,
        iou=IOU,
        verbose=False,
    )[0]
    return result.names

# yolo检测 + bytetrack
def run_tracker(model, frame):
    # 在检测的基础上进行对目标的追踪
    result = model.track(
        source=frame,
        # 保留连续帧之间的跟踪状态
        persist=True,
        tracker=TRACKER_CONFIG,
        imgsz=640,
        conf=CONFIDENCE,
        iou=IOU,
        verbose=False,
    )[0]

    # 提取跟踪结果
    detections = []
    boxes = result.boxes
    if boxes is not None and len(boxes) > 0:
        # 数据脱离pytorch张量类型 方便后续转json 等等py函数处理
        # 因为py只能读取内存数据 所以先把Tensor数据从显存转移到CPU 再转换成py list
        # 目标框坐标
        xyxy_values = boxes.xyxy.cpu().tolist()
        # 置信度
        score_values = boxes.conf.cpu().tolist()
        # 类别
        class_values = boxes.cls.int().cpu().tolist()

        # 获取 track_id
        if boxes.id is None:
            track_values = [None] * len(xyxy_values)
        else:
            track_values = boxes.id.int().cpu().tolist()

        # 统一成字典格式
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

# ollama通讯
def ollama_chat(model, messages, timeout, num_predict, json_mode=False, keep_alive="5m"):
    # 生成两个Token上限 防止模型因为Token限制 输出不完
    limits = (num_predict, max(1024, num_predict * 2))

    # 构造ollama请求数据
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
                # 总上下文容量 限制一次请求能够容纳的总Token数量
                "num_ctx": 4096,
                # 最大输出额度 表示这次最多允许模型生成多少Token
                "num_predict": predict_limit,
            },
            "messages": messages,
        }
        if json_mode:
            body["format"] = "json"

        # 发送http请求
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

        # 检查模型是否输出完整
        message = result.get("message", {})
        content = message.get("content", "").strip()
        done_reason = result.get("done_reason", "unknown")
        if content and done_reason != "length":
            return content

        # 调用完整信息 便于debug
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

# LLM任务规划-本地规则匹配
def local_plan(command, class_names):
    command_lower = command.lower()
    for class_name in class_names:
        candidates = [class_name] + CLASS_MAP.get(class_name, [])
        if any(candidate.lower() in command_lower for candidate in candidates):
            return {
                "action": "search_and_track",
                "candidate_class": class_name,
                # 告诉yolo后续重点筛选什么类别
                "target_description": command,
                # 告诉VLM应该判断什么视觉条件
                "visual_criteria": command,
                "needs_vlm": True,
                "supported": True,
                "reason": "local alias match",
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

# LLM任务规划-生成任务
# 后续主程序根据这个计划执行任务
def plan_task(command, names):
    class_names = normalize_class_names(names)
    alias_catalog = {
        class_name: CLASS_MAP[class_name]
        for class_name in class_names
        if class_name in CLASS_MAP
    }
    prompt = (
        "你是主动视觉系统的任务规划器，只负责生成计划，不回答视觉结果。"
        "系统先用YOLO检测基础类别，再用VLM判断颜色、衣着、状态等属性。"
        "candidate_class必须严格选自YOLO类别；如果没有可作为候选的基础类别，"
        "supported必须为false。只输出JSON："
        '{"action":"search_and_track或unsupported","candidate_class":"类别或null",'
        '"target_description":"目标中文描述","visual_criteria":"交给VLM的属性判断条件",'
        '"needs_vlm":true,"supported":true,"reason":"简短原因"}'
        "\n用户命令：%s\nYOLO类别：%s\n类别别名：%s"
        % (
            command,
            json.dumps(class_names, ensure_ascii=False),
            json.dumps(alias_catalog, ensure_ascii=False),
        )
    )

    # 调用LLM
    try:
        content = ollama_chat(
            LLM_MODEL,
            [{"role": "user", "content": prompt}],
            timeout=240,
            num_predict=768,
            json_mode=True,
            # 请求完成后不要求 Ollama 将模型继续保留在内存中
            keep_alive=0,
        )
        # json转换为py字典
        plan = json.loads(content)
    except (RuntimeError, json.JSONDecodeError, TypeError) as exc:
        # 调用失败则转换为用本地规则执行任务
        print("LLM planning failed, using local fallback: %s" % exc)
        return local_plan(command, class_names)

    # 校验LLM规划结果
    candidate_class = plan.get("candidate_class")
    if candidate_class not in class_names:
        fallback = local_plan(command, class_names)
        if fallback["supported"]:
            return fallback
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

# 候选目标向外扩展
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

# VLM复核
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

# 统计候选目标连续出现次数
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

# 从多个候选目标中取其一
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

# 通过ID查找目标
def find_track(detections, track_id):
    for detection in detections:
        if detection["track_id"] == track_id:
            return detection
    return None

# 计算目标相对于画面中心的偏差
def tracking_error(detection, frame_shape):
    height, width = frame_shape[:2]
    x1, y1, x2, y2 = detection["bbox"]
    center_x = (x1 + x2) / 2.0
    center_y = (y1 + y2) / 2.0
    error_x = (center_x - width / 2.0) / (width / 2.0)
    error_y = (center_y - height / 2.0) / (height / 2.0)
    return center_x, center_y, error_x, error_y

# 运行状态绘制
def draw_runtime_overlay(image, state, plan, fps, inference_ms, locked_id, gimbal, message):
    lines = [
        "State: %s | FPS: %.1f | TRT: %.1f ms" % (state.value, fps, inference_ms),
        "Candidate class: %s | Locked ID: %s"
        % (plan["candidate_class"], locked_id if locked_id is not None else "-"),
        "Gimbal: %s | error=(%+.3f, %+.3f)"
        % (gimbal.mode, gimbal.error_x, gimbal.error_y),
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

    # 初始化系统
    # 创建结果保存文件夹
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    # 调用yolo
    model = YOLO(ENGINE_PATH, task="detect")
    # 打开摄像头
    camera = open_camera()
    # 初始化云台接口
    gimbal = GimbalOutput()
    # 初始化线程池
    executor = ThreadPoolExecutor(max_workers=1)

    # 初始化agent状态变量
    # 当前状态
    state = AgentState.PLAN
    # 后台VLM任务的future对象 可以理解为一个正在后台执行 未来某个时间才能拿到结果的任务凭证
    verify_future = None
    # 当前等待VLM复核的候选目标
    pending_candidate = None
    # 当前所定的id
    locked_track_id = None
    # 候选目标连续出现次数
    candidate_hits = {}
    # 被拒绝目标的冷却截止时间
    rejected_until = {}
    # 当前目标连续丢失帧数
    missing_frames = 0
    # 目标开始丢失的时间
    lost_started = None
    # 当前显示在画面上的状态消息
    message = ""
    fps = 0.0

    # 初始化摄像头和LLM规划
    try:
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
                        # 线程池任务提交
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
                    gimbal.update_tracking(error_x, error_y)
                    # 绘制目标中心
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
            
            # 显示画面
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

            # 处理键盘操作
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

    # 释放资源
    finally:
        gimbal.stop()
        if verify_future is not None:
            verify_future.cancel()
        executor.shutdown(wait=False)
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

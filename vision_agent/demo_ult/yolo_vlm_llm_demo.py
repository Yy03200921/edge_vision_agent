import base64
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

import cv2
from ultralytics import YOLO


ENGINE_PATH = "/home/ubuntu/yolo_deploy/models/best.engine"
CAMERA_INDEX = 0
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
CONFIDENCE = 0.25
IOU = 0.45

OLLAMA_CHAT_URL = "http://127.0.0.1:11434/api/chat"
VLM_MODEL = "qwen3-vl:2b-instruct"
LLM_MODEL = "deepseek-r1"

OUTPUT_DIR = Path("/home/ubuntu/yolo_deploy/evidence")


def capture_frame():
    camera = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_V4L2)
    if not camera.isOpened():
        raise RuntimeError("Unable to open camera: /dev/video%d" % CAMERA_INDEX)

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    frame = None
    try:
        for _ in range(10):
            ok, frame = camera.read()
            if not ok or frame is None:
                raise RuntimeError("Unable to read camera frame")
    finally:
        camera.release()
    return frame


def encode_jpeg_base64(frame):
    ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise RuntimeError("Failed to encode camera frame")
    return base64.b64encode(encoded.tobytes()).decode("ascii")


def run_yolo(model, frame):
    result = model.predict(
        source=frame,
        imgsz=640,
        conf=CONFIDENCE,
        iou=IOU,
        verbose=False,
    )[0]

    detections = []
    if result.boxes is not None:
        boxes = result.boxes.xyxy.cpu().tolist()
        scores = result.boxes.conf.cpu().tolist()
        class_ids = result.boxes.cls.int().cpu().tolist()

        for box, score, class_id in zip(boxes, scores, class_ids):
            detections.append(
                {
                    "class_id": class_id,
                    "class_name": str(result.names[class_id]),
                    "confidence": float(score),
                    "bbox": [float(value) for value in box],
                }
            )

    detections.sort(key=lambda item: item["confidence"], reverse=True)
    return detections[:20], result.plot(), result.speed


def ollama_chat(model, messages, timeout, num_predict):
    limits = (num_predict, max(1024, num_predict * 2))

    for attempt, predict_limit in enumerate(limits):
        body = {
            "model": model,
            "stream": False,
            "think": False,
            "options": {
                "temperature": 0.2,
                "top_p": 0.9,
                "repeat_penalty": 1.1,
                # 总上下文容量 限制一次请求能够容纳的总Token数量
                "num_ctx": 4096,
                # 最大输出额度 表示这次最多允许模型生成512个Token
                "num_predict": predict_limit,
            },
            "messages": messages,
        }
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
            raise RuntimeError(
                "Ollama HTTP %d: %s" % (exc.code, detail)
            ) from exc
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise RuntimeError("Ollama request failed: %s" % exc) from exc

        message = result.get("message", {})
        content = message.get("content", "").strip()
        if content:
            return content

        thinking = message.get("thinking", "")
        diagnostic = (
            "model=%s, done_reason=%s, eval_count=%s, thinking_chars=%d, num_predict=%d"
            % (
                model,
                result.get("done_reason", "unknown"),
                result.get("eval_count", "unknown"),
                len(thinking),
                predict_limit,
            )
        )
        if attempt == 0:
            print("Ollama returned empty content; retrying: %s" % diagnostic)
            continue
        raise RuntimeError("Ollama returned empty content after retry: %s" % diagnostic)

    raise RuntimeError("Ollama request failed without a response")


def ask_vlm(question, frame, detections):
    detection_json = json.dumps(detections, ensure_ascii=False)
    prompt = (
        "你是巡检系统的视觉复核模块。请结合原始图片和YOLO检测结果回答问题。"
        "YOLO结果只作为候选信息，必须以图片内容为准；看不清时明确说明。\n"
        "用户问题：%s\nYOLO检测：%s" % (question, detection_json)
    )
    return ollama_chat(
        VLM_MODEL,
        [
            {
                "role": "user",
                "content": prompt,
                "images": [encode_jpeg_base64(frame)],
            }
        ],
        timeout=180,
        num_predict=256,
    )


def ask_llm(question, detections, vlm_result):
    prompt = (
        "你是离线巡检系统的结论生成模块。根据用户问题、YOLO结构化检测和VLM视觉复核"
        "生成简短结论。不得补充输入中不存在的事实；两者冲突时指出冲突。\n"
        "用户问题：%s\nYOLO检测：%s\nVLM复核：%s"
        % (question, json.dumps(detections, ensure_ascii=False), vlm_result)
    )
    return ollama_chat(
        LLM_MODEL,
        [{"role": "user", "content": prompt}],
        timeout=180,
        num_predict=512,
    )


def main():
    question = input("请输入对当前画面的提问：").strip()
    if not question:
        question = "当前画面中有什么目标？"

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    original_path = OUTPUT_DIR / ("%s_original.jpg" % timestamp)
    annotated_path = OUTPUT_DIR / ("%s_yolo.jpg" % timestamp)
    result_path = OUTPUT_DIR / ("%s_result.json" % timestamp)

    print("[1/4] Capturing camera frame...")
    frame = capture_frame()
    cv2.imwrite(str(original_path), frame)

    print("[2/4] Running YOLO TensorRT...")
    detector = YOLO(ENGINE_PATH, task="detect")
    run_yolo(detector, frame)
    started = time.perf_counter()
    detections, annotated, yolo_speed = run_yolo(detector, frame)
    yolo_ms = (time.perf_counter() - started) * 1000.0
    cv2.imwrite(str(annotated_path), annotated)

    print("[3/4] Asking VLM: %s..." % VLM_MODEL)
    started = time.perf_counter()
    vlm_result = ask_vlm(question, frame, detections)
    vlm_ms = (time.perf_counter() - started) * 1000.0

    print("[4/4] Asking LLM: %s..." % LLM_MODEL)
    started = time.perf_counter()
    answer = ask_llm(question, detections, vlm_result)
    llm_ms = (time.perf_counter() - started) * 1000.0

    result = {
        "question": question,
        "yolo": {
            "latency_ms": round(yolo_ms, 2),
            "speed_ms": {
                key: round(float(value), 2)
                for key, value in yolo_speed.items()
            },
            "detections": detections,
        },
        "vlm": {
            "model": VLM_MODEL,
            "latency_ms": round(vlm_ms, 2),
            "result": vlm_result,
        },
        "llm": {
            "model": LLM_MODEL,
            "latency_ms": round(llm_ms, 2),
            "answer": answer,
        },
        "evidence": {
            "original": str(original_path),
            "annotated": str(annotated_path),
        },
    }
    result_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\nYOLO detections: %d | %.2f ms" % (len(detections), yolo_ms))
    print("VLM: %s" % vlm_result)
    print("\nFinal answer: %s" % answer)
    print("Evidence: %s" % result_path)


if __name__ == "__main__":
    main()

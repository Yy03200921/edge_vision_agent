# 图像编码
import base64
# json转换
import json

import time

# 网络通信库，用于python主线程和ollama线程的通信
import urllib.error
import urllib.request

from pathlib import Path
import cv2
from trt_yolo import YoloTensorRT, draw_detections

# yolo.engine加速模型
ENGINE_PATH = "/home/ubuntu/yolo_deploy/models/best_trtexec.engine"
# 标签类别文件
CLASS_PATH = "/home/ubuntu/yolo_deploy/train7_classes.txt"

# 摄像头配置
CAMERA_INDEX = 0
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720

# yolo配置
CONFIDENCE = 0.45
IOU = 0.45 # 交并比阈值 用于去掉重复的检测框

# ollama调用模型的接口
OLLAMA_CHAT_URL = "http://127.0.0.1:11434/api/chat"
VLM_MODEL = "qwen3-vl:2b-instruct"
LLM_MODEL = "deepseek-r1"

# 输出结果的路径
OUTPUT_DIR = Path("/home/ubuntu/yolo_deploy/evidence")

# 加载标签文件 返回字典格式{0: 'box1', 1: 'box2', ...}
def load_class_names(path):
    names = []
    with open(path, "r", encoding="utf-8") as file:
        for line in file:
            name = line.strip()
            if name:
                names.append(name)
    if not names:
        # 使用raise主动抛出异常
        raise RuntimeError(f"No class names found: {path}")
    return {index: name for index, name in enumerate(names)}

# 摄像头数据采集
def capture_frame():
    camera = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_V4L2)
    if not camera.isOpened():
        raise RuntimeError("Unable to open camera: /dev/video%d" % CAMERA_INDEX)

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    # 缓冲区设置为1 即队列里只保留最新的一帧 确保画面准确 但是容易丢帧
    camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    frame = None
    # 连续读取10帧 只拿最后一帧
    # 减少yolo推理量
    try:
        for _ in range(10):
            ok, frame = camera.read()
            if not ok or frame is None:
                raise RuntimeError("Unable to read camera frame")
    # 无论是否正常结束或异常结束 都需要释放摄像头资源
    finally:
        camera.release()
    return frame

# 图片编码
# 使用的是Ollama的 json API Base64可以将图片数据放进json请求中
def encode_jpeg_base64(frame):
    ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise RuntimeError("Failed to encode camera frame")
    return base64.b64encode(encoded.tobytes()).decode("ascii")

# 调用本地model 通过http通信（基于TCP）
def ollama_chat(model, messages, timeout):
    # 构造数据请求body
    body = {
        "model": model,
        "stream": False,
        "think": False,
        # 请求参数 避免上下文过长
        "options": {
            "temperature": 0.2,
            "top_p": 0.9,
            "repeat_penalty": 1.1,
            "num_ctx": 4096,
            "num_predict": 512,
        },
        "messages": messages,
    }   
    # 创建http请求
    request = urllib.request.Request(
        # ollama监听的接口 主线程通过这个接口与ollama通讯 调用本地模型
        OLLAMA_CHAT_URL,
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        # 请求头 headers 告诉ollama发送json
        headers={"Content-Type": "application/json"},
        # 请求方法 POST：向服务端提交数据
        method="POST",
    )
    # 发送http请求
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            result = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise RuntimeError("Ollama request failed: %s" % exc) from exc

    # 提取模型回答的内容
    content = result.get("message", {}).get("content", "").strip()
    if not content:
        raise RuntimeError("Ollama returned an empty response")
    return content

# 请求VLM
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
    )

# 请求VLM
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
    )

# 每个环节都加入计时
def main():
    question = input("请输入对当前画面的提问：").strip()
    if not question:
        question = "当前画面中有什么目标？"

    # make截取的图片路径 并放入创建的目录
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    original_path = OUTPUT_DIR / ("%s_original.jpg" % timestamp)
    annotated_path = OUTPUT_DIR / ("%s_yolo.jpg" % timestamp)
    result_path = OUTPUT_DIR / ("%s_result.json" % timestamp)

    # 采集图像
    print("[1/4] Capturing camera frame...")
    frame = capture_frame()
    cv2.imwrite(str(original_path), frame)

    # 创建初始化模型、加载TensorRT引擎的YoloTensorRT接口
    print("[2/4] Running YOLO TensorRT...")
    detector = YoloTensorRT(ENGINE_PATH)
    try:
        detector.names = load_class_names(CLASS_PATH)
        started = time.perf_counter()
        detections = detector.infer(frame, CONFIDENCE, IOU)
        yolo_ms = (time.perf_counter() - started) * 1000.0
    finally:
        detector.close()

    # 排序减少数据量 只取前20个数据 再传给LLM
    detections = sorted(
        detections,
        key=lambda item: item["confidence"],
        reverse=True,
    )[:20]
    # 绘制检测框
    cv2.imwrite(str(annotated_path), draw_detections(frame, detections))

    # 调用VLM
    print("[3/4] Asking VLM: %s..." % VLM_MODEL)
    started = time.perf_counter()
    vlm_result = ask_vlm(question, frame, detections)
    vlm_ms = (time.perf_counter() - started) * 1000.0

    # 调用LLM
    print("[4/4] Asking LLM: %s..." % LLM_MODEL)
    started = time.perf_counter()
    answer = ask_llm(question, detections, vlm_result)
    llm_ms = (time.perf_counter() - started) * 1000.0

    # 保存结果
    result = {
        "question": question,
        # 推理耗时 检测结果
        "yolo": {
            "latency_ms": round(yolo_ms, 2),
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
        # 保存的图像（原始图像 标注后的图像）
        "evidence": {
            "original": str(original_path),
            "annotated": str(annotated_path),
        },
    }
    # 把结果转换为json格式 写入文件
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
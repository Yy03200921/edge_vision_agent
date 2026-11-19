# YOLO11 .pt 转 ONNX
from pathlib import Path

# 需要在yolo工程下转换
from ultralytics import YOLO

# 只需要修改这里，填写你的模型路径。
PT_MODEL_PATH = r"D:\yolov8\ultralytics-main\runs\detect\train7\weights\best.pt"

# 根据训练时的输入尺寸修改，通常为 640。
IMAGE_SIZE = 640


def main() -> None:
    model_path = Path(PT_MODEL_PATH)
    if not model_path.is_file():
        raise FileNotFoundError(f"找不到模型文件：{model_path}")

    model = YOLO(str(model_path))
    onnx_path = model.export(
        format="onnx",
        imgsz=IMAGE_SIZE,
        int8 = True,
        opset=12,
        simplify=True,
        dynamic=False,
        batch=1,
        nms=False,
    )

    print(f"转换完成：{onnx_path}")


if __name__ == "__main__":
    main()

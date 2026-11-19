from pathlib import Path

from ultralytics import YOLO


PT_PATH = Path("/home/ubuntu/yolo_deploy/models/best.pt")


def main():
    if not PT_PATH.is_file():
        raise FileNotFoundError("Model not found: %s" % PT_PATH)

    model = YOLO(str(PT_PATH), task="detect")

    engine_path = model.export(
        format="engine",
        imgsz=640,
        batch=1,
        half=True,
        device=0,
        workspace=2,
        dynamic=False,
        simplify=False,
        opset=12,
    )

    print("\nEngine generated:")
    print(engine_path)


if __name__ == "__main__":
    main()
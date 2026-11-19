from pathlib import Path

import tensorrt as trt


ONNX_PATH = Path("/home/ubuntu/yolo_deploy/models/best.onnx")
ENGINE_PATH = Path("/home/ubuntu/yolo_deploy/models/best_fp16.engine")


logger = trt.Logger(trt.Logger.INFO)

builder = trt.Builder(logger)

network_flag = 1 << int(
    trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH
)

network = builder.create_network(network_flag)
parser = trt.OnnxParser(network, logger)
config = builder.create_builder_config()

# TensorRT 构建模型时最多使用 2GB 工作空间
config.set_memory_pool_limit(
    trt.MemoryPoolType.WORKSPACE,
    2 * 1024 * 1024 * 1024
)

# 使用 FP16 加速
if builder.platform_has_fast_fp16:
    config.set_flag(trt.BuilderFlag.FP16)
    print("使用 FP16 构建")
else:
    print("当前设备不支持快速 FP16，将使用 FP32")

# 读取并解析 ONNX
onnx_data = ONNX_PATH.read_bytes()

if not parser.parse(onnx_data):
    print("ONNX 解析失败：")

    for i in range(parser.num_errors):
        print(parser.get_error(i))

    raise RuntimeError("ONNX 解析失败")

print("ONNX 解析成功")
print("开始构建 TensorRT engine，这可能需要几分钟……")

engine_data = builder.build_serialized_network(
    network,
    config
)

if engine_data is None:
    raise RuntimeError("TensorRT engine 构建失败")

ENGINE_PATH.write_bytes(bytes(engine_data))

print(f"转换完成：{ENGINE_PATH}")
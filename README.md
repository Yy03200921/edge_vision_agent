# OrinEye: LLM-VLM 协同主动视觉云台

OrinEye 是一个运行在 **Jetson AGX Orin** 上的离线主动视觉项目。用户输入自然语言任务后，系统通过 LLM 生成受限任务计划，使用 YOLO/ByteTrack 实时寻找候选目标，再由 VLM 对颜色、衣着、状态等开放属性进行复核；目标锁定后，Jetson 持续向 STM32 下发像素误差，由 STM32 完成双轴云台闭环控制。

```text
自然语言任务
    |
    v
LLM / 本地规则规划
    |
    v
YOLO TensorRT 检测 + ByteTrack 跟踪
    |
    v
VLM 候选 ROI 属性复核
    |
    v
锁定 Track ID --目标丢失--> 重新搜索
    |
    v
20 Hz 像素误差帧
    |
    v
STM32: 死区 + PD + 限幅 + 分段调速
    |
    v
双轴云台持续跟踪
```

项目中的 LLM、VLM、检测模型和控制器各自承担不同职责：

- **LLM**：只负责理解任务并生成受限计划，不参与逐帧控制。
- **YOLO/ByteTrack**：负责实时检测、候选筛选、ID维持和目标跟踪。
- **VLM**：只在候选目标稳定后，对裁剪ROI进行一次属性复核。
- **STM32**：接收像素误差，以固定周期完成实时运动控制。

这种级联方式避免了让大模型逐帧推理，也避免了让LLM直接生成原始电机指令。

## 功能特性

- 完全本地运行，模型推理和控制链路不依赖云端API。
- 支持自然语言任务，例如“寻找蓝色垃圾桶并持续追踪”。
- 采用规则快速路径与LLM兜底规划，约束候选类别必须来自YOLO标签集合。
- YOLO候选连续稳定5帧后才触发VLM，降低误触发和VLM调用次数。
- VLM仅处理候选目标ROI，完成颜色、衣着或状态等开放属性复核。
- 通过ByteTrack锁定目标ID，目标短时丢失后尝试恢复，超时后重新搜索。
- 以5 Hz输出结构化目标状态，以20 Hz向STM32发送像素误差控制帧。
- 保存候选截图和复核JSON，形成可回查的视觉证据。
- 提供Ultralytics和原生TensorRT两种推理实现，便于对比部署复杂度。

## 系统架构

```mermaid
flowchart TD
    A[用户自然语言任务] --> B{本地规则能否匹配}
    B -- 是 --> C[生成受限任务计划]
    B -- 否 --> D[DeepSeek LLM规划]
    D --> C
    C --> E[YOLO TensorRT逐帧检测]
    E --> F[ByteTrack分配Track ID]
    F --> G{候选是否连续稳定5帧}
    G -- 否 --> E
    G -- 是 --> H[裁剪候选ROI]
    H --> I[Qwen VLM属性复核]
    I -- 不符合 --> E
    I -- 符合 --> J[锁定目标ID]
    J --> K[计算目标中心像素误差]
    K --> L[20 Hz UART下发]
    L --> M[STM32双轴闭环控制]
    M --> N{目标是否丢失}
    N -- 否 --> K
    N -- 是 --> O[等待恢复或重新搜索]
    O --> E
```

Agent状态机：

```text
PLAN -> SEARCH -> VERIFY -> TRACK -> LOST -> SEARCH
```

## 硬件与软件

### 已验证硬件

- Jetson AGX Orin 64GB
- UVC USB摄像头，1280x720 @ 30 FPS
- STM32F407控制板
- 双轴步进电机云台及驱动器
- USB转串口模块，115200 baud，8N1

### 已验证软件环境

- JetPack 5.1.2 / L4T 35.4.1
- Python 3.8
- CUDA、cuDNN、TensorRT 8.5.x
- NVIDIA Jetson版PyTorch / torchvision
- Ultralytics YOLO
- OpenCV / V4L2
- Ollama
- DeepSeek-R1（LLM）
- Qwen3-VL 2B Instruct（VLM）

> Jetson上的PyTorch需要安装与JetPack匹配的NVIDIA版本。不要直接使用面向x86或其他CUDA版本的普通wheel。

## 性能指标

| 指标 | 当前结果 | 类型与说明 |
|---|---:|---|
| YOLO11n TensorRT GPU计算延迟 | 约7.0 ms | `trtexec`，FP16，640x640，Batch=1 |
| UVC视频输入 | 1280x720 @ 30 FPS | MJPEG采集配置；端到端跟踪FPS需以运行日志实测 |
| STM32控制帧下发 | 20 Hz | 代码配置值 `GIMBAL_SEND_HZ` |
| 结构化状态输出 | 5 Hz | 代码配置值 `TRACK_OUTPUT_HZ` |
| 候选稳定触发 | 5帧 | 连续检测达到阈值后调用VLM |
| VLM匹配阈值 | 0.60 | 低于阈值的候选返回搜索状态 |

7 ms是TensorRT engine的GPU计算时间，不包含摄像头采集、预处理、ByteTrack、绘制和显示，因此不能直接等同于端到端延迟。建议在不同设备上重新测量完整循环FPS和P95延迟。

## 仓库结构

```text
edge_vision_agent/
|-- model_translate/
|   |-- pt2onnx_ult.py          # Windows/训练端: PyTorch -> ONNX
|   |-- pt2engine_ult.py        # Jetson: Ultralytics导出FP16 TensorRT engine
|   `-- onnx2engine_trt.py      # Jetson: TensorRT Python API构建engine
|-- vision_agent/
|   |-- vision_agent.py         # Agent状态机与视觉链路，云台输出占位实现
|   |-- vision_agnet2.py        # 当前完整入口: Agent + YOLO/VLM + UART云台
|   |-- demo_ult/
|   |   `-- yolo_vlm_llm_demo.py  # Ultralytics单帧链路验证
|   `-- demo_trt/
|       |-- yolo_vlm_llm_demo.py  # 原生TensorRT单帧链路验证
|       |-- trt_yolo.py
|       `-- model_utils.py
|-- gimbal/                       # STM32F407双轴云台控制工程
|   |-- Core/
|   |   |-- Inc/                  # GPIO、定时器、串口及中断声明
|   |   `-- Src/
|   |       `-- main.c            # 固件入口与控制任务调度
|   |-- code/
|   |   |-- Inc/
|   |   |   |-- get_error.h       # 视觉误差帧解析接口
|   |   |   |-- motor.h           # 双轴步进电机控制接口
|   |   |   `-- PID.h             # PID控制器接口
|   |   `-- Src/
|   |       |-- get_error.c       # UART分帧、校验与异常处理
|   |       |-- motor.c           # STEP/DIR输出与分段调速
|   |       `-- PID.c             # 死区、PD及输出限幅
|   |-- Drivers/                  # STM32 HAL与CMSIS驱动
|   |-- vision_test/vision.py     # 上位机视觉控制测试
|   |-- CMakeLists.txt            # STM32 CMake构建入口
|   |-- CMakePresets.json         # 构建预设
|   |-- startup_stm32f407xx.s     # STM32F407启动文件
|   `-- STM32F407XX_FLASH.ld      # Flash链接脚本
`-- README.md
```

## 模型部署

TensorRT engine与构建它的TensorRT版本、CUDA版本和GPU架构相关。建议在最终运行模型的Jetson上生成engine，不要直接复制其他设备生成的engine。

### 路线一：Ultralytics直接导出FP16 engine

修改 `model_translate/pt2engine_ult.py` 中的模型路径：

```python
PT_PATH = Path("/home/ubuntu/yolo_deploy/models/best.pt")
```

在Jetson上运行：

```bash
source ~/venvs/orineye/bin/activate
python3 model_translate/pt2engine_ult.py
```

脚本的核心导出参数为：

```python
model.export(
    format="engine",
    imgsz=640,
    batch=1,
    half=True,
    device=0,
    workspace=2,
    dynamic=False,
)
```

### 路线二：PyTorch -> ONNX -> TensorRT

1. 在训练端修改并运行 `model_translate/pt2onnx_ult.py`。
2. 将生成的ONNX复制到Jetson。
3. 修改 `model_translate/onnx2engine_trt.py` 的输入输出路径。
4. 在Jetson上构建FP16 engine。

```bash
python3 model_translate/onnx2engine_trt.py
```

## 串口配置

查看USB串口：

```bash
python3 -m serial.tools.list_ports -v
ls -l /dev/serial/by-id/
```

推荐使用 `/dev/serial/by-id/` 下的稳定路径，避免扩展坞或插拔顺序导致 `ttyUSB0`、`ttyUSB1` 编号变化：
本工程使用为`ttyUSB0`

```python
GIMBAL_PORT = "/dev/serial/by-id/usb-Your_USB_UART_ID"
GIMBAL_BAUD = 115200
```

## UART协议

当前Jetson与STM32使用ASCII两字段协议：

```text
error_x,error_y\n
```

示例：

```text
125.30,-46.80
```

- `error_x`：目标中心相对画面中心的横向像素误差。
- `error_y`：目标中心相对画面中心的纵向像素误差。
- `\n`：帧结束符。
- 发送频率：最高20 Hz。

目标丢失、进入复核或程序退出时，Jetson发送：

```text
0.00,0.00
```

## 运行完整Agent

首先修改当前主程序中的路径和设备配置：

```python
ENGINE_PATH = "/home/ubuntu/yolo_deploy/models/best.engine"
GIMBAL_PORT = "/dev/serial/by-id/usb-Your_USB_UART_ID"
```

运行：

```bash
source ~/venvs/orineye/bin/activate
cd ~/edge_vision_agent
python3 vision_agent/vision_agnet2.py
```

输入示例：

```text
寻找蓝色垃圾桶并持续追踪
```

正常状态流转：

```text
PLAN -> SEARCH -> VERIFY -> TRACK
```

运行时按键：

- `q`：退出，并向STM32连续发送停止帧。
- `r`：清除当前锁定目标并重新搜索。

结构化状态输出示例：

```json
{
  "type": "track_error",
  "timestamp": 1795740000.123,
  "track_id": 3,
  "class_name": "Trash_can_recyclable_open",
  "confidence": 0.97,
  "bbox": [564.0, 266.25, 825.0, 605.75],
  "error_x": 0.085,
  "error_y": 0.042,
  "pixel_error_x": 54.4,
  "pixel_error_y": 15.1
}
```

## 单帧链路验证

在接入实时跟踪和云台前，可以先运行Ultralytics单帧版本：

```bash
python3 vision_agent/demo_ult/yolo_vlm_llm_demo.py
```

执行顺序：

```text
拍摄单帧 -> YOLO检测 -> VLM复核 -> LLM生成结论 -> 保存JSON证据
```

证据默认保存到：

```text
/home/ubuntu/yolo_deploy/evidence/
```

## STM32闭环控制

STM32不接收LLM生成的电机速度，只接收视觉像素误差。控制侧采用：

```text
像素误差 -> 死区 -> PD控制 -> 输出限幅 -> 分段调速 -> STEP/DIR
```

当前控制策略包括：

- X/Y双轴独立控制。
- 目标接近画面中心时进入死区并停止输出。
- PD输出限幅，避免误差突变导致过快运动。
- 按误差范围分段调速，兼顾远距离响应与近中心稳定性。
- 通信超时后停止电机，避免继续使用过期误差。

正式联调前应确认机械限位、方向映射和急停逻辑，首次测试建议降低速度并移除云台负载。

## 设计说明

### 为什么不让VLM逐帧运行

VLM单次推理延迟明显高于YOLO。如果每帧调用VLM，实时性和GPU资源占用都无法满足云台闭环需求。本项目采用事件触发：

1. YOLO/ByteTrack逐帧运行。
2. 候选目标连续稳定5帧。
3. 裁剪目标ROI并异步调用VLM。
4. VLM确认后锁定Track ID。
5. 后续跟踪只使用YOLO/ByteTrack，直到目标丢失或重新规划。

### 为什么LLM不进入实时控制环

LLM推理延迟不确定，并且输出属于非确定性文本，不适合作为电机控制器。LLM只生成白名单计划，例如候选类别、视觉条件和是否需要VLM；实时控制由确定性的视觉误差计算和STM32控制算法完成。

### 为什么保留两套TensorRT调用方式

- **Ultralytics后端**：代码短，包含预处理、NMS、标签和ByteTrack集成，适合项目快速迭代。
- **原生TensorRT后端**：可深入控制显存、CUDA上下文和后处理，适合性能分析与底层学习。

当前完整Agent优先使用Ultralytics加载TensorRT engine。

## 已知限制

- 搜索状态目前主要覆盖摄像头当前视野，尚未实现带机械限位的自动扇形扫描。
- VLM只在候选ROI上做语义判断，不提供严格的几何测量结果。
- 当前输出的是边界框、Track ID和像素偏差，不是三维位姿。
- 两字段UART协议没有帧序号，无法统计整帧丢失率。
- TensorRT engine应在目标Jetson上重新构建，跨设备使用可能产生兼容性警告或运行错误。
- 当前UVC输入配置为1280x720 @ 30 FPS；端到端跟踪帧率尚未形成统一测试记录，实际结果受功耗模式、模型、摄像头格式和VLM并发影响。



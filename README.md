# LLM + YOLO11 混合目标检测系统

基于大语言模型（LLM）和 YOLO11 的智能目标检测系统，支持三种检测模式：纯LLM检测、混合检测（YOLO11+LLM）、纯YOLO11检测。

## 目录

- [系统特性](#系统特性)
- [支持的检测类型](#支持的检测类型)
- [三种检测模式](#三种检测模式)
- [环境要求](#环境要求)
- [快速开始](#快速开始)
- [配置说明](#配置说明)
- [API 接口](#api-接口)
- [项目结构](#项目结构)
- [常见问题](#常见问题)

---

## 系统特性

### 核心功能

- **三种检测模式**
  - 🤖 **纯LLM检测**：使用大语言模型进行视觉理解，准确度高
  - ⚡ **混合检测**：YOLO11快速初筛 + LLM二次确认，平衡速度与准确度
  - 🚀 **纯YOLO11检测**：实时检测，速度最快

- **智能负载均衡**
  - 支持多个LLM服务器轮询调用
  - 自动故障切换，提高系统稳定性

- **灵活的LLM确认策略**
  - 整图确认：适用于烟火检测等需要全局信息的场景
  - 裁剪图确认：适用于目标明确的场景，节省成本

- **完善的检测结果输出**
  - 自动绘制检测框
  - 支持置信度过滤
  - 统一的JSON格式返回

---

## 支持的检测类型

| 检测类型 | 类别ID | 说明 |
|---------|--------|------|
| 道路积雪 | 238 | 检测铺装道路上的积雪 |
| 道路破损 | 160 | 检测路面裂缝、坑洼等破损 |
| 烟火检测 | 241 | 检测明火和烟雾 |
| 道路抛洒 | 208 | 检测道路上的建筑材料遗洒 |
| 无照经营 | 243 | 检测街边无照经营的流动摊贩 |
| 违规撑伞 | 244 | 检测违规撑伞行为 |
| 店外经营 | 245 | 检测店铺门外的经营行为 |
| 暴露垃圾 | 246 | 检测公共区域的暴露垃圾 |
| 沿街晾晒 | 226 | 检测公共区域的沿街晾晒行为 |
| 落水检测 | 248 | 检测人员落水风险 |
| 非机动车检测 | 249 | 检测非机动车违规行为 |
| 渣土车检测 | 305 | 检测渣土车辆 |
| 井盖破损 | 250 | 检测井盖和雨篦子的破损 |
| 人群密度估计 | 251 | 检测画面中密集人群（默认阈值10人） |
| 消防通道占用 | 252 | 检测消防通道占用情况 |
| 未带安全帽检测 | 253 | 检测作业人员是否佩戴安全帽 |
| 乱堆物堆料 | 254 | 检测公共区域建筑垃圾堆放 |

---

## 三种检测模式

### 1. 纯LLM检测（默认）

**适用场景**：对准确度要求高，对速度要求不高的场景

```bash
python main.py --name 道路抛洒 --port 5000
```

**特点**：
- ✅ 准确度最高
- ✅ 不需要YOLO权重
- ❌ 速度较慢（单张图约2-5秒）
- ❌ 需要LLM服务器

### 2. 混合检测（YOLO11 + LLM）

**适用场景**：需要平衡速度和准确度的场景

```bash
python main.py --name 道路抛洒 --port 5000 --use-hybrid --yolo-conf 0.5
```

**工作流程**：
```
输入图像 → YOLO11初筛 → 裁剪/整图 → LLM确认 → 返回结果
```

**特点**：
- ⚡ 速度较快（YOLO初筛快速过滤）
- ✅ 准确度高（LLM二次确认）
- ✅ 成本较低（只对候选区域进行LLM确认）
- ⚠️ 需要YOLO权重和LLM服务器

### 3. 纯YOLO11检测

**适用场景**：实时检测，对速度要求高的场景

```bash
python main.py --name 道路抛洒 --port 5000 --yolo-only --yolo-conf 0.5
```

**特点**：
- 🚀 速度最快（实时检测）
- ✅ 不需要LLM服务器
- ⚠️ 准确度依赖YOLO模型
- ⚠️ 需要YOLO权重

---

## 环境要求

### 硬件要求

- **CPU**：4核及以上
- **内存**：8GB及以上
- **GPU**（可选）：建议使用GPU加速YOLO11推理

### 软件要求

- Python 3.8+
- CUDA 11.0+（如果使用GPU）

### Python依赖

```bash
pip install -r requirements.txt
```

或手动安装：

```bash
pip install fastapi uvicorn opencv-python numpy requests pydantic
pip install ultralytics torch torchvision
```

---

## 快速开始

### 1. 配置LLM服务器

创建 `config_local.py` 文件（已包含在 `.gitignore` 中）：

```python
# config_local.py
DEFAULT_SERVERS = [
    "http://your-llm-server:port/v1/chat/completions",
]
```

> **提示**：`config_local.py` 用于存放敏感配置（如内网IP、API密钥），不会被提交到Git。

### 2. 下载YOLO权重文件（可选）

如果使用混合检测或纯YOLO11检测模式，需要下载对应的权重文件到 `weights/` 目录。

支持的权重文件（请自行训练或获取）：
- `weights/snow.pt` - 道路积雪
- `weights/road_damage.pt` - 道路破损
- `weights/fire.pt` - 烟火检测
- `weights/road_debris.pt` - 道路抛洒
- ... 等等

### 3. 启动服务

#### 纯LLM检测模式

```bash
python main.py --name 道路抛洒 --port 5000
```

#### 混合检测模式

```bash
python main.py --name 道路抛洒 --port 5000 --use-hybrid --yolo-conf 0.5
```

#### 纯YOLO11检测模式

```bash
python main.py --name 道路抛洒 --port 5000 --yolo-only --yolo-conf 0.5
```

### 4. 测试服务

```bash
python ServerTest.py 1 --server 127.0.0.1 --port 5000
```

### 5. 完整参数说明

```bash
python main.py \
    --name 道路抛洒 \          # 检测类型（必需）
    --port 5000 \               # 服务端口（默认：5000）
    --conf 0.5 \                # 检测置信度（默认：0.5）
    --api-url http://your-server:port/v1/chat/completions \  # LLM API地址（可选）
    --model-name InternVL2.5-4B \  # LLM模型名称（默认：InternVL2.5-4B）
    --max-concurrent 3 \        # 最大并发数（默认：3）
    --request-timeout 120 \     # 请求超时时间（默认：120秒）
    --use-hybrid \              # 启用混合检测模式
    --yolo-only \               # 启用纯YOLO11检测模式
    --yolo-conf 0.5 \           # YOLO11置信度（默认：0.5）
    --use-full-image-confirm \  # 使用整幅图进行LLM确认
    --no-use-full-image-confirm # 不使用整幅图进行LLM确认
```

---

## 配置说明

### 配置文件：config.py

#### 1. LLM服务器配置

**方式一**：创建 `config_local.py`（推荐，用于敏感配置）

```python
# config_local.py
DEFAULT_SERVERS = [
    "http://your-server-1:5002/v1/chat/completions",
    "http://your-server-2:5002/v1/chat/completions"
]
```

**方式二**：直接修改 `config.py`

```python
# config.py
DEFAULT_SERVERS = [
    "http://localhost:8000/v1/chat/completions"
]
```

支持多个LLM服务器，系统会自动轮询调用。

#### 2. YOLO11模型路径配置

```python
YOLO_MODEL_PATHS = {
    "道路积雪": "weights/snow.pt",
    "道路破损": "weights/road_damage.pt",
    "烟火检测": "weights/fire.pt",
    "道路抛洒": "weights/road_debris.pt",
    # ... 更多检测类型
}
```

将训练好的YOLO11权重文件放在 `weights/` 目录下。

#### 3. COCO类别ID映射配置

```python
YOLO_COCO_CLASS_IDS = {
    "烟火检测": (0, 1),        # 对应COCO的person, bicycle
    "道路抛洒": (208,),        # 对应自定义类别
    # ... 更多映射
}
```

用于过滤YOLO11检测结果，只返回指定类别的目标。

#### 4. 业务类别ID配置

```python
CLASS_IDS = {
    "道路积雪": 238,
    "道路破损": 160,
    "烟火检测": 241,
    # ... 更多类别
}
```

返回给上游系统的业务类别ID。

#### 5. LLM确认方式默认配置

```python
USE_FULL_IMAGE_CONFIRM_DEFAULTS = {
    "烟火检测": True,   # 使用整幅图确认
    "道路抛洒": False,  # 使用裁剪图确认
    # ... 更多类型
}
```

- `True`：使用整幅图进行LLM确认（适用于烟火检测等）
- `False`：使用YOLO检测框裁剪图进行LLM确认（适用于目标明确的场景）

---

## API 接口

### 检测接口

**URL**: `POST /api/detect`

**请求示例**:

```json
{
    "Image": "base64编码的图像",
    "Areas": [
        [
            {"x": 0, "y": 0},
            {"x": 0, "y": 1080},
            {"x": 1920, "y": 1080},
            {"x": 1920, "y": 0}
        ]
    ],
    "ExtendParams": {
        "person_num": 1,
        "draw_transparent_polygon": true,
        "draw_boxes": true,
        "road_water_level": 4,
        "conf_threshold": 0.5,
        "iou_threshold": 0.5
    }
}
```

**响应示例**:

检测到目标：
```json
{
    "code": 0,
    "result": {
        "image": "base64编码的带检测框的图像",
        "det": [
            [100, 200, 300, 400, 0.95, 208],
            [500, 150, 650, 350, 0.87, 208]
        ]
    },
    "message": ""
}
```

未检测到目标：
```json
{
    "code": 0,
    "result": {
        "image": "",
        "det": []
    },
    "message": ""
}
```

**字段说明**:
- `code`: 状态码，0表示成功
- `result.image`: base64编码的结果图像（带检测框），未检测到目标时为空
- `result.det`: 检测结果列表，格式为 `[[x1, y1, x2, y2, conf, cls], ...]`
  - `x1, y1`: 检测框左上角坐标
  - `x2, y2`: 检测框右下角坐标
  - `conf`: 置信度（0-1）
  - `cls`: 类别ID
- `message`: 错误信息（如果有）

---

## 项目结构

```
llm_yolo_detect/
├── main.py                  # 主程序入口
├── ServerTest.py            # 测试客户端
├── config.py                # 配置文件
├── config_local.py.example  # 本地配置模板
├── requirements.txt         # Python依赖
├── weights/                 # YOLO11权重文件目录（.gitignore忽略）
│   ├── snow.pt
│   ├── road_damage.pt
│   ├── fire.pt
│   └── ...
├── core/                    # 核心模块
│   ├── base.py             # 检测模型基类和注册表
│   └── detector.py         # 检测器接口
├── server/                  # 服务模块
│   └── app.py              # FastAPI应用
├── utils/                   # 工具模块
│   └── image.py            # 图像处理工具
└── test/                    # 测试模块
    └── ...
```

---

## 常见问题

### Q1: 纯LLM检测和混合检测有什么区别？

**A**:
- **纯LLM检测**：直接使用大语言模型对整张图进行分析，准确度高但速度慢
- **混合检测**：先用YOLO11快速检测候选区域，再用LLM确认，平衡速度和准确度

### Q2: 如何选择合适的检测模式？

**A**:
- **实时场景**：使用纯YOLO11检测（`--yolo-only`）
- **高准确度场景**：使用纯LLM检测（默认）
- **平衡场景**：使用混合检测（`--use-hybrid`）

### Q3: 如何配置多个LLM服务器？

**A**: 创建 `config_local.py` 文件并添加：

```python
DEFAULT_SERVERS = [
    "http://server1:port/v1/chat/completions",
    "http://server2:port/v1/chat/completions"
]
```

系统会自动轮询调用这些服务器。

### Q4: 什么是整图确认和裁剪图确认？

**A**:
- **整图确认**：将整张图发送给LLM判断（适用于烟火检测等需要全局信息的场景）
- **裁剪图确认**：只将YOLO检测到的区域裁剪后发送给LLM（节省成本，适用于目标明确的场景）

可以通过 `--use-full-image-confirm` 或 `--no-use-full-image-confirm` 参数覆盖默认配置。

### Q5: YOLO11权重文件如何获取？

**A**: 需要自行训练或获取对应的权重文件，放在 `weights/` 目录下，并在 `config.py` 的 `YOLO_MODEL_PATHS` 中配置路径。

### Q6: 如何调试检测过程？

**A**: 在 `config.py` 中设置 `DEBUG_ROUND_ROBIN = True`，可以查看详细的LLM响应信息。

### Q7: config_local.py 和 config.py 的区别？

**A**:
- `config.py`：默认配置文件，会提交到Git
- `config_local.py`：本地配置文件，**不会**提交到Git（已在 `.gitignore` 中），用于存放敏感信息如内网IP、API密钥等

---

## 许可证

MIT License

---

## 联系方式

如有问题，请提交 Issue 或 Pull Request。


┌──────────────┐
│  摄像头图片   │
└──────┬───────┘
       │ base64编码
       ▼
┌──────────────┐
│  HTTP请求     │ ─→ Image + ExtendParams
└──────┬───────┘
       │
       ▼
┌──────────────┐
│  图片解码     │ ─→ numpy array (BGR)
└──────┬───────┘
       │
       ▼
┌──────────────┐     ┌──────────────┐
│  YOLO初筛    │ ─→  │  LLM确认     │
│  (可选)      │     │  (可选)       │
└──────┬───────┘     └──────┬───────┘
       │                     │
       └──────────┬──────────┘
                  ▼
       ┌──────────────┐
       │  结果格式化   │ ─→ [[x1,y1,x2,y2,conf,cls], ...]
       └──────┬───────┘
              │
              ▼
       ┌──────────────┐
       │  绘制检测框   │ ─→ base64图片
       └──────┬───────┘
              │
              ▼
       ┌──────────────┐
       │  JSON返回    │
       └──────────────┘

"""FastAPI服务器模块"""
import asyncio
import time
import traceback
from typing import Optional

from fastapi import FastAPI, Request
from utils.image import read_base64_image, image_to_base64, draw_detections
from core.base import model_registry
from core.detector import (
    detect_road_snow, detect_road_damage, detect_smoke_fire,
    detect_road_spill, detect_unlicensed_business,
    detect_illegal_umbrella, detect_outside_business, detect_exposed_garbage,
    detect_street_drying, detect_falling_water, detect_non_motor_vehicle,
    detect_manhole_damage, detect_ztc,
    detect_crowd_density, detect_fire_lane_occupied, detect_no_helmet,
    detect_materials_random_stack
)


# 全局配置（由main.py设置）
_config = {
    "detection_type": None,
    "conf": 0.5,
    "api_url": None,
    "model_name": "InternVL2.5-4B",
    "default_servers": [],
    "use_hybrid": False,  # 是否使用混合检测模式（YOLO+LLM）
    "yolo_only": False,  # 是否仅使用YOLO检测（不使用LLM）
    "yolo_conf": 0.25,  # YOLO置信度阈值
    "use_full_image_confirm": None,  # 是否使用整幅图进行LLM确认（None表示使用默认配置）
    "no_use_full_image_confirm": None,  # 是否明确不使用整幅图进行LLM确认
}

# 限流器
request_semaphore = None
pending_requests = 0


def init_rate_limiter(max_concurrent: int = 3, max_wait_time: int = 30):
    """初始化限流器"""
    global request_semaphore
    request_semaphore = asyncio.Semaphore(max_concurrent)
    print(f"限流器已初始化: 最大并发数 = {max_concurrent}, 最大等待时间 = {max_wait_time}s")


def set_config(detection_type: str, conf: float, api_url: Optional[str],
               model_name: str, default_servers: list, use_hybrid: bool = False, yolo_only: bool = False,
               yolo_conf: float = 0.25, use_full_image_confirm: Optional[bool] = None, no_use_full_image_confirm: Optional[bool] = None):
    """设置全局配置"""
    global _config
    _config.update({
        "detection_type": detection_type,
        "conf": conf,
        "api_url": api_url,
        "model_name": model_name,
        "default_servers": default_servers,
        "use_hybrid": use_hybrid,
        "yolo_only": yolo_only,
        "yolo_conf": yolo_conf,
        "use_full_image_confirm": use_full_image_confirm,
        "no_use_full_image_confirm": no_use_full_image_confirm,
    })


def get_server_list():
    """获取服务器列表"""
    if _config["api_url"] is None:
        return _config["default_servers"]
    else:
        return [_config["api_url"]]


def initialize_model():
    """初始化检测模型"""
    api_urls = get_server_list()

    # 确定use_full_image_confirm参数
    # 优先级: 显式指定 > 默认配置(在HybridDetectionModel内部处理)
    use_full_image_confirm = None
    if _config.get("use_full_image_confirm") is not None:
        use_full_image_confirm = True
    elif _config.get("no_use_full_image_confirm") is not None:
        use_full_image_confirm = False

    model_registry.update_model(
        _config["detection_type"],
        api_urls,
        _config["model_name"],
        use_hybrid=_config.get("use_hybrid", False),
        yolo_only=_config.get("yolo_only", False),
        yolo_conf_threshold=_config.get("yolo_conf", 0.25),
        use_full_image_confirm=use_full_image_confirm
    )


# 创建FastAPI应用
app = FastAPI()


@app.post("/api/detect")
async def detect(request: Request):
    """检测接口"""
    global pending_requests

    if request_semaphore is None:
        return {
            "code": 1,
            "result": None,
            "message": "服务器未正确初始化，请通过 HttpServer_LLM.py 启动"
        }

    try:
        # 尝试获取信号量，最多等待10秒
        await asyncio.wait_for(request_semaphore.acquire(), timeout=10.0)
    except asyncio.TimeoutError:
        # 服务繁忙时，返回"未检测到目标"，等同于正常检测但无结果
        # 这样上游摄像头不需要额外处理
        return {
            "code": 0,
            "result": {
                "image": "",
                "det": [[]]
            },
            "message": ""
        }

    # 获取信号量成功，开始处理请求
    pending_requests += 1
    wait_start = time.time()

    try:
        data = await request.json()
        image_str = data.get("Image")

        # 算法附加字段
        extend_params = data.get("ExtendParams", {})
        conf_threshold = extend_params.get("conf_threshold", _config["conf"])

        # 读取base64图像
        image = read_base64_image(image_str)
        if image is None:
            return {
                "code": 1,
                "result": None,
                "message": "图片解析失败"
            }
        extend_params["image_shape"] = image.shape

        # 从ExtendParams获取模型参数
        model_name = extend_params.get("model_name", _config["model_name"])

        # 检查是否需要更新模型
        api_urls = get_server_list()
        current_config = model_registry.get_config(_config["detection_type"])
        use_hybrid = _config.get("use_hybrid", False)
        yolo_conf = _config.get("yolo_conf", 0.25)

        if (current_config is None or
            current_config['model_name'] != model_name or
            current_config.get('use_hybrid', False) != use_hybrid or
            current_config.get('yolo_conf_threshold', 0.25) != yolo_conf):
            model_registry.update_model(
                _config["detection_type"],
                api_urls,
                model_name,
                use_hybrid=use_hybrid,
                yolo_conf_threshold=yolo_conf
            )

        # 根据检测类型执行检测
        detection_map = {
            "道路积雪": detect_road_snow,
            "道路破损": detect_road_damage,
            "烟火检测": detect_smoke_fire,
            "道路抛洒": detect_road_spill,
            "无照经营": detect_unlicensed_business,
            "违规撑伞": detect_illegal_umbrella,
            "店外经营": detect_outside_business,
            "暴露垃圾": detect_exposed_garbage,
            "沿街晾晒": detect_street_drying,
            "落水检测": detect_falling_water,
            "非机动车检测": detect_non_motor_vehicle,
            "渣土车检测": detect_ztc,
            "井盖破损": detect_manhole_damage,
            "人群密度估计": detect_crowd_density,
            "消防通道占用": detect_fire_lane_occupied,
            "未带安全帽检测": detect_no_helmet,
            "乱堆物堆料": detect_materials_random_stack,
        }

        detect_func = detection_map.get(_config["detection_type"])
        if detect_func is None:
            return {
                "code": 1,
                "result": None,
                "message": f"不支持的检测类型: {_config['detection_type']}"
            }

        det = detect_func(image, conf_threshold=conf_threshold)

        # 如果有检测结果，在图像上绘制检测框
        result_image_b64 = ""
        if det and len(det) > 0:
            # 统一格式：det 直接是二维列表 [[x1, y1, x2, y2, conf, cls], ...]
            draw_detections(image, det, color=(0, 255, 0), thickness=3)
            result_image_b64 = image_to_base64(image)

        # 返回结果
        return {
            "code": 0,
            "result": {
                "image": result_image_b64,
                "det": det
            },
            "message": ""
        }

    except Exception as e:
        traceback.print_exc()
        return {
            "code": 1,
            "result": None,
            "message": str(e)
        }
    finally:
        # 无论成功失败，都要释放信号量和更新统计
        pending_requests -= 1
        process_time = time.time() - wait_start
        if process_time > 1.0:
            print(f"[统计] 请求处理时间: {process_time:.2f}s, 当前并发: {pending_requests}")
        request_semaphore.release()

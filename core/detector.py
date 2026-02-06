"""检测器模块 - 提供统一的检测接口"""
from core.base import model_registry


def detect(detection_type, image, conf_threshold=0.5):
    """执行指定类型的检测。

    Args:
        detection_type: 检测类型（如"道路积雪"、"道路破损"等）
        image: OpenCV图像
        conf_threshold: 置信度阈值

    Returns:
        检测结果列表 [[[x1, y1, x2, y2, conf, cls], ...], ...]
        保持与原始model.predict()相同的返回格式
    """
    model = model_registry.get(detection_type)
    if model is None:
        print(f"{detection_type}模型未初始化")
        return []  # 返回空列表

    results = model.predict(image, conf_threshold=conf_threshold)
    return results if results else []  # 返回空列表而不是 [[]]


def detect_road_snow(image, conf_threshold=0.5):
    """道路积雪检测"""
    return detect("道路积雪", image, conf_threshold)


def detect_road_damage(image, conf_threshold=0.5):
    """道路破损检测"""
    return detect("道路破损", image, conf_threshold)


def detect_smoke_fire(image, conf_threshold=0.5):
    """烟火检测"""
    return detect("烟火检测", image, conf_threshold)


def detect_road_spill(image, conf_threshold=0.5):
    """道路抛洒检测"""
    return detect("道路抛洒", image, conf_threshold)


def detect_unlicensed_business(image, conf_threshold=0.5):
    """无照经营检测"""
    return detect("无照经营", image, conf_threshold)


def detect_illegal_umbrella(image, conf_threshold=0.5):
    """违规撑伞检测"""
    return detect("违规撑伞", image, conf_threshold)


def detect_outside_business(image, conf_threshold=0.5):
    """店外经营检测"""
    return detect("店外经营", image, conf_threshold)


def detect_exposed_garbage(image, conf_threshold=0.5):
    """暴露垃圾检测"""
    return detect("暴露垃圾", image, conf_threshold)


def detect_street_drying(image, conf_threshold=0.5):
    """沿街晾晒检测"""
    return detect("沿街晾晒", image, conf_threshold)


def detect_falling_water(image, conf_threshold=0.5):
    """落水检测"""
    return detect("落水检测", image, conf_threshold)


def detect_non_motor_vehicle(image, conf_threshold=0.5):
    """非机动车检测"""
    return detect("非机动车检测", image, conf_threshold)


def detect_ztc(image, conf_threshold=0.5):
    """渣土车检测"""
    return detect("渣土车检测", image, conf_threshold)


def detect_manhole_damage(image, conf_threshold=0.5):
    """井盖破损检测"""
    return detect("井盖破损", image, conf_threshold)


def detect_crowd_density(image, conf_threshold=0.5):
    """人群密度估计检测"""
    return detect("人群密度估计", image, conf_threshold)


def detect_fire_lane_occupied(image, conf_threshold=0.5):
    """消防通道占用检测"""
    return detect("消防通道占用", image, conf_threshold)


def detect_no_helmet(image, conf_threshold=0.5):
    """未带安全帽检测"""
    return detect("未带安全帽检测", image, conf_threshold)


def detect_materials_random_stack(image, conf_threshold=0.5):
    """乱堆物堆料检测"""
    return detect("乱堆物堆料", image, conf_threshold)

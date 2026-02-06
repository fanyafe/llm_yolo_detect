"""图像处理工具模块"""
import base64
import re

import cv2
import numpy as np


def read_base64_image(data):
    """从Base64编码的图像数据中读取图像并返回OpenCV图像对象。

    Args:
        data: 包含Base64编码图像数据的字符串。

    Returns:
        读取到的图像，如果读取失败则返回None。
    """
    try:
        image_bytes = base64.b64decode(re.sub('^data:image/.+;base64,', '', data))
        img = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
        return img
    except:
        return None


def image_to_base64(image):
    """将图像转换为Base64编码字符串。

    Args:
        image: 要转换的图像，OpenCV图像对象。

    Returns:
        Base64编码的表示图像的字符串。
    """
    base64_bytes_str = cv2.imencode('.jpg', image)[1].tobytes()
    img_b64 = "data:image/jpeg;base64," + base64.b64encode(base64_bytes_str).decode('utf8')
    return img_b64


def resize_image_for_llm(image, max_size: int = 1280) -> str:
    """为LLM检测缩放图片 - 仅改变尺寸，不降低画质。

    Args:
        image: OpenCV图像 (numpy array)
        max_size: 缩放后的最大边长，默认1280

    Returns:
        base64编码的缩放图片（保持最高画质）
    """
    h, w = image.shape[:2]

    # 如果图片已经小于目标尺寸，直接返回原图（不压缩）
    if max(h, w) <= max_size:
        _, buffer = cv2.imencode('.png', image)  # 使用PNG保持最高画质
        return base64.b64encode(buffer.tobytes()).decode('utf-8')

    # 计算缩放比例，保持宽高比
    scale = max_size / max(h, w)
    new_w = int(w * scale)
    new_h = int(h * scale)

    # 使用INTER_AREA插值（最适合缩小）
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # 使用PNG编码保持最高画质（无损压缩）
    _, buffer = cv2.imencode('.png', resized)

    return base64.b64encode(buffer.tobytes()).decode('utf-8')


def compress_image_for_llm(image, max_size: int = 1280, quality: int = 85) -> str:
    """为LLM检测压缩图片 - 专为2560×1440等大图片优化。

    Args:
        image: OpenCV图像 (numpy array)
        max_size: 压缩后的最大边长，默认1280
        quality: JPEG压缩质量，默认85

    Returns:
        base64编码的压缩图片
    """
    h, w = image.shape[:2]

    # 如果图片已经小于目标尺寸，直接返回原图
    if max(h, w) <= max_size:
        _, buffer = cv2.imencode('.jpg', image, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        return base64.b64encode(buffer.tobytes()).decode('utf-8')

    # 计算缩放比例，保持宽高比
    scale = max_size / max(h, w)
    new_w = int(w * scale)
    new_h = int(h * scale)

    # 使用INTER_AREA插值（最适合缩小）
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # 编码为JPEG
    _, buffer = cv2.imencode('.jpg', resized, [int(cv2.IMWRITE_JPEG_QUALITY), quality])

    return base64.b64encode(buffer.tobytes()).decode('utf-8')


def draw_detections(image, detections, color=(0, 255, 0), thickness=2):
    """在图像上绘制检测框。

    Args:
        image: OpenCV图像 (numpy array)
        detections: 检测结果列表 [[x1, y1, x2, y2, conf, cls], ...]
        color: 框的颜色 (B, G, R)，默认绿色
        thickness: 框的线宽，默认2

    Returns:
        绘制了检测框的图像（会修改原图）
    """
    if not detections or len(detections) == 0:
        return image

    for det in detections:
        # 确保det是列表或元组类型，并且长度至少为6
        if not isinstance(det, (list, tuple)) or len(det) < 6:
            continue

        x1, y1, x2, y2, conf, cls = det[:6]  # 只取前6个元素

        # 绘制矩形框
        cv2.rectangle(image, (int(x1), int(y1)), (int(x2), int(y2)), color, thickness)

        # 可选：添加标签
        label = f"{int(cls)}: {conf:.2f}"
        label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(image, (int(x1), int(y1) - label_size[1] - 5),
                     (int(x1) + label_size[0], int(y1)), color, -1)
        cv2.putText(image, label, (int(x1), int(y1) - 5),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

    return image

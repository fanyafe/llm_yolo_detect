"""核心检测模块 - 基类"""
import json
import base64
import requests
import os

from utils.image import resize_image_for_llm, compress_image_for_llm
from config import (
    PROMPTS, CLASS_IDS, USE_LOSSLESS_COMPRESSION, MAX_IMAGE_SIZE,
    JPEG_QUALITY, DEBUG_ROUND_ROBIN, API_TYPE, YOLO_MODEL_PATHS, YOLO_COCO_CLASS_IDS
)


class BaseDetectionModel:
    """检测模型基类"""

    def __init__(self, detection_type, api_urls=None, model_name="InternVL2.5-4B"):
        """初始化检测模型。

        Args:
            detection_type: 检测类型（如"道路积雪"、"道路破损"等）
            api_urls: API地址列表，用于轮询
            model_name: 模型名称
        """
        self.detection_type = detection_type
        self.api_urls = api_urls or []
        self.current_index = 0
        self.model_name = model_name
        self.prompt = PROMPTS.get(detection_type, "")
        self.class_id = CLASS_IDS.get(detection_type, 0)

    def _get_next_server(self):
        """获取下一个服务器（轮询）"""
        if not self.api_urls:
            return None
        server = self.api_urls[self.current_index]
        self.current_index = (self.current_index + 1) % len(self.api_urls)
        return server

    def _detect_api_type(self, api_url):
        """检测API类型"""
        if API_TYPE != "auto":
            return API_TYPE

        # 根据URL特征自动识别
        if "/api/generate" in api_url or "/api/chat" in api_url:
            return "ollama"
        elif "/v1/chat/completions" in api_url:
            return "openai"
        else:
            # 默认使用OpenAI格式
            return "openai"

    def _encode_image(self, image):
        """编码图像为base64格式。

        Args:
            image: OpenCV图像

        Returns:
            data URL格式的base64字符串
        """
        if USE_LOSSLESS_COMPRESSION:
            compressed_base64 = resize_image_for_llm(image, max_size=MAX_IMAGE_SIZE)
            return f"data:image/png;base64,{compressed_base64}"
        else:
            compressed_base64 = compress_image_for_llm(image, max_size=MAX_IMAGE_SIZE, quality=JPEG_QUALITY)
            return f"data:image/jpeg;base64,{compressed_base64}"

    def predict(self, image, conf_threshold=0.5, **kwargs):
        """执行检测。

        Args:
            image: OpenCV图像格式 (numpy array)
            conf_threshold: 置信度阈值（大模型不适用，但保持参数一致性）

        Returns:
            检测结果列表，格式与YOLO保持一致 [[[x1, y1, x2, y2, conf, cls], ...], ...]
            检测到目标返回整个图像作为检测框，未检测到返回空列表
        """
        try:
            api_url = self._get_next_server()

            # 轮询日志 - 显示使用的服务器（仅调试模式）
            if DEBUG_ROUND_ROBIN:
                print(f"[轮询] {self.detection_type}: 使用服务器 {api_url}")

            if not api_url:
                print(f"{self.detection_type}: 未配置API服务器")
                return []  # 返回空列表

            # 检测API类型
            api_type = self._detect_api_type(api_url)

            # 根据API类型选择不同的请求方式
            if api_type == "ollama":
                return self._predict_ollama(image, api_url)
            else:
                return self._predict_openai(image, api_url)

        except Exception as e:
            print(f"{self.detection_type}检测失败: {str(e)}")
            return []  # 返回空列表

    def _predict_openai(self, image, api_url):
        """使用OpenAI兼容格式的API进行检测"""
        img_base64 = self._encode_image(image)

        payload = {
            "model": self.model_name,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": self.prompt},
                        {"type": "image_url", "image_url": {"url": img_base64}}
                    ]
                }
            ],
            "temperature": 0.0,
            "max_tokens": 10
        }

        response = requests.post(
            api_url,
            headers={"Content-Type": "application/json"},
            data=json.dumps(payload),
            timeout=30
        )
        response.raise_for_status()

        result = response.json()
        raw_content = result["choices"][0]["message"]["content"].strip()

        # 移除标点符号和空格
        status = raw_content.strip()
        status = status.replace('。', '').replace('，', '').replace(',', '').replace('.', '').replace(' ', '')

        h, w = image.shape[:2]
        if status == "存在":
            return [[0, 0, w, h, 0.9, self.class_id]]  # 统一格式：二维列表
        else:
            return []  # 返回空列表而不是 [[]]

    def _predict_ollama(self, image, api_url):
        """使用Ollama格式的API进行检测"""
        # 获取纯base64编码（不含data:image前缀）
        if USE_LOSSLESS_COMPRESSION:
            img_base64 = resize_image_for_llm(image, max_size=MAX_IMAGE_SIZE)
        else:
            img_base64 = compress_image_for_llm(image, max_size=MAX_IMAGE_SIZE, quality=JPEG_QUALITY)

        payload = {
            "model": self.model_name,
            "prompt": self.prompt,
            "images": [img_base64],
            "stream": False,
            "options": {
                "temperature": 0.0,
                "num_predict": 100  # 增加到100，避免输出被截断
            }
        }

        response = requests.post(
            api_url,
            headers={"Content-Type": "application/json"},
            data=json.dumps(payload),
            timeout=120  # 增加超时时间到120秒
        )

        # 检查HTTP状态码
        if response.status_code != 200:
            print(f"{self.detection_type} API返回错误状态码: {response.status_code}")
            print(f"响应内容: {response.text[:200]}")
            return []  # 返回空列表

        result = response.json()
        raw_content = result.get("response", "").strip()

        # 如果响应为空，可能是模型处理失败
        if not raw_content:
            print(f"{self.detection_type} 警告: 模型返回空响应")
            return []  # 返回空列表

        # 调试输出（仅在DEBUG模式开启时显示）
        if DEBUG_ROUND_ROBIN:
            print(f"[调试] {self.detection_type} 模型原始输出: '{raw_content}'")
            print(f"[调试] 输出长度: {len(raw_content)}")

        # 移除标点符号和空格
        status = raw_content.strip()
        status = status.replace('。', '').replace('，', '').replace(',', '').replace('.', '').replace(' ', '')

        # 调试输出（仅在DEBUG模式开启时显示）
        if DEBUG_ROUND_ROBIN:
            print(f"[调试] 处理后状态: '{status}'")
            print(f"[调试] 是否匹配'存在': {status == '存在'}")

        h, w = image.shape[:2]
        if status == "存在":
            return [[0, 0, w, h, 0.9, self.class_id]]  # 统一格式：二维列表
        else:
            return []  # 返回空列表而不是 [[]]


class YOLO11DetectionModel:
    """YOLO11检测模型"""

    def __init__(self, detection_type, model_path=None, conf_threshold=0.25):
        """初始化YOLO11检测模型。

        Args:
            detection_type: 检测类型
            model_path: 模型路径，如果为None则从配置中获取
            conf_threshold: YOLO检测置信度阈值
        """
        from ultralytics import YOLO

        self.detection_type = detection_type
        self.class_id = CLASS_IDS.get(detection_type, 0)
        self.conf_threshold = conf_threshold

        # 获取模型路径
        if model_path is None:
            model_path = YOLO_MODEL_PATHS.get(detection_type)

        # 转换为绝对路径
        if model_path and not os.path.isabs(model_path):
            # 获取项目根目录（core目录的父目录）
            current_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            model_path = os.path.join(current_dir, model_path)
            if DEBUG_ROUND_ROBIN:  # 仅在调试模式打印
                print(f"转换为绝对路径: {model_path}")

        if DEBUG_ROUND_ROBIN:  # 仅在调试模式打印
            print(f"检查模型路径: {model_path}")
            print(f"文件是否存在: {os.path.exists(model_path) if model_path else 'None'}")

        if model_path and os.path.exists(model_path):
            self.model = YOLO(model_path)
            print(f"YOLO11模型加载成功: {model_path}")
        else:
            self.model = None
            print(f"警告: YOLO11模型文件不存在: {model_path}")

        # 获取该检测类型对应的COCO类别ID（用于过滤YOLO检测结果）
        self.coco_class_ids = YOLO_COCO_CLASS_IDS.get(detection_type, ())
        if self.coco_class_ids:
            print(f"{detection_type} 对应的COCO类别ID: {self.coco_class_ids}")
        else:
            print(f"警告: {detection_type} 未配置COCO类别ID，将返回所有YOLO检测结果")

    def predict(self, image, conf_threshold=None):
        """执行YOLO11检测。

        Args:
            image: OpenCV图像格式 (numpy array)
            conf_threshold: 置信度阈值，如果为None则使用初始化时的阈值

        Returns:
            检测结果列表，格式与YOLO保持一致 [[x1, y1, x2, y2, conf, cls], ...]
        """
        if self.model is None:
            return []

        if conf_threshold is None:
            conf_threshold = self.conf_threshold

        try:
            results = self.model(image, conf=conf_threshold, verbose=False)

            detections = []
            for result in results:
                boxes = result.boxes
                if boxes is not None:
                    for box in boxes:
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        conf = float(box.conf[0].cpu().numpy())
                        coco_cls_id = int(box.cls[0].cpu().numpy())

                        # 转换为整数坐标
                        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

                        # 根据配置的COCO类别ID进行过滤
                        # 如果配置了类别ID，只返回属于这些类别的检测结果
                        # 如果未配置类别ID（空元组），返回所有检测结果
                        if self.coco_class_ids and coco_cls_id not in self.coco_class_ids:
                            continue

                        # YOLO检测模式：使用COCO类别ID（画框时显示的ID）
                        # 纯LLM检测模式才使用CLASS_IDS中的业务类别ID
                        detections.append([x1, y1, x2, y2, conf, coco_cls_id])

            return detections

        except Exception as e:
            print(f"YOLO11检测失败: {str(e)}")
            return []


class HybridDetectionModel(BaseDetectionModel):
    """YOLO11 + LLM 混合检测模型

    先使用YOLO11进行快速初筛，对检测到的目标框，
    再使用LLM进行二次确认，最终返回确认后的检测框。
    """

    def __init__(self, detection_type, yolo_model_path=None, api_urls=None, model_name="InternVL2.5-4B",
                 yolo_conf_threshold=0.25, use_full_image_confirm=None):
        """初始化混合检测模型。

        Args:
            detection_type: 检测类型
            yolo_model_path: YOLO模型路径
            api_urls: LLM API地址列表
            model_name: LLM模型名称
            yolo_conf_threshold: YOLO检测置信度阈值
            use_full_image_confirm: 是否使用整幅图进行LLM确认（None表示使用默认配置）
        """
        super().__init__(detection_type, api_urls, model_name)

        # 初始化YOLO11模型
        self.yolo_model = YOLO11DetectionModel(detection_type, yolo_model_path, yolo_conf_threshold)

        # 确定是否使用整幅图进行LLM确认
        # 优先级: 显式指定 > config.py默认配置 > False（使用裁剪图）
        if use_full_image_confirm is not None:
            self.use_full_image_confirm = use_full_image_confirm
        else:
            # 从config导入默认配置
            from config import USE_FULL_IMAGE_CONFIRM_DEFAULTS
            self.use_full_image_confirm = USE_FULL_IMAGE_CONFIRM_DEFAULTS.get(detection_type, False)

        if self.yolo_model.model is None:
            print(f"警告: {detection_type} YOLO11模型未加载，将使用纯LLM检测模式")

    def predict(self, image, conf_threshold=0.5, **kwargs):
        """执行混合检测。

        Args:
            image: OpenCV图像格式 (numpy array)
            conf_threshold: 置信度阈值（用于YOLO初筛）

        Returns:
            检测结果列表，格式与YOLO保持一致 [[[x1, y1, x2, y2, conf, cls], ...], ...]
        """
        # 如果YOLO模型未加载，回退到纯LLM模式
        if self.yolo_model.model is None:
            return super().predict(image, conf_threshold)

        try:
            # 1. 使用YOLO11进行初筛
            yolo_detections = self.yolo_model.predict(image, conf_threshold)

            if not yolo_detections:
                # YOLO未检测到任何目标
                return []  # 统一格式：返回空列表

            # 2. 根据配置选择LLM确认策略
            if self.use_full_image_confirm:
                # 使用整幅图进行LLM确认（适用于烟火检测等场景）
                # 只要YOLO检测到目标，就用整幅图让LLM确认一次
                if self._llm_confirm(image):
                    # LLM确认存在目标，返回所有YOLO检测结果（已经是一维列表）
                    return yolo_detections
                else:
                    # LLM确认不存在目标，返回空
                    return []  # 统一格式：返回空列表
            else:
                # 对每个YOLO检测框裁剪后逐个确认
                confirmed_detections = []
                h, w = image.shape[:2]

                for detection in yolo_detections:
                    x1, y1, x2, y2, conf, cls = detection

                    # 边界检查，防止裁剪越界
                    x1 = max(0, x1)
                    y1 = max(0, y1)
                    x2 = min(w, x2)
                    y2 = min(h, y2)

                    # 裁剪检测框区域
                    crop_img = image[y1:y2, x1:x2]

                    # 如果裁剪区域太小，跳过LLM确认
                    if crop_img.shape[0] < 10 or crop_img.shape[1] < 10:
                        continue

                    # 使用LLM确认
                    if self._llm_confirm(crop_img):
                        confirmed_detections.append([x1, y1, x2, y2, conf, cls])

                return confirmed_detections if confirmed_detections else []  # 统一格式

        except Exception as e:
            print(f"混合检测失败: {str(e)}")
            # 出错时回退到纯LLM模式
            return super().predict(image, conf_threshold)

    def _llm_confirm(self, crop_image):
        """使用LLM确认裁剪图像中是否包含目标。

        Args:
            crop_image: 裁剪后的图像

        Returns:
            bool: True表示确认存在目标，False表示不存在
        """
        try:
            api_url = self._get_next_server()

            if not api_url:
                print(f"{self.detection_type}: 未配置API服务器")
                return False

            # 检测API类型
            api_type = self._detect_api_type(api_url)

            # 根据API类型选择不同的请求方式
            if api_type == "ollama":
                return self._llm_confirm_ollama(crop_image, api_url)
            else:
                return self._llm_confirm_openai(crop_image, api_url)

        except Exception as e:
            print(f"LLM确认失败: {str(e)}")
            return False

    def _llm_confirm_openai(self, crop_image, api_url):
        """使用OpenAI兼容格式的API进行确认"""
        img_base64 = self._encode_image(crop_image)

        payload = {
            "model": self.model_name,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": self.prompt},
                        {"type": "image_url", "image_url": {"url": img_base64}}
                    ]
                }
            ],
            "temperature": 0.0,
            "max_tokens": 10
        }

        response = requests.post(
            api_url,
            headers={"Content-Type": "application/json"},
            data=json.dumps(payload),
            timeout=30
        )
        response.raise_for_status()

        result = response.json()
        raw_content = result["choices"][0]["message"]["content"].strip()

        # 移除标点符号和空格
        status = raw_content.strip()
        status = status.replace('。', '').replace('，', '').replace(',', '').replace('.', '').replace(' ', '')

        return status == "存在"

    def _llm_confirm_ollama(self, crop_image, api_url):
        """使用Ollama格式的API进行确认"""
        # 获取纯base64编码（不含data:image前缀）
        if USE_LOSSLESS_COMPRESSION:
            img_base64 = resize_image_for_llm(crop_image, max_size=MAX_IMAGE_SIZE)
        else:
            img_base64 = compress_image_for_llm(crop_image, max_size=MAX_IMAGE_SIZE, quality=JPEG_QUALITY)

        payload = {
            "model": self.model_name,
            "prompt": self.prompt,
            "images": [img_base64],
            "stream": False,
            "options": {
                "temperature": 0.0,
                "num_predict": 100
            }
        }

        response = requests.post(
            api_url,
            headers={"Content-Type": "application/json"},
            data=json.dumps(payload),
            timeout=120
        )

        if response.status_code != 200:
            print(f"{self.detection_type} API返回错误状态码: {response.status_code}")
            return False

        result = response.json()
        raw_content = result.get("response", "").strip()

        if not raw_content:
            return False

        # 移除标点符号和空格
        status = raw_content.strip()
        status = status.replace('。', '').replace('，', '').replace(',', '').replace('.', '').replace(' ', '')

        return status == "存在"


class CrowdDensityModel:
    """人群密度估计模型 - 基于YOLO11检测人数并判断是否密集"""

    def __init__(self, detection_type, api_urls=None, model_name=None,
                 density_threshold=None):
        """初始化人群密度估计模型。

        Args:
            detection_type: 检测类型
            api_urls: 保留参数（未使用，保持接口兼容）
            model_name: 保留参数（未使用，保持接口兼容）
            density_threshold: 密度阈值（人数），默认使用配置中的CROWD_DENSITY_THRESHOLD
        """
        self.detection_type = detection_type
        self.class_id = CLASS_IDS.get(detection_type, 0)
        # 导入配置
        from config import CROWD_DENSITY_THRESHOLD
        self.density_threshold = density_threshold or CROWD_DENSITY_THRESHOLD

        # 使用YOLO11检测模型（person.pt是YOLO11权重）
        model_path = YOLO_MODEL_PATHS.get(detection_type)
        if model_path and not os.path.isabs(model_path):
            current_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            model_path = os.path.join(current_dir, model_path)

        if model_path and os.path.exists(model_path):
            self.yolo_model = YOLO11DetectionModel(detection_type, model_path)
            print(f"人群密度估计模型初始化成功，阈值: {self.density_threshold}人")
        else:
            self.yolo_model = None
            print(f"警告: 人群密度估计模型文件不存在: {model_path}")

    def predict(self, image, conf_threshold=0.5, **kwargs):
        """执行人群密度估计。

        Args:
            image: OpenCV图像格式 (numpy array)
            conf_threshold: 置信度阈值（用于YOLO检测）
            **kwargs: 其他参数（保持接口兼容）

        Returns:
            如果人数达到阈值，返回所有检测框 [[x1, y1, x2, y2, conf, cls], ...]
            否则返回空列表 []
        """
        if self.yolo_model is None:
            print("YOLO模型未加载，无法进行人群密度估计")
            return []

        try:
            # 使用YOLO检测人
            detections = self.yolo_model.predict(image, conf_threshold=conf_threshold or 0.25)

            # 统计检测到的人数
            person_count = len(detections)

            if DEBUG_ROUND_ROBIN:
                print(f"检测到 {person_count} 人，阈值: {self.density_threshold}")

            # 判断是否达到密集人群阈值
            if person_count >= self.density_threshold:
                if DEBUG_ROUND_ROBIN:
                    print(f"✓ 检测到密集人群（{person_count} >= {self.density_threshold}）")
                return detections
            else:
                if DEBUG_ROUND_ROBIN:
                    print(f"✗ 未达到密集人群标准（{person_count} < {self.density_threshold}）")
                return []

        except Exception as e:
            print(f"人群密度估计失败: {str(e)}")
            return []


class DetectionModelRegistry:
    """检测模型注册管理类"""

    def __init__(self):
        self._models = {}

    def register(self, detection_type, api_urls, model_name, use_hybrid=False, yolo_only=False, yolo_conf_threshold=0.25, use_full_image_confirm=None):
        """注册模型实例

        Args:
            detection_type: 检测类型
            api_urls: LLM API地址列表
            model_name: LLM模型名称
            use_hybrid: 是否使用混合检测模式（YOLO+LLM）
            yolo_only: 是否仅使用YOLO检测（不使用LLM）
            yolo_conf_threshold: YOLO置信度阈值
            use_full_image_confirm: 是否使用整幅图进行LLM确认（None表示使用默认配置）
        """
        if yolo_only:
            # 仅使用YOLO11检测
            yolo_path = YOLO_MODEL_PATHS.get(detection_type)
            # 特殊处理：人群密度估计使用专门的CrowdDensityModel
            if detection_type == "人群密度估计":
                model_instance = CrowdDensityModel(detection_type, api_urls, model_name)
            else:
                model_instance = YOLO11DetectionModel(detection_type, yolo_path, yolo_conf_threshold)
            config = {
                'api_urls': api_urls,
                'model_name': model_name,
                'use_hybrid': False,
                'yolo_only': True,
                'yolo_conf_threshold': yolo_conf_threshold
            }
            print(f"注册{detection_type}纯YOLO11检测模型")
        elif use_hybrid:
            # 使用混合检测模式
            yolo_path = YOLO_MODEL_PATHS.get(detection_type)
            model_instance = HybridDetectionModel(
                detection_type, yolo_path, api_urls, model_name, yolo_conf_threshold, use_full_image_confirm
            )
            config = {
                'api_urls': api_urls,
                'model_name': model_name,
                'use_hybrid': True,
                'yolo_only': False,
                'yolo_conf_threshold': yolo_conf_threshold,
                'use_full_image_confirm': use_full_image_confirm
            }
            print(f"注册{detection_type}混合检测模型（YOLO11+LLM）")
        else:
            # 使用纯LLM检测模式
            model_instance = BaseDetectionModel(detection_type, api_urls, model_name)
            config = {
                'api_urls': api_urls,
                'model_name': model_name,
                'use_hybrid': False,
                'yolo_only': False
            }

        self._models[detection_type] = {
            'model': model_instance,
            'config': config
        }

    def get(self, detection_type):
        """获取模型实例"""
        if detection_type not in self._models:
            return None
        return self._models[detection_type]['model']

    def get_config(self, detection_type):
        """获取模型配置"""
        if detection_type not in self._models:
            return None
        return self._models[detection_type]['config']

    def update_model(self, detection_type, api_urls, model_name, use_hybrid=False, yolo_only=False, yolo_conf_threshold=0.25, use_full_image_confirm=None):
        """更新模型实例

        Args:
            detection_type: 检测类型
            api_urls: LLM API地址列表
            model_name: LLM模型名称
            use_hybrid: 是否使用混合检测模式
            yolo_only: 是否仅使用YOLO检测（不使用LLM）
            yolo_conf_threshold: YOLO置信度阈值
            use_full_image_confirm: 是否使用整幅图进行LLM确认（None表示使用默认配置）
        """
        if detection_type in self._models:
            old_config = self._models[detection_type]['config']
            # 检查配置是否发生变化
            if (old_config['model_name'] == model_name and
                old_config['api_urls'] == api_urls and
                old_config.get('use_hybrid', False) == use_hybrid and
                old_config.get('yolo_only', False) == yolo_only and
                old_config.get('yolo_conf_threshold', 0.25) == yolo_conf_threshold and
                old_config.get('use_full_image_confirm') == use_full_image_confirm):
                return  # 配置未变化，无需更新

        self.register(detection_type, api_urls, model_name, use_hybrid, yolo_only, yolo_conf_threshold, use_full_image_confirm)

        if yolo_only:
            mode_str = "纯YOLO11检测"
        elif use_hybrid:
            mode_str = "混合检测（YOLO11+LLM）"
        else:
            mode_str = "纯LLM检测"
        print(f"更新{detection_type}检测模型 ({mode_str}): {api_urls} - {model_name}")

    def has_model(self, detection_type):
        """检查是否已注册模型"""
        return detection_type in self._models


# 全局模型注册表
model_registry = DetectionModelRegistry()

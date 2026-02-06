import base64
import os
import time
from datetime import datetime

import cv2
import numpy as np
import requests
import json
from utils.image import image_to_base64, read_base64_image
import argparse

# 文件夹路径映射
folder_mapping = {
    1: "test_images/1",
    2: "test_images/2",
    3: "test_images/3",
    4: "test_images/4",
    5: "test_images/5",
    6: "test_images/6",
    7: "test_images/7",
    8: "test_images/8",
    9: "test_images/9"
}

# 创建解析对象
parser = argparse.ArgumentParser(description='Process images in a specified directory')
parser.add_argument('folder_number', type=int, choices=folder_mapping.keys(), help='Folder number to process (1: test_images/1, 2: test_images)')
parser.add_argument('--server', type=str, default="xxxxxxx", help='Server address (default: xxxxxxxxx)')
parser.add_argument('--port', type=int, default=5000, help='Server port (default: 5000)')
parser.add_argument('--conf', type=float, default=0.5, help='Confidence threshold (default: 0.5)')
parser.add_argument('--no-display', action="store_true", help='不显示检测结果图像（用于无 GUI 环境）')
args = parser.parse_args()
selected_folder = folder_mapping[args.folder_number] # 选定的文件夹路径
base_dir = selected_folder

# 构建服务器 URL
server_url = f"http://{args.server}:{args.port}/api/detect"

# 创建输出文件夹
output_dir = "detection_results"
if not os.path.exists(output_dir):
    os.makedirs(output_dir)
    print(f"📁 已创建输出文件夹: {output_dir}")

print(f"🔗 服务器地址: {server_url}")
print(f"📁 测试文件夹: {base_dir}")
print(f"💾 结果保存到: {output_dir}\n")

# 遍历文件夹中的图像
image_count = 0
for filename in os.listdir(base_dir):
    # 仅处理图像文件
    if not filename.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tiff')):
        continue
    
    image_path = os.path.join(base_dir, filename)
    if not os.path.isfile(image_path):
        continue
    
    image_count += 1
    print(f"[{image_count}] 处理图像: {filename}")

    # 读取图像并转换成base64格式
    image = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        print(f"    ❌ 无法读取图像，跳过\n")
        continue
    
    h, w = image.shape[:2]
    print(f"    📐 尺寸: {w}×{h}")
    
    image_b64 = image_to_base64(image)

    # 准备要发送的JSON数据
    payload = json.dumps({
        "Image": image_b64,
        "Areas": [
            [
                {
                    "x": 0,
                    "y": 0
                },
                {
                    "x": 0,
                    "y": h
                },
                {
                    "x": w,
                    "y": h
                },
                {
                    "x": w,
                    "y": 0
                }
            ]

        ],
        "ExtendParams": {
            "person_num": 1,
            "draw_transparent_polygon": True,
            "draw_boxes": True,
            "road_water_level": 4,
            "conf_threshold": args.conf,
            "iou_threshold": 0.5,
        }
    })

    # 发送HTTP POST请求到指定地址
    headers = {
        'Content-Type': 'application/json'
    }
    try:
        start_time = time.time()
        print(f"    📡 发送请求中...")
        response = requests.post(server_url, headers=headers, data=payload, timeout=150)  # 增加到150秒
        elapsed = time.time() - start_time
        
        print(f"    ⏱️ 响应时间: {elapsed:.2f}s")
        print(f"    HTTP 状态码: {response.status_code}")
        print(f"    响应长度: {len(response.content)} 字节")
        
        if response.status_code != 200:
            print(f"    ❌ HTTP 错误: {response.status_code}")
            print(f"    响应内容: {response.text[:500]}\n")
            continue
        
        # 检查响应是否为空
        if not response.content:
            print(f"    ❌ 错误: 服务器返回空响应")
            print(f"    可能原因:")
            print(f"      1. 服务器崩溃或没有正确启动")
            print(f"      2. 网络连接中断")
            print(f"      3. 服务器端出现异常\n")
            continue
        
        # 安全地解析 JSON
        try:
            result = response.json()
            print(f"    ✅ 成功解析 JSON 响应")
        except json.JSONDecodeError as je:
            print(f"    ❌ JSON 解析错误: {str(je)}")
            print(f"    原始响应 (前 500 字符): {response.text[:500]}\n")
            continue
        
        if result is None:
            print(f"    ❌ 服务器返回 None")
            print(f"    原始响应: {response.text[:500]}\n")
            continue
        
        # 检查 API 响应
        if not isinstance(result, dict):
            print(f"    ❌ 错误: 响应不是字典类型，而是 {type(result)}")
            print(f"    原始响应: {str(result)[:500]}\n")
            continue
        
        if result.get("code") != 0:
            print(f"    ❌ API 错误: {result.get('message', '未知错误')}")
            print(f"    完整响应: {json.dumps(result, ensure_ascii=False)[:500]}\n")
            continue
        
        # 获取检测结果
        detection_result = result.get("result", {})
        detections = detection_result.get("det", [])
        base64_image = detection_result.get("image", "")
        
        print(f"    ✅ 检测完成: 找到 {len(detections)} 个目标")
        
        # 打印检测结果
        if detections:
            for idx, det in enumerate(detections, 1):
                if len(det) >= 6:
                    x1, y1, x2, y2, conf, cls = det[:6]
                    print(f"       [{idx}] 坐标: ({x1:.0f}, {y1:.0f}, {x2:.0f}, {y2:.0f}) | 置信度: {conf:.3f} | 类别: {int(cls)}")
        
        # 显示和保存结果图像
        if base64_image:
            try:
                result_image = read_base64_image(base64_image)
                # 生成输出文件名（包含时间戳避免重名）
                name_without_ext = os.path.splitext(filename)[0]
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                result_filename = f"{name_without_ext}_result_{timestamp}.jpg"
                result_path = os.path.join(output_dir, result_filename)

                cv2.imwrite(result_path, result_image)
                print(f"    💾 结果已保存到: {result_path}")

                # 显示结果（可选，在 Linux 服务器上可能无法显示）
                if not args.no_display:
                    try:
                        cv2.imshow("检测结果", result_image)
                        cv2.waitKey(1000)  # 显示 1 秒后自动关闭
                        cv2.destroyAllWindows()
                    except Exception as e:
                        print(f"    ⚠️ 显示图像失败（可能是无 GUI 环境）")
                        print(f"       提示：使用 --no-display 参数跳过显示")

            except Exception as e:
                print(f"    ⚠️ 保存结果图像失败: {e}")
        else:
            print(f"    ℹ️ 未检测到目标，不保存结果图像")

        # 等待一段时间，避免GPU过载
        time.sleep(1)  # 每张图片之间间隔1秒

        print()
    
    except requests.exceptions.ConnectionError as e:
        print(f"    ❌ 连接错误: 无法连接到服务器")
        print(f"    请确保服务器已启动: python HttpServer.py --name 渣土车检测 --port {args.port} --device cuda:5 --conf 0.5\n")
        break
    except requests.exceptions.Timeout:
        print(f"    ❌ 超时: 服务器响应超时\n")
        continue
    except Exception as e:
        print(f"    ❌ 错误: {e}\n")
        continue

print(f"\n✨ 测试完成! 处理了 {image_count} 张图像")



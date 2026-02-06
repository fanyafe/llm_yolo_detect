"""HTTP服务器 - LLM检测服务"""
import argparse
import sys

import uvicorn

from config import DEFAULT_SERVERS, DETECTION_TYPES
from server.app import app, init_rate_limiter, initialize_model, set_config


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="FASTAPI HTTP SERVER - LLM检测服务")
    parser.add_argument("--port", default=5000, type=int, help="端口号")
    parser.add_argument("--name", type=str, required=True, help="算法名称")
    parser.add_argument("--conf", type=float, default=0.5, help="检测阈值")
    parser.add_argument("--api-url", type=str, default=None, help="大模型API地址")
    parser.add_argument("--model-name", type=str, default="InternVL2.5-4B", help="大模型名称")
    parser.add_argument("--max-concurrent", type=int, default=3, help="最大并发请求数")
    parser.add_argument("--request-timeout", type=int, default=120, help="单个请求最大等待时间(秒)")
    parser.add_argument("--use-hybrid", action="store_true", help="启用YOLO11+LLM混合检测模式")
    parser.add_argument("--yolo-only", action="store_true", help="仅使用YOLO11检测（不使用LLM）")
    parser.add_argument("--yolo-conf", type=float, default=0.25, help="YOLO11检测置信度阈值")
    parser.add_argument("--use-full-image-confirm", action="store_true", default=None, help="使用整幅图进行LLM确认（适用于烟火检测等场景）")
    parser.add_argument("--no-use-full-image-confirm", action="store_true", default=None, help="不使用整幅图进行LLM确认（使用裁剪图）")
    args = parser.parse_args()

    # 验证参数
    if args.name not in DETECTION_TYPES:
        print(f"错误：不支持的算法名称 '{args.name}'")
        print(f"请选择以下之一: {'、'.join(DETECTION_TYPES)}")
        sys.exit(1)

    # 设置服务器配置
    set_config(
        detection_type=args.name,
        conf=args.conf,
        api_url=args.api_url,
        model_name=args.model_name,
        default_servers=DEFAULT_SERVERS,
        use_hybrid=args.use_hybrid,
        yolo_only=args.yolo_only,
        yolo_conf=args.yolo_conf,
        use_full_image_confirm=args.use_full_image_confirm,
        no_use_full_image_confirm=args.no_use_full_image_confirm
    )

    # 初始化限流器
    init_rate_limiter(args.max_concurrent)

    # 初始化模型
    initialize_model()

    # 打印启动信息
    print(f"启动 {args.name} 检测服务，端口: {args.port}")

    if args.yolo_only:
        print(f"使用纯YOLO11进行{args.name}检测")
        print(f"YOLO11置信度阈值: {args.yolo_conf}")
    elif args.use_hybrid:
        print(f"使用混合检测模式（YOLO11 + LLM）进行{args.name}检测")
        print(f"YOLO11置信度阈值: {args.yolo_conf}")
    else:
        print(f"使用纯大模型进行{args.name}检测")

    if not args.yolo_only:  # 只有使用大模型时才显示这些信息
        if args.api_url is None:
            print(f"使用轮询方式访问大模型服务器: {DEFAULT_SERVERS}")
        else:
            print(f"模型API地址: {args.api_url}")
        print(f"模型名称: {args.model_name}")
    print(f"最大并发请求数: {args.max_concurrent}")

    # 计算合理并发数：QPS × 单请求处理时间(秒)
    # 大模型实际QPS约2-3，单请求约0.4秒，合理并发约 1-2
    # 设置稍高一些(5)应对波动
    reasonable_concurrent = min(args.max_concurrent, 5)

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=args.port,
        workers=1,
        limit_concurrency=reasonable_concurrent,
        backlog=2048  # 增大backlog，让更多请求能排队
    )


if __name__ == "__main__":
    main()

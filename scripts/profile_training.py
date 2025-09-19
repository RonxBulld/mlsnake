#!/usr/bin/env python3
"""
性能分析脚本 - 生成火焰图用于性能瓶颈分析

使用py-spy工具对训练过程进行性能分析并生成火焰图。
火焰图可以帮助识别性能瓶颈和热点函数。

使用方法：
python3 profile_training.py --duration 60 --output flamegraph.svg -- python3 train.py --max-episodes 100

或者直接使用：
python3 profile_training.py -- python3 train.py --max-episodes 100
"""

import argparse
import sys
import subprocess
import os
from pathlib import Path


def main():
    import sys

    # 手动解析参数，查找 -- 分隔符
    args_list = sys.argv[1:]
    separator_index = -1

    for i, arg in enumerate(args_list):
        if arg == '--':
            separator_index = i
            break

    if separator_index == -1:
        print("错误：请使用 -- 分隔符来指定要分析的命令")
        print("示例：python3 profile_training.py --duration 60 -- python3 train.py --max-episodes 100")
        return 1

    # 分离我们的选项和要分析的命令
    our_args = args_list[:separator_index]
    command_args = args_list[separator_index + 1:]

    if not command_args:
        print("错误：请提供要分析的命令")
        print("示例：python3 profile_training.py --duration 60 -- python3 train.py --max-episodes 100")
        return 1

    # 解析我们的参数
    parser = argparse.ArgumentParser(description='性能分析脚本 - 生成火焰图')
    parser.add_argument('--duration', type=int, default=60,
                       help='分析持续时间（秒，默认60秒）')
    parser.add_argument('--output', type=str, default='flamegraph.html',
                       help='输出文件路径（默认：flamegraph.html）')
    parser.add_argument('--format', type=str, default='flamegraph',
                       choices=['flamegraph', 'speedscope', 'chrometrace'],
                       help='输出格式（默认：flamegraph）')
    parser.add_argument('--rate', type=int, default=1000,
                       help='采样频率（Hz，默认1000Hz）')
    parser.add_argument('--threads', action='store_true',
                       help='显示线程信息')

    args = parser.parse_args(our_args)

    print("🔥 开始性能分析...")
    print(f"📊 输出文件: {args.output}")
    print(f"⏱️  持续时间: {args.duration}秒")
    print(f"🎯 采样频率: {args.rate}Hz")
    print(f"📝 分析命令: {' '.join(command_args)}")
    print()

    # 构建py-spy命令
    cmd = [
        'py-spy', 'record',
        '--output', args.output,
        '--duration', str(args.duration),
        '--rate', str(args.rate),
        '--format', args.format
    ]

    if args.threads:
        cmd.append('--threads')

    # 添加要分析的命令
    cmd.append('--')
    cmd.extend(command_args)

    print(f"执行命令: {' '.join(cmd)}")
    print("-" * 50)

    try:
        # 执行profiling
        result = subprocess.run(cmd, capture_output=False)

        if result.returncode == 0:
            print("\n✅ 性能分析完成！")
            print(f"📊 火焰图已保存到: {args.output}")

            # 检查文件是否存在
            if os.path.exists(args.output):
                file_size = os.path.getsize(args.output)
                print(f"📁 文件大小: {file_size / 1024:.2f} KB")
            else:
                print("⚠️  警告：输出文件未找到")

            print("\n🔍 使用说明：")
            print(f"  - 在浏览器中打开 {args.output} 查看火焰图")
            print("  - 火焰图中宽度越宽的函数占用CPU时间越多")
            print("  - 点击函数可查看调用栈详情")
        else:
            print(f"\n❌ 分析失败，返回码: {result.returncode}")
            return result.returncode

    except FileNotFoundError:
        print("\n❌ 错误：未找到py-spy工具")
        print("请安装py-spy：")
        print("  pip install py-spy")
        print("或者使用系统包管理器：")
        print("  Ubuntu/Debian: sudo apt install py-spy")
        print("  macOS: brew install py-spy")
        return 1
    except KeyboardInterrupt:
        print("\n⚠️  分析被用户中断")
        return 1
    except Exception as e:
        print(f"\n❌ 发生错误: {e}")
        return 1

    return 0


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)

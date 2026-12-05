"""
CUDA检测和诊断脚本
用于检查系统是否正确配置了CUDA支持

使用方法:
    python check_cuda.py
"""
import sys
import os

# 解决OpenMP库冲突问题（必须在导入torch/numpy之前设置）
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import torch
import subprocess

print("="*80)
print("CUDA 检测和诊断工具")
print("="*80)

# 1. 检查PyTorch版本
print("\n1. PyTorch信息:")
print(f"  版本: {torch.__version__}")
if hasattr(torch.version, 'cuda') and torch.version.cuda:
    print(f"  编译的CUDA版本: {torch.version.cuda}")
else:
    print(f"  编译的CUDA版本: 无（可能是CPU版本）")

# 2. 检查torch.cuda.is_available()
print("\n2. PyTorch CUDA检测:")
is_available = torch.cuda.is_available()
print(f"  torch.cuda.is_available(): {is_available}")

if is_available:
    print(f"  ✓ CUDA可用！")
    print(f"  GPU数量: {torch.cuda.device_count()}")
    for i in range(torch.cuda.device_count()):
        print(f"    GPU {i}: {torch.cuda.get_device_name(i)}")
        props = torch.cuda.get_device_properties(i)
        memory_gb = props.total_memory / (1024**3)
        print(f"      内存: {memory_gb:.2f} GB")
        print(f"      计算能力: {props.major}.{props.minor}")
else:
    print(f"  ✗ CUDA不可用")

# 3. 检查nvidia-smi
print("\n3. NVIDIA驱动检查:")
system_cuda_version = None
try:
    result = subprocess.run(['nvidia-smi'], 
                          capture_output=True, 
                          text=True, 
                          timeout=5)
    if result.returncode == 0:
        print(f"  ✓ nvidia-smi可用（NVIDIA驱动已安装）")
        # 显示关键信息
        lines = result.stdout.split('\n')
        for line in lines:
            if "Driver Version" in line or "CUDA Version" in line:
                print(f"    {line.strip()}")
                # 提取CUDA版本号
                if "CUDA Version" in line:
                    import re
                    match = re.search(r'CUDA Version:\s*(\d+\.\d+)', line)
                    if match:
                        system_cuda_version = match.group(1)
    else:
        print(f"  ✗ nvidia-smi返回错误代码: {result.returncode}")
except FileNotFoundError:
    print(f"  ✗ nvidia-smi未找到")
    print(f"    可能原因: NVIDIA驱动未安装或不在PATH中")
except subprocess.TimeoutExpired:
    print(f"  ✗ nvidia-smi超时")
except Exception as e:
    print(f"  ✗ nvidia-smi执行出错: {e}")

# 检查CUDA版本兼容性
if system_cuda_version:
    print(f"\n  检测到系统CUDA版本: {system_cuda_version}")
    try:
        cuda_major = float(system_cuda_version)
        if cuda_major >= 13.0:
            print(f"  ⚠️  警告: CUDA {system_cuda_version} 可能不被PyTorch支持")
            print(f"     PyTorch目前最高支持CUDA 12.4")
            print(f"     建议:")
            print(f"     1. 安装PyTorch CUDA 12.4版本（通常可以向后兼容）")
            print(f"     2. 或降级CUDA Toolkit到12.4或12.1")
    except:
        pass

# 4. 检查环境变量
print("\n4. 环境变量检查:")
cuda_visible = os.environ.get('CUDA_VISIBLE_DEVICES', None)
if cuda_visible is None:
    print(f"  CUDA_VISIBLE_DEVICES: 未设置（正常）")
elif cuda_visible == '':
    print(f"  CUDA_VISIBLE_DEVICES: '' (空字符串)")
    print(f"  ⚠️  警告: GPU已被禁用！")
else:
    print(f"  CUDA_VISIBLE_DEVICES: {cuda_visible}")

# 5. Windows特定检查
if sys.platform == 'win32':
    print("\n5. Windows特定检查:")
    print(f"  操作系统: Windows")
    
    # 检查常见的CUDA路径
    cuda_paths = [
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA",
        os.environ.get('CUDA_PATH', ''),
        os.environ.get('CUDA_HOME', ''),
    ]
    
    cuda_found = False
    for path in cuda_paths:
        if path and os.path.exists(path):
            print(f"  ✓ 找到CUDA路径: {path}")
            cuda_found = True
            break
    
    if not cuda_found:
        print(f"  ✗ 未找到CUDA安装路径")
        print(f"    请检查是否安装了CUDA Toolkit")

# 6. 诊断和建议
print("\n6. 诊断和建议:")
if not is_available:
    print("\n  CUDA不可用的可能原因:")
    print("  1. PyTorch安装的是CPU版本")
    print("     解决方案: 重新安装支持CUDA的PyTorch")
    print("     访问: https://pytorch.org/get-started/locally/")
    print("     选择您的CUDA版本并运行相应的安装命令")
    print("     例如 (CUDA 11.8):")
    print("       pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118")
    print()
    print("  2. NVIDIA驱动未安装或版本不匹配")
    print("     解决方案: 从NVIDIA官网下载并安装最新驱动")
    print("     网址: https://www.nvidia.com/Download/index.aspx")
    print()
    print("  3. CUDA Toolkit未安装")
    print("     解决方案: 从NVIDIA官网下载并安装CUDA Toolkit")
    print("     网址: https://developer.nvidia.com/cuda-downloads")
    print()
    print("  4. PyTorch的CUDA版本与系统CUDA版本不匹配")
    print("     解决方案: 确保PyTorch的CUDA版本与系统CUDA版本兼容")
    print()
    print("  5. 环境变量CUDA_VISIBLE_DEVICES被设置为空")
    print("     解决方案: 取消设置该环境变量")
    print("     命令: set CUDA_VISIBLE_DEVICES=")
else:
    print("  ✓ CUDA配置正常，可以使用GPU加速！")

print("\n" + "="*80)
print("检测完成")
print("="*80)

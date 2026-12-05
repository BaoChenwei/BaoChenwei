"""
设备管理工具
Device Management Utilities

自动检测并使用CUDA（如果可用），否则使用CPU
Automatically detect and use CUDA if available, otherwise use CPU
"""
import torch
import os
import sys
import subprocess


def check_cuda_installation():
    """
    检查CUDA是否正确安装（通过nvidia-smi命令）
    Check if CUDA is properly installed via nvidia-smi command
    """
    try:
        result = subprocess.run(['nvidia-smi'], 
                               capture_output=True, 
                               text=True, 
                               timeout=5)
        if result.returncode == 0:
            return True, result.stdout
        else:
            return False, None
    except (FileNotFoundError, subprocess.TimeoutExpired, Exception) as e:
        return False, None


def diagnose_cuda_issue():
    """
    诊断CUDA无法使用的原因
    Diagnose why CUDA is not available
    """
    issues = []
    suggestions = []
    
    # 1. 检查PyTorch是否支持CUDA
    if not torch.cuda.is_available():
        issues.append("PyTorch无法检测到CUDA")
        
        # 检查PyTorch版本和CUDA支持
        pytorch_version = torch.__version__
        cuda_version = torch.version.cuda if hasattr(torch.version, 'cuda') else None
        
        if cuda_version is None:
            issues.append(f"PyTorch版本 {pytorch_version} 可能不支持CUDA（可能是CPU版本）")
            suggestions.append("请安装支持CUDA的PyTorch版本:")
            suggestions.append("  访问 https://pytorch.org/get-started/locally/")
            suggestions.append("  选择您的CUDA版本（如CUDA 11.8或12.1）")
            suggestions.append("  运行相应的安装命令，例如:")
            suggestions.append("    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118")
        else:
            issues.append(f"PyTorch版本: {pytorch_version}, CUDA版本: {cuda_version}")
            suggestions.append("PyTorch支持CUDA，但无法检测到GPU")
        
        # 2. 检查nvidia-smi
        nvidia_smi_available, nvidia_smi_output = check_cuda_installation()
        if nvidia_smi_available:
            issues.append("✓ nvidia-smi可用，说明NVIDIA驱动已安装")
            # 尝试从nvidia-smi输出中提取信息
            if "CUDA Version" in nvidia_smi_output:
                for line in nvidia_smi_output.split('\n'):
                    if "CUDA Version" in line:
                        issues.append(f"  系统CUDA版本: {line.strip()}")
        else:
            issues.append("✗ nvidia-smi不可用")
            suggestions.append("请检查:")
            suggestions.append("  1. NVIDIA显卡驱动是否已安装")
            suggestions.append("  2. 是否在PATH环境变量中")
            suggestions.append("  3. 尝试在命令行运行: nvidia-smi")
        
        # 3. 检查环境变量
        cuda_visible = os.environ.get('CUDA_VISIBLE_DEVICES', None)
        if cuda_visible is not None:
            if cuda_visible == '':
                issues.append("⚠️  CUDA_VISIBLE_DEVICES设置为空字符串（已禁用GPU）")
                suggestions.append("取消设置: unset CUDA_VISIBLE_DEVICES (Linux/Mac) 或 set CUDA_VISIBLE_DEVICES= (Windows)")
            else:
                issues.append(f"CUDA_VISIBLE_DEVICES={cuda_visible}")
        
        # 4. Windows特定检查
        if sys.platform == 'win32':
            suggestions.append("\nWindows特定建议:")
            suggestions.append("  1. 确保安装了NVIDIA显卡驱动（从NVIDIA官网下载）")
            suggestions.append("  2. 确保安装了CUDA Toolkit（从NVIDIA官网下载）")
            suggestions.append("  3. 检查PyTorch是否安装了CUDA版本:")
            suggestions.append("     运行: python -c \"import torch; print(torch.cuda.is_available())\"")
            suggestions.append("  4. 如果PyTorch是CPU版本，需要重新安装:")
            suggestions.append("     pip uninstall torch torchvision torchaudio")
            suggestions.append("     然后从 https://pytorch.org 安装CUDA版本")
            suggestions.append("  5. 如果系统CUDA版本是13.0或更高:")
            suggestions.append("     PyTorch目前不支持CUDA 13.0，但可以安装CUDA 12.4版本:")
            suggestions.append("     pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124")
            suggestions.append("     (PyTorch CUDA 12.4通常可以在CUDA 13.0系统上运行)")
    
    return issues, suggestions


def get_device():
    """
    获取计算设备（CUDA或CPU）
    Get computation device (CUDA or CPU)
    
    返回:
        torch.device: 计算设备
    """
    if torch.cuda.is_available():
        device = torch.device("cuda")
        # 获取GPU信息
        gpu_name = torch.cuda.get_device_name(0)
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)  # GB
        print(f"✓ 检测到CUDA设备: {gpu_name}")
        print(f"  GPU内存: {gpu_memory:.2f} GB")
        if hasattr(torch.version, 'cuda') and torch.version.cuda:
            print(f"  PyTorch CUDA版本: {torch.version.cuda}")
        return device
    else:
        print("⚠️  使用CPU设备（未检测到CUDA）")
        print(f"  CPU线程数: {torch.get_num_threads()}")
        
        # 诊断问题
        issues, suggestions = diagnose_cuda_issue()
        if issues:
            print("\n" + "="*80)
            print("CUDA诊断信息:")
            print("="*80)
            for issue in issues:
                print(f"  {issue}")
            
            if suggestions:
                print("\n建议:")
                for suggestion in suggestions:
                    print(f"  {suggestion}")
            print("="*80 + "\n")
        
        return torch.device("cpu")


def print_device_info():
    """
    打印设备信息
    Print device information
    """
    print("\n" + "="*80)
    print("设备信息 (Device Information)")
    print("="*80)
    
    # 显示PyTorch版本和CUDA支持
    print(f"PyTorch版本: {torch.__version__}")
    if hasattr(torch.version, 'cuda') and torch.version.cuda:
        print(f"PyTorch编译的CUDA版本: {torch.version.cuda}")
    else:
        print(f"PyTorch编译的CUDA版本: 无（可能是CPU版本）")
    
    # 检查nvidia-smi
    nvidia_smi_available, nvidia_smi_output = check_cuda_installation()
    if nvidia_smi_available:
        print(f"✓ nvidia-smi可用（NVIDIA驱动已安装）")
        # 提取CUDA版本信息
        if nvidia_smi_output:
            for line in nvidia_smi_output.split('\n'):
                if "CUDA Version" in line:
                    print(f"  系统CUDA版本: {line.strip()}")
    else:
        print(f"✗ nvidia-smi不可用（可能未安装NVIDIA驱动）")
    
    if torch.cuda.is_available():
        device_count = torch.cuda.device_count()
        print(f"\n✓ CUDA可用: 是")
        print(f"可用GPU数量: {device_count}")
        for i in range(device_count):
            props = torch.cuda.get_device_properties(i)
            memory_gb = props.total_memory / (1024**3)
            print(f"  GPU {i}: {props.name}")
            print(f"    内存: {memory_gb:.2f} GB")
            print(f"    计算能力: {props.major}.{props.minor}")
        
        # 显示当前使用的GPU
        if device_count > 0:
            current_device = torch.cuda.current_device()
            print(f"\n当前使用GPU: {current_device}")
            print(f"GPU名称: {torch.cuda.get_device_name(current_device)}")
            
            # 显示GPU内存使用情况
            if torch.cuda.is_available():
                allocated = torch.cuda.memory_allocated() / (1024**3)
                reserved = torch.cuda.memory_reserved() / (1024**3)
                print(f"已分配内存: {allocated:.2f} GB")
                print(f"已保留内存: {reserved:.2f} GB")
    else:
        print(f"\n✗ CUDA可用: 否")
        print(f"使用设备: CPU")
        print(f"CPU线程数: {torch.get_num_threads()}")
        
        # 显示诊断信息
        issues, suggestions = diagnose_cuda_issue()
        if issues or suggestions:
            print("\n诊断信息:")
            for issue in issues:
                if not issue.startswith("✓") and not issue.startswith("✗") and not issue.startswith("⚠️"):
                    print(f"  {issue}")
    
    # 检查环境变量
    cuda_visible = os.environ.get('CUDA_VISIBLE_DEVICES', '未设置')
    print(f"\n环境变量 CUDA_VISIBLE_DEVICES: {cuda_visible}")
    if cuda_visible == '':
        print("  ⚠️  警告: CUDA_VISIBLE_DEVICES设置为空，GPU已被禁用")
    
    print("="*80 + "\n")


def set_device_preferences():
    """
    设置设备相关的环境变量和优化选项
    Set device-related environment variables and optimization options
    """
    # 如果CUDA可用，设置一些优化选项
    if torch.cuda.is_available():
        # 允许CUDA内存碎片整理（可能提高内存利用率）
        os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'max_split_size_mb:512')
        
        # 设置CUDA设备（如果指定了环境变量）
        if 'CUDA_VISIBLE_DEVICES' in os.environ:
            print(f"使用指定的GPU设备: {os.environ['CUDA_VISIBLE_DEVICES']}")
    else:
        # CPU优化选项
        # 设置线程数（如果未设置）
        if 'OMP_NUM_THREADS' not in os.environ:
            import multiprocessing
            num_threads = min(multiprocessing.cpu_count(), 8)  # 最多8个线程
            os.environ['OMP_NUM_THREADS'] = str(num_threads)
            torch.set_num_threads(num_threads)
            print(f"设置CPU线程数: {num_threads}")


# 全局设备变量（在导入时初始化）
_device = None

def get_global_device():
    """
    获取全局设备（单例模式）
    Get global device (singleton pattern)
    """
    global _device
    if _device is None:
        _device = get_device()
    return _device


def ensure_device(tensor, device=None):
    """
    确保tensor在指定设备上
    Ensure tensor is on specified device
    
    参数:
        tensor: 输入tensor
        device: 目标设备（如果为None，使用全局设备）
    
    返回:
        tensor: 在指定设备上的tensor
    """
    if device is None:
        device = get_global_device()
    if tensor.device != device:
        return tensor.to(device)
    return tensor

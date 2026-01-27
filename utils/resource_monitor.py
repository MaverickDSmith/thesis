"""
Resource monitoring utilities for tracking GPU, CPU, and memory usage during training.
Designed to integrate with PyTorch Lightning and TensorBoard.
"""

import time
import psutil
import torch
from typing import Dict, Optional
import platform


class ResourceMonitor:
    """
    Monitor system resources including GPU memory, CPU usage, and RAM.

    Attributes:
        process: psutil.Process for the current process
        gpu_available: Whether CUDA GPU is available
        device: torch.device for GPU monitoring
    """

    def __init__(self):
        self.process = psutil.Process()
        self.gpu_available = torch.cuda.is_available()
        self.device = torch.device('cuda' if self.gpu_available else 'cpu')

        # Track timing
        self._epoch_start_time = None
        self._batch_start_time = None

    def start_epoch_timer(self):
        """Start timing an epoch."""
        self._epoch_start_time = time.time()

    def start_batch_timer(self):
        """Start timing a batch."""
        self._batch_start_time = time.time()

    def get_batch_time(self) -> float:
        """Get time elapsed since batch timer started (in seconds)."""
        if self._batch_start_time is None:
            return 0.0
        return time.time() - self._batch_start_time

    def get_epoch_time(self) -> float:
        """Get time elapsed since epoch timer started (in seconds)."""
        if self._epoch_start_time is None:
            return 0.0
        return time.time() - self._epoch_start_time

    def get_gpu_memory_stats(self) -> Dict[str, float]:
        """
        Get GPU memory statistics.

        Returns:
            Dictionary with GPU memory metrics in MB:
                - gpu_memory_allocated_mb: Currently allocated memory
                - gpu_memory_reserved_mb: Currently reserved memory
                - gpu_memory_cached_mb: Currently cached memory
                - gpu_memory_max_allocated_mb: Peak allocated memory since reset
                - gpu_memory_free_mb: Free GPU memory
                - gpu_memory_total_mb: Total GPU memory
                - gpu_memory_utilization_percent: Percentage of GPU memory used
        """
        stats = {}

        if self.gpu_available:
            # Current memory usage
            stats['gpu_memory_allocated_mb'] = torch.cuda.memory_allocated() / (1024 ** 2)
            stats['gpu_memory_reserved_mb'] = torch.cuda.memory_reserved() / (1024 ** 2)

            # Peak memory usage
            stats['gpu_memory_max_allocated_mb'] = torch.cuda.max_memory_allocated() / (1024 ** 2)
            stats['gpu_memory_max_reserved_mb'] = torch.cuda.max_memory_reserved() / (1024 ** 2)

            # Total GPU memory
            if hasattr(torch.cuda, 'mem_get_info'):
                free_mem, total_mem = torch.cuda.mem_get_info()
                stats['gpu_memory_free_mb'] = free_mem / (1024 ** 2)
                stats['gpu_memory_total_mb'] = total_mem / (1024 ** 2)
                stats['gpu_memory_utilization_percent'] = (
                    (total_mem - free_mem) / total_mem * 100
                )
            else:
                # Fallback for older PyTorch versions
                stats['gpu_memory_free_mb'] = 0.0
                stats['gpu_memory_total_mb'] = 0.0
                stats['gpu_memory_utilization_percent'] = 0.0
        else:
            # No GPU available, return zeros
            for key in ['gpu_memory_allocated_mb', 'gpu_memory_reserved_mb',
                       'gpu_memory_max_allocated_mb', 'gpu_memory_max_reserved_mb',
                       'gpu_memory_free_mb', 'gpu_memory_total_mb',
                       'gpu_memory_utilization_percent']:
                stats[key] = 0.0

        return stats

    def get_cpu_memory_stats(self) -> Dict[str, float]:
        """
        Get CPU and RAM statistics.

        Returns:
            Dictionary with CPU/RAM metrics:
                - cpu_percent: CPU utilization percentage (all cores)
                - cpu_percent_per_core: Average per-core CPU utilization
                - ram_used_mb: RAM used by current process (MB)
                - ram_available_mb: Available system RAM (MB)
                - ram_percent: System RAM usage percentage
                - ram_process_percent: Process RAM usage percentage
        """
        # CPU usage
        cpu_percent = psutil.cpu_percent(interval=0.1)
        cpu_per_core = psutil.cpu_percent(interval=0.1, percpu=True)

        # Memory usage
        process_memory = self.process.memory_info()
        system_memory = psutil.virtual_memory()

        return {
            'cpu_percent': cpu_percent,
            'cpu_percent_per_core': sum(cpu_per_core) / len(cpu_per_core) if cpu_per_core else 0.0,
            'cpu_count': psutil.cpu_count(),
            'ram_used_mb': process_memory.rss / (1024 ** 2),
            'ram_available_mb': system_memory.available / (1024 ** 2),
            'ram_total_mb': system_memory.total / (1024 ** 2),
            'ram_percent': system_memory.percent,
            'ram_process_percent': (process_memory.rss / system_memory.total * 100),
        }

    def get_all_stats(self) -> Dict[str, float]:
        """
        Get all resource statistics (GPU + CPU + memory).

        Returns:
            Dictionary with all resource metrics combined.
        """
        stats = {}
        stats.update(self.get_gpu_memory_stats())
        stats.update(self.get_cpu_memory_stats())
        return stats

    def get_throughput_stats(self, batch_size: int) -> Dict[str, float]:
        """
        Calculate throughput statistics based on batch timing.

        Args:
            batch_size: Number of samples in the batch

        Returns:
            Dictionary with throughput metrics:
                - batch_time_ms: Time for batch in milliseconds
                - samples_per_second: Training throughput
        """
        batch_time = self.get_batch_time()

        return {
            'batch_time_ms': batch_time * 1000,
            'samples_per_second': batch_size / batch_time if batch_time > 0 else 0.0,
        }

    def reset_peak_stats(self):
        """Reset peak memory statistics for GPU."""
        if self.gpu_available:
            torch.cuda.reset_peak_memory_stats()

    def get_system_info(self) -> Dict[str, str]:
        """
        Get system information for logging.

        Returns:
            Dictionary with system information:
                - platform: Operating system
                - python_version: Python version
                - torch_version: PyTorch version
                - cuda_available: Whether CUDA is available
                - cuda_version: CUDA version if available
                - gpu_name: GPU name if available
        """
        info = {
            'platform': platform.platform(),
            'python_version': platform.python_version(),
            'torch_version': torch.__version__,
            'cuda_available': str(self.gpu_available),
        }

        if self.gpu_available:
            info['cuda_version'] = torch.version.cuda
            info['gpu_name'] = torch.cuda.get_device_name(0)
            info['gpu_count'] = str(torch.cuda.device_count())
        else:
            info['cuda_version'] = 'N/A'
            info['gpu_name'] = 'N/A'
            info['gpu_count'] = '0'

        return info

    def print_system_info(self):
        """Print system information in a formatted way."""
        info = self.get_system_info()
        print("\n" + "="*60)
        print("System Information")
        print("="*60)
        for key, value in info.items():
            print(f"{key:20s}: {value}")
        print("="*60 + "\n")

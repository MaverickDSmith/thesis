"""
Demo script showing how to use the ResourceMonitor utility.

This script demonstrates:
1. System information printing
2. GPU memory monitoring
3. CPU/RAM monitoring
4. Timing operations
5. Combined resource tracking

Run this to verify resource monitoring is working correctly.
"""

import sys
import time
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import torch.nn as nn
from utils.resource_monitor import ResourceMonitor


def demo_system_info():
    """Demonstrate system information printing."""
    print("\n" + "=" * 70)
    print("DEMO 1: System Information")
    print("=" * 70)

    monitor = ResourceMonitor()
    monitor.print_system_info()


def demo_gpu_monitoring():
    """Demonstrate GPU memory monitoring."""
    print("\n" + "=" * 70)
    print("DEMO 2: GPU Memory Monitoring")
    print("=" * 70)

    monitor = ResourceMonitor()

    if not monitor.gpu_available:
        print("GPU not available - skipping GPU demo")
        return

    # Create some tensors to use GPU memory
    print("\nAllocating GPU tensors...")

    tensors = []
    sizes = [100, 500, 1000, 2000]

    for size in sizes:
        # Allocate a large tensor
        tensor = torch.randn(size, size, size, device='cuda')
        tensors.append(tensor)

        # Get GPU stats
        stats = monitor.get_gpu_memory_stats()

        print(f"\nAfter allocating {size}x{size}x{size} tensor:")
        print(f"  GPU Memory Allocated: {stats['gpu_memory_allocated_mb']:.2f} MB")
        print(f"  GPU Memory Reserved:  {stats['gpu_memory_reserved_mb']:.2f} MB")
        print(f"  GPU Memory Peak:      {stats['gpu_memory_max_allocated_mb']:.2f} MB")
        print(f"  GPU Utilization:      {stats['gpu_memory_utilization_percent']:.1f}%")

    # Clean up
    print("\nCleaning up tensors...")
    del tensors
    torch.cuda.empty_cache()

    stats = monitor.get_gpu_memory_stats()
    print(f"\nAfter cleanup:")
    print(f"  GPU Memory Allocated: {stats['gpu_memory_allocated_mb']:.2f} MB")


def demo_cpu_monitoring():
    """Demonstrate CPU and RAM monitoring."""
    print("\n" + "=" * 70)
    print("DEMO 3: CPU and RAM Monitoring")
    print("=" * 70)

    monitor = ResourceMonitor()

    # Get baseline stats
    stats = monitor.get_cpu_memory_stats()

    print("\nCurrent CPU/RAM Status:")
    print(f"  CPU Usage:           {stats['cpu_percent']:.1f}%")
    print(f"  CPU Per-Core Avg:    {stats['cpu_percent_per_core']:.1f}%")
    print(f"  CPU Cores:           {stats['cpu_count']}")
    print(f"  Process RAM Usage:   {stats['ram_used_mb']:.2f} MB")
    print(f"  System RAM Available:{stats['ram_available_mb']:.2f} MB")
    print(f"  System RAM Total:    {stats['ram_total_mb']:.2f} MB")
    print(f"  System RAM Usage:    {stats['ram_percent']:.1f}%")
    print(f"  Process RAM %:       {stats['ram_process_percent']:.2f}%")

    # Do some CPU-intensive work
    print("\nPerforming CPU-intensive computation...")

    data = torch.randn(5000, 5000)
    for _ in range(5):
        result = torch.mm(data, data.T)
        time.sleep(0.1)

    stats = monitor.get_cpu_memory_stats()
    print(f"\nDuring computation:")
    print(f"  CPU Usage:           {stats['cpu_percent']:.1f}%")
    print(f"  Process RAM Usage:   {stats['ram_used_mb']:.2f} MB")


def demo_timing():
    """Demonstrate timing operations."""
    print("\n" + "=" * 70)
    print("DEMO 4: Timing Operations")
    print("=" * 70)

    monitor = ResourceMonitor()

    # Time a batch operation
    print("\nSimulating batch processing...")

    batch_size = 32
    num_batches = 10

    for batch_idx in range(num_batches):
        monitor.start_batch_timer()

        # Simulate batch processing
        data = torch.randn(batch_size, 100, 100)
        _ = torch.sum(data)
        time.sleep(0.05)  # Simulate processing time

        # Get timing stats
        throughput = monitor.get_throughput_stats(batch_size)

        if batch_idx % 3 == 0:
            print(f"\nBatch {batch_idx + 1}/{num_batches}:")
            print(f"  Batch Time:       {throughput['batch_time_ms']:.2f} ms")
            print(f"  Throughput:       {throughput['samples_per_second']:.1f} samples/sec")


def demo_epoch_timing():
    """Demonstrate epoch timing."""
    print("\n" + "=" * 70)
    print("DEMO 5: Epoch Timing")
    print("=" * 70)

    monitor = ResourceMonitor()

    num_epochs = 3
    batches_per_epoch = 20

    for epoch in range(num_epochs):
        print(f"\n--- Epoch {epoch + 1}/{num_epochs} ---")
        monitor.start_epoch_timer()

        # Simulate epoch
        for batch_idx in range(batches_per_epoch):
            # Simulate batch processing
            time.sleep(0.02)

            if batch_idx % 5 == 0:
                elapsed = monitor.get_epoch_time()
                print(f"  Batch {batch_idx:2d} - Elapsed: {elapsed:.2f}s")

        epoch_time = monitor.get_epoch_time()
        print(f"  Total Epoch Time: {epoch_time:.2f}s ({epoch_time/60:.2f} min)")


def demo_combined_monitoring():
    """Demonstrate combined resource monitoring."""
    print("\n" + "=" * 70)
    print("DEMO 6: Combined Resource Monitoring")
    print("=" * 70)

    monitor = ResourceMonitor()

    print("\nSimulating training loop with full monitoring...")

    # Simulate a mini training session
    monitor.start_epoch_timer()

    for step in range(20):
        monitor.start_batch_timer()

        # Simulate forward pass
        if monitor.gpu_available:
            x = torch.randn(32, 3, 33, 33, 33, device='cuda')
            model = nn.Sequential(
                nn.Conv3d(3, 32, 3),
                nn.ReLU(),
                nn.AdaptiveAvgPool3d(1),
                nn.Flatten()
            ).cuda()
            _ = model(x)
        else:
            x = torch.randn(32, 3, 33, 33, 33)
            time.sleep(0.05)

        # Get all stats every 5 steps
        if step % 5 == 0:
            all_stats = monitor.get_all_stats()
            throughput = monitor.get_throughput_stats(32)

            print(f"\nStep {step}:")
            if monitor.gpu_available:
                print(f"  GPU Memory: {all_stats['gpu_memory_allocated_mb']:.1f} MB")
            print(f"  CPU Usage:  {all_stats['cpu_percent']:.1f}%")
            print(f"  RAM Usage:  {all_stats['ram_used_mb']:.1f} MB")
            print(f"  Throughput: {throughput['samples_per_second']:.1f} samples/sec")

    epoch_time = monitor.get_epoch_time()
    print(f"\nTotal Time: {epoch_time:.2f}s")

    # Final stats
    print("\nFinal Resource Usage:")
    all_stats = monitor.get_all_stats()

    if monitor.gpu_available:
        print(f"  Peak GPU Memory:  {all_stats['gpu_memory_max_allocated_mb']:.1f} MB")
    print(f"  CPU Usage:        {all_stats['cpu_percent']:.1f}%")
    print(f"  RAM Usage:        {all_stats['ram_used_mb']:.1f} MB")


def main():
    """Run all demos."""
    print("\n" + "=" * 70)
    print("Resource Monitor Demo")
    print("=" * 70)
    print("\nThis demo shows all features of the ResourceMonitor utility.")
    print("Resource monitoring helps track GPU, CPU, and memory usage during training.")

    # Run demos
    demo_system_info()
    demo_gpu_monitoring()
    demo_cpu_monitoring()
    demo_timing()
    demo_epoch_timing()
    demo_combined_monitoring()

    print("\n" + "=" * 70)
    print("Demo Complete!")
    print("=" * 70)
    print("\nTo use resource monitoring in your training:")
    print("  1. It's already enabled by default in train.py and train_with_config.py")
    print("  2. View metrics in TensorBoard under the 'resources/' namespace")
    print("  3. Configure settings in configs/base.yaml under 'logging.resource_monitoring'")
    print("\nFor more info, see: docs/RESOURCE_MONITORING.md")
    print()


if __name__ == "__main__":
    main()

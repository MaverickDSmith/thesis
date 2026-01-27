"""
PyTorch Lightning callback for monitoring and logging resource usage to TensorBoard.
"""

import pytorch_lightning as pl
from pytorch_lightning.callbacks import Callback
from typing import Optional, Any
import sys
from pathlib import Path

# Add parent directory to path to import resource_monitor
sys.path.insert(0, str(Path(__file__).parent.parent))
from utils.resource_monitor import ResourceMonitor


class ResourceMonitoringCallback(Callback):
    """
    PyTorch Lightning callback for monitoring system resources during training.

    Logs GPU memory, CPU usage, RAM, and throughput metrics to TensorBoard.

    Args:
        log_every_n_steps: How often to log metrics during training (default: 50)
        log_gpu_memory: Whether to log GPU memory statistics (default: True)
        log_cpu_memory: Whether to log CPU and RAM statistics (default: True)
        log_throughput: Whether to log batch timing and throughput (default: True)
        log_epoch_summary: Whether to log epoch-level summaries (default: True)
        print_system_info: Whether to print system info at start (default: True)
    """

    def __init__(
        self,
        log_every_n_steps: int = 50,
        log_gpu_memory: bool = True,
        log_cpu_memory: bool = True,
        log_throughput: bool = True,
        log_epoch_summary: bool = True,
        print_system_info: bool = True,
    ):
        super().__init__()
        self.log_every_n_steps = log_every_n_steps
        self.log_gpu_memory = log_gpu_memory
        self.log_cpu_memory = log_cpu_memory
        self.log_throughput = log_throughput
        self.log_epoch_summary = log_epoch_summary
        self.print_system_info_flag = print_system_info

        self.monitor = ResourceMonitor()

        # Track cumulative stats for epoch-level reporting
        self._epoch_stats = {
            'gpu_memory_peak': 0.0,
            'cpu_percent_avg': 0.0,
            'ram_used_peak': 0.0,
            'batch_count': 0,
        }

    def on_fit_start(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule
    ) -> None:
        """Called when fit begins. Print system information."""
        if self.print_system_info_flag:
            self.monitor.print_system_info()

    def on_train_epoch_start(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule
    ) -> None:
        """Called when the train epoch begins. Start epoch timer."""
        self.monitor.start_epoch_timer()
        self.monitor.reset_peak_stats()

        # Reset epoch stats
        self._epoch_stats = {
            'gpu_memory_peak': 0.0,
            'cpu_percent_avg': 0.0,
            'ram_used_peak': 0.0,
            'batch_count': 0,
        }

    def on_train_batch_start(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        batch: Any,
        batch_idx: int
    ) -> None:
        """Called when the train batch begins. Start batch timer."""
        self.monitor.start_batch_timer()

    def on_train_batch_end(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int
    ) -> None:
        """
        Called when the train batch ends.
        Log resource statistics if current step matches logging frequency.
        """
        global_step = trainer.global_step

        # Only log every N steps
        if global_step % self.log_every_n_steps != 0:
            return

        # Get batch size for throughput calculation
        if isinstance(batch, (list, tuple)):
            batch_size = batch[0].size(0) if hasattr(batch[0], 'size') else len(batch[0])
        else:
            batch_size = batch.size(0) if hasattr(batch, 'size') else len(batch)

        # Collect and log stats
        stats = {}

        if self.log_gpu_memory:
            gpu_stats = self.monitor.get_gpu_memory_stats()
            stats.update(gpu_stats)

            # Track peak GPU memory for epoch summary
            if gpu_stats['gpu_memory_allocated_mb'] > self._epoch_stats['gpu_memory_peak']:
                self._epoch_stats['gpu_memory_peak'] = gpu_stats['gpu_memory_allocated_mb']

        if self.log_cpu_memory:
            cpu_stats = self.monitor.get_cpu_memory_stats()
            stats.update(cpu_stats)

            # Track for epoch averages
            self._epoch_stats['cpu_percent_avg'] += cpu_stats['cpu_percent']
            if cpu_stats['ram_used_mb'] > self._epoch_stats['ram_used_peak']:
                self._epoch_stats['ram_used_peak'] = cpu_stats['ram_used_mb']

        if self.log_throughput:
            throughput_stats = self.monitor.get_throughput_stats(batch_size)
            stats.update(throughput_stats)

        # Increment batch count for averaging
        self._epoch_stats['batch_count'] += 1

        # Log to TensorBoard with 'resources/' prefix
        for key, value in stats.items():
            pl_module.log(
                f'resources/{key}',
                value,
                on_step=True,
                on_epoch=False,
                prog_bar=False,
                logger=True
            )

    def on_train_epoch_end(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule
    ) -> None:
        """
        Called when the train epoch ends.
        Log epoch-level summary statistics.
        """
        if not self.log_epoch_summary:
            return

        epoch_time = self.monitor.get_epoch_time()

        # Calculate epoch-level metrics
        epoch_stats = {
            'epoch_time_seconds': epoch_time,
            'epoch_time_minutes': epoch_time / 60.0,
        }

        if self.log_gpu_memory:
            gpu_stats = self.monitor.get_gpu_memory_stats()
            epoch_stats['epoch_gpu_memory_peak_mb'] = self._epoch_stats['gpu_memory_peak']
            epoch_stats['epoch_gpu_memory_final_mb'] = gpu_stats['gpu_memory_allocated_mb']

        if self.log_cpu_memory and self._epoch_stats['batch_count'] > 0:
            epoch_stats['epoch_cpu_percent_avg'] = (
                self._epoch_stats['cpu_percent_avg'] / self._epoch_stats['batch_count']
            )
            epoch_stats['epoch_ram_peak_mb'] = self._epoch_stats['ram_used_peak']

        # Log epoch summaries
        for key, value in epoch_stats.items():
            pl_module.log(
                f'resources/{key}',
                value,
                on_step=False,
                on_epoch=True,
                prog_bar=False,
                logger=True
            )

    def on_validation_epoch_start(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule
    ) -> None:
        """Called when the validation epoch begins."""
        if self.log_gpu_memory:
            self.monitor.reset_peak_stats()

    def on_validation_epoch_end(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule
    ) -> None:
        """
        Called when the validation epoch ends.
        Log validation resource usage.
        """
        if not self.log_epoch_summary:
            return

        val_stats = {}

        if self.log_gpu_memory:
            gpu_stats = self.monitor.get_gpu_memory_stats()
            val_stats['val_gpu_memory_peak_mb'] = gpu_stats['gpu_memory_max_allocated_mb']
            val_stats['val_gpu_memory_mb'] = gpu_stats['gpu_memory_allocated_mb']

        if self.log_cpu_memory:
            cpu_stats = self.monitor.get_cpu_memory_stats()
            val_stats['val_ram_used_mb'] = cpu_stats['ram_used_mb']

        # Log validation resource stats
        for key, value in val_stats.items():
            pl_module.log(
                f'resources/{key}',
                value,
                on_step=False,
                on_epoch=True,
                prog_bar=False,
                logger=True
            )

    def on_test_epoch_start(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule
    ) -> None:
        """Called when the test epoch begins."""
        if self.log_gpu_memory:
            self.monitor.reset_peak_stats()

    def on_test_epoch_end(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule
    ) -> None:
        """
        Called when the test epoch ends.
        Log test resource usage.
        """
        if not self.log_epoch_summary:
            return

        test_stats = {}

        if self.log_gpu_memory:
            gpu_stats = self.monitor.get_gpu_memory_stats()
            test_stats['test_gpu_memory_peak_mb'] = gpu_stats['gpu_memory_max_allocated_mb']
            test_stats['test_gpu_memory_mb'] = gpu_stats['gpu_memory_allocated_mb']

        if self.log_cpu_memory:
            cpu_stats = self.monitor.get_cpu_memory_stats()
            test_stats['test_ram_used_mb'] = cpu_stats['ram_used_mb']

        # Log test resource stats
        for key, value in test_stats.items():
            pl_module.log(
                f'resources/{key}',
                value,
                on_step=False,
                on_epoch=True,
                prog_bar=False,
                logger=True
            )

"""Background sampling of device utilisation and system power.

What can be measured on Windows (verified on a Ryzen AI 7 350 laptop)
--------------------------------------------------------------------
- **NPU and GPU utilisation** (%): Windows exposes both through the
  ``GPU Engine`` performance counters (what Task Manager shows). The NPU is
  the adapter with only ``compute`` engines; the GPU is the one with a ``3d``
  engine. No calibration is needed.
- **CPU utilisation** (%): WMI ``Win32_PerfFormattedData_PerfOS_Processor``
  (performance-counter *names* are localised, WMI class names are not).
- **System power** (W): only on battery, from the battery discharge rate
  (WMI ``BatteryStatus``). On AC power it is not available: the NPU driver
  reports no power (``xrt-smi``: "Power: N/A") and Windows exposes no energy
  meter on this machine. Energy per run is the integral of that power.

Sampling runs in a PowerShell subprocess (about one sample per second), so it
costs the training process nothing but cannot resolve millisecond phases:
use it per epoch or per run.

On other operating systems only CPU utilisation is sampled (with ``psutil``
if installed).
"""

from __future__ import annotations

import base64
import itertools
import json
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field

_PS_SCRIPT = r"""
$ErrorActionPreference = 'SilentlyContinue'
$counters = '\GPU Engine(*)\Utilization Percentage'
while ($true) {
  $t = [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds()
  $samples = (Get-Counter -Counter $counters -MaxSamples 1).CounterSamples
  $engines = @{}
  # WMI class names are not localised (performance-counter names like
  # "\Processor(_Total)\..." are, e.g. on an Italian Windows).
  $proc = Get-CimInstance Win32_PerfFormattedData_PerfOS_Processor -Filter "Name='_Total'"
  $cpu = $proc.PercentProcessorTime
  foreach ($c in $samples) {
    if ($c.InstanceName -match 'luid_(0x[0-9a-f]+_0x[0-9a-f]+)_phys_\d+_eng_(\d+)_engtype_(.*)$') {
      $k = $Matches[1] + '|' + $Matches[2] + '|' + $Matches[3]
      $engines[$k] = [double]$engines[$k] + $c.CookedValue
    }
  }
  $b = Get-CimInstance -Namespace root\wmi -ClassName BatteryStatus | Select-Object -First 1
  $obj = [pscustomobject]@{ t = $t; cpu = $cpu; engines = $engines;
    discharging = [bool]$b.Discharging; rate_mw = $b.DischargeRate }
  $line = $obj | ConvertTo-Json -Compress -Depth 3
  [Console]::Out.WriteLine($line)
  [Console]::Out.Flush()
}
"""


@dataclass
class Sample:
    """One sample: wall time (s), utilisation in % and system power in W (or None)."""

    t: float
    cpu: float | None = None
    gpu: float | None = None
    npu: float | None = None
    power_w: float | None = None


def _classify(engines: dict[str, float]) -> tuple[float | None, float | None]:
    """(gpu %, npu %) from per-engine utilisation keyed ``luid|engine|type``."""
    adapters: dict[str, dict[str, float]] = {}
    for key, value in engines.items():
        luid, engine, kind = key.split("|", 2)
        adapters.setdefault(luid, {})[f"{engine}|{kind.strip().lower()}"] = value
    gpu = npu = None
    for per_engine in adapters.values():
        kinds = {k.split("|", 1)[1] for k in per_engine}
        busiest = min(100.0, max(per_engine.values()))
        if any(k.startswith("3d") for k in kinds):
            gpu = max(gpu or 0.0, busiest)
        elif kinds and all(k.startswith("compute") for k in kinds):
            npu = max(npu or 0.0, busiest)
    return gpu, npu


@dataclass
class Summary:
    """Statistics of the samples in a time window."""

    samples: int = 0
    cpu_mean: float | None = None
    gpu_mean: float | None = None
    npu_mean: float | None = None
    gpu_max: float | None = None
    npu_max: float | None = None
    power_mean_w: float | None = None
    energy_j: float | None = None
    on_battery: bool = False
    extra: dict = field(default_factory=dict)

    def as_metrics(self, prefix: str = "") -> dict[str, float]:
        """Non-empty values, ready for ``mlflow.log_metrics``."""
        names = (
            "cpu_mean", "gpu_mean", "npu_mean", "gpu_max", "npu_max", "power_mean_w", "energy_j"
        )  # fmt: skip
        out = {
            f"{prefix}{n}": float(getattr(self, n)) for n in names if getattr(self, n) is not None
        }
        out[f"{prefix}monitor_samples"] = float(self.samples)
        return out


def _mean(values: list[float]) -> float | None:
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


class ResourceMonitor:
    """Samples CPU/GPU/NPU utilisation and system power in the background.

    Usage::

        monitor = ResourceMonitor().start()
        t0 = time.time(); train_one_epoch(); summary = monitor.summary(t0, time.time())
        monitor.stop()
    """

    def __init__(self) -> None:
        self.samples: list[Sample] = []
        self.errors: list[str] = []
        self._proc: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._lock = threading.Lock()

    @property
    def available(self) -> bool:
        return sys.platform == "win32"

    def start(self) -> ResourceMonitor:
        if self._thread is not None:
            return self
        self._stop.clear()
        target = self._read_powershell if self.available else self._poll_psutil
        self._thread = threading.Thread(target=target, name="splitgrad-monitor", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._proc is not None:
            self._proc.kill()
            self._proc.wait(timeout=10)
            if self._proc.stdout is not None:
                self._proc.stdout.close()
            self._proc = None
        if self._thread is not None:
            self._thread.join(timeout=10)
            self._thread = None

    def __enter__(self) -> ResourceMonitor:
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()

    def _add(self, sample: Sample) -> None:
        with self._lock:
            self.samples.append(sample)

    def _read_powershell(self) -> None:
        encoded = base64.b64encode(_PS_SCRIPT.encode("utf-16-le")).decode()
        try:
            self._proc = subprocess.Popen(
                ["powershell", "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except OSError as exc:
            self.errors.append(f"cannot start PowerShell sampler: {exc}")
            return
        assert self._proc.stdout is not None
        for line in self._proc.stdout:
            if self._stop.is_set():
                break
            try:
                raw = json.loads(line)
                gpu, npu = _classify(raw.get("engines") or {})
                rate = raw.get("rate_mw")
                power = rate / 1000.0 if raw.get("discharging") and rate else None
                self._add(
                    Sample(t=raw["t"] / 1000.0, cpu=raw.get("cpu"), gpu=gpu, npu=npu, power_w=power)
                )
            except (ValueError, KeyError, TypeError) as exc:
                self.errors.append(f"bad sample {line[:80]!r}: {exc}")

    def _poll_psutil(self) -> None:
        try:
            import psutil
        except ImportError:
            self.errors.append("psutil not installed: no CPU utilisation off Windows")
            return
        psutil.cpu_percent(None)
        while not self._stop.wait(1.0):
            self._add(Sample(t=time.time(), cpu=psutil.cpu_percent(None)))

    def summary(self, start: float | None = None, end: float | None = None) -> Summary:
        """Statistics of the samples taken between ``start`` and ``end`` (``time.time()``)."""
        with self._lock:
            window = [
                s for s in self.samples
                if (start is None or s.t >= start) and (end is None or s.t <= end)
            ]  # fmt: skip
        if not window:
            return Summary()
        powered = [s for s in window if s.power_w is not None]
        energy = None
        if len(powered) >= 2:
            energy = sum(
                (b.t - a.t) * (a.power_w + b.power_w) / 2 for a, b in itertools.pairwise(powered)
            )
        gpu_values = [s.gpu for s in window if s.gpu is not None]
        npu_values = [s.npu for s in window if s.npu is not None]
        return Summary(
            samples=len(window),
            cpu_mean=_mean([s.cpu for s in window]),
            gpu_mean=_mean(gpu_values),
            npu_mean=_mean(npu_values),
            gpu_max=max(gpu_values) if gpu_values else None,
            npu_max=max(npu_values) if npu_values else None,
            power_mean_w=_mean([s.power_w for s in powered]),
            energy_j=energy,
            on_battery=bool(powered),
        )

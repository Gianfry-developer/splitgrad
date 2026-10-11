"""Process-wide XRT runtime shared by every NPU kernel wrapper.

IRON compiles a design to an ``.xclbin`` plus an instruction stream; this module
loads them with ``pyxrt`` and launches them directly (~0.13 ms per launch,
against ~0.7 ms through IRON's generic runtime).

What it takes care of
---------------------
- One XRT device per process, opened on first use.
- Loaded kernels kept in an LRU of at most ``max_loaded`` entries: the NPU
  accepts about 30 hardware contexts per process.
- Host-mapped data buffers (``bo.map()``): wrappers write into numpy views
  without extra copies.
- Ordered teardown at exit (views, buffers, kernel, context, then device):
  out-of-order destruction crashes the process on Windows.
- One re-entrant lock serialising every use, so wrappers can be called from
  several threads (the pipelined trainer does).
"""

from __future__ import annotations

import atexit
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

#: Kernels kept loaded at once (the NPU allows ~30 hardware contexts per process;
#: leave room for other applications using the NPU).
MAX_LOADED_KERNELS = 16


@dataclass(eq=False)
class LoadedKernel:
    """A compiled design loaded on the NPU, with one mapped buffer per argument."""

    key: tuple
    xclbin: Any
    context: Any
    kernel: Any
    insts_bo: Any
    insts_nbytes: int
    bos: list[Any]
    views: list[np.ndarray]
    #: Per-buffer identity of the content currently on the NPU (None = unknown).
    tags: dict[int, Any] = field(default_factory=dict)
    #: Keeps the tensors behind ``tags`` alive, so their memory cannot be reused
    #: by another tensor with the same address while the tag is valid.
    owners: dict[int, Any] = field(default_factory=dict, repr=False)
    #: ``(shape, dtype)`` of each argument buffer, to allocate more buffer sets.
    specs: list[tuple[tuple[int, ...], Any]] = field(default_factory=list, repr=False)
    #: Additional ``(bos, views)`` sets for double buffering (set 0 is ``bos``/``views``).
    spare_sets: list[tuple[list[Any], list[np.ndarray]]] = field(default_factory=list, repr=False)
    #: Called first on release (e.g. to unregister buffers pinned for a GPU).
    finalizers: list[Any] = field(default_factory=list, repr=False)
    #: Tensors aliasing the buffers, by kind (e.g. mapped into the GPU), shared
    #: by every wrapper that uses this kernel.
    aliases: dict[str, Any] = field(default_factory=dict, repr=False)

    def release(self) -> None:
        for finalize in self.finalizers:
            finalize()
        self.finalizers = []
        self.aliases = {}
        self.spare_sets = []
        # Views first (they point into mapped buffers), then buffers, kernel, context.
        self.views = []
        self.owners = {}
        self.tags = {}
        self.bos = []
        for name in ("insts_bo", "kernel", "context", "xclbin"):
            setattr(self, name, None)


class XrtRuntime:
    """Owner of the XRT device and of every loaded kernel."""

    def __init__(self) -> None:
        import pyxrt

        self.pyxrt = pyxrt
        self.device = pyxrt.device(0)
        self.name = self.device.get_info(pyxrt.xrt_info_device.name)
        self.loaded: OrderedDict[tuple, LoadedKernel] = OrderedDict()
        self.max_loaded = MAX_LOADED_KERNELS
        #: Serialises every use of the device, kernels and buffers.
        self.lock = threading.RLock()
        #: Number of kernel launches since start-up (for statistics).
        self.launches = 0
        atexit.register(self.close)

    def load(
        self,
        key: tuple,
        xclbin_path: str | Path,
        insts_path: str | Path,
        buffers: list[tuple[tuple[int, ...], Any]],
    ) -> LoadedKernel:
        """Return the kernel for ``key``, loading it (and evicting the oldest) if needed.

        ``buffers`` lists ``(shape, numpy dtype)`` for each kernel argument, in order.
        """
        with self.lock:
            if key in self.loaded:
                self.loaded.move_to_end(key)
                return self.loaded[key]
            while len(self.loaded) >= self.max_loaded:
                _, old = self.loaded.popitem(last=False)
                old.release()

            x = self.pyxrt
            xclbin = x.xclbin(str(xclbin_path))
            self.device.register_xclbin(xclbin)
            context = x.hw_context(self.device, xclbin.get_uuid())
            kernel = x.kernel(context, xclbin.get_kernels()[0].get_name())

            insts = np.fromfile(insts_path, dtype=np.uint32)
            insts_bo = x.bo(self.device, insts.nbytes, x.bo.cacheable, kernel.group_id(1))
            insts_bo.write(insts.view(np.uint8), 0)
            insts_bo.sync(x.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)

            bos, views = self._allocate(kernel, buffers)
            entry = LoadedKernel(key, xclbin, context, kernel, insts_bo, insts.nbytes, bos, views)
            entry.specs = list(buffers)
            self.loaded[key] = entry
            return entry

    def _allocate(self, kernel, buffers) -> tuple[list[Any], list[np.ndarray]]:
        x = self.pyxrt
        bos, views = [], []
        for index, (shape, dtype) in enumerate(buffers):
            nbytes = int(np.prod(shape)) * np.dtype(dtype).itemsize
            bo = x.bo(self.device, nbytes, x.bo.host_only, kernel.group_id(3 + index))
            view = np.frombuffer(bo.map(), dtype=np.uint8, count=nbytes)
            bos.append(bo)
            views.append(view.view(dtype).reshape(shape))
        return bos, views

    def buffer_set(self, entry: LoadedKernel, index: int) -> tuple[list[Any], list[np.ndarray]]:
        """Buffer set ``index`` of ``entry``; sets above 0 are allocated on first use.

        Two sets let the host fill the inputs of the next launch while the NPU
        computes the current one.
        """
        if index == 0:
            return entry.bos, entry.views
        with self.lock:
            while len(entry.spare_sets) < index:
                entry.spare_sets.append(self._allocate(entry.kernel, entry.specs))
            return entry.spare_sets[index - 1]

    def start(self, entry: LoadedKernel, bos: list[Any], inputs: list[int]):
        """Sync ``inputs`` of buffer set ``bos`` to the NPU and launch without waiting."""
        x = self.pyxrt
        for i in inputs:
            bos[i].sync(x.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)
        self.launches += 1
        return entry.kernel(3, entry.insts_bo, entry.insts_nbytes, *bos)

    def finish(self, entry: LoadedKernel, run, bos: list[Any], outputs: list[int]) -> None:
        """Wait for a launch from :meth:`start` and sync ``outputs`` back."""
        x = self.pyxrt
        state = run.wait()
        if state != x.ert_cmd_state.ERT_CMD_STATE_COMPLETED:
            entry.tags.clear()
            entry.owners.clear()
            raise RuntimeError(f"NPU kernel {entry.key} finished with state {state}")
        for i in outputs:
            bos[i].sync(x.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE)

    def run(self, entry: LoadedKernel, inputs: list[int], outputs: list[int]) -> None:
        """Sync input buffers to the NPU, launch, wait, sync output buffers back."""
        x = self.pyxrt
        with self.lock:
            for i in inputs:
                entry.bos[i].sync(x.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)
            state = entry.kernel(3, entry.insts_bo, entry.insts_nbytes, *entry.bos).wait()
            self.launches += 1
            if state != x.ert_cmd_state.ERT_CMD_STATE_COMPLETED:
                entry.tags.clear()
                entry.owners.clear()
                raise RuntimeError(f"NPU kernel {entry.key} finished with state {state}")
            for i in outputs:
                entry.bos[i].sync(x.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE)

    def invalidate_tags(self) -> None:
        """Forget which tensors are on the NPU (weights changed in place)."""
        with self.lock:
            for entry in self.loaded.values():
                entry.tags.clear()
                entry.owners.clear()

    def close(self) -> None:
        with self.lock:
            while self.loaded:
                _, entry = self.loaded.popitem()
                entry.release()
            self.device = None


_RUNTIME: XrtRuntime | None = None
_RUNTIME_LOCK = threading.Lock()


def runtime() -> XrtRuntime:
    """The process-wide XRT runtime (opened on first use)."""
    global _RUNTIME
    with _RUNTIME_LOCK:
        if _RUNTIME is None:
            _RUNTIME = XrtRuntime()
        return _RUNTIME


def write_bf16(view: np.ndarray, t, np_bf16) -> None:
    """Round ``t`` (a 2-D torch tensor) to bf16 and write it, zero-padded, into ``view``.

    Rounding happens on the tensor's own device (on a GPU this halves the bytes
    copied and the conversion runs there).
    """
    import torch

    rows, cols = t.shape
    src = t.detach().to(torch.bfloat16)
    if src.device.type != "cpu":
        src = src.cpu()
    src = src.contiguous().view(torch.int16).numpy().view(np_bf16)
    view[:rows, :cols] = src
    view[rows:, :] = 0
    view[:rows, cols:] = 0

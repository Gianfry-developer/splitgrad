"""2-D convolution on the XDNA 2 NPU: im2col + matmul with a streamed data path.

Each block computes ``W (O, C*kh*kw) @ cols (C*kh*kw, columns)`` with the
``whole_array`` matmul design, where the columns are a group of whole images
(or a slice of one large image). Compared with sending the product through
:class:`~splitgrad.kernels.matmul.NpuMatmul`, this path:

- rounds the *input* to bf16 before im2col (a 3x3 im2col is 9x larger than its
  input), so every later copy moves half the bytes;
- on a GPU with shared memory (AMD APU, PyTorch ROCm) the NPU buffers are
  mapped into the GPU (:mod:`splitgrad.kernels.device_map`): one GPU kernel
  writes each block of im2col straight into the NPU's input buffer, already in
  the layout the NPU wants, and another reads the result straight into the
  output tensor in NCHW order. No host copy, no global permute. Elsewhere the
  same copies go through host memory;
- double-buffers: the next block is written while the NPU computes the current
  one, and the previous result is read back meanwhile;
- picks the AIE tile sizes from the number of output channels (64 channels no
  longer pad to 128 rows; larger layers use 64x32x64 tiles, ~1.4x faster) and
  splits the reduction dimension into equal parts, so a network needs few
  compiled shapes.

Accumulation is fp32 on the NPU; partial products along the reduction
dimension are summed in fp32 on the device.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from splitgrad.kernels.device_map import map_to_device
from splitgrad.kernels.matmul import AIE_ROWS, NpuMatmul, TileConfig, _round_up
from splitgrad.kernels.runtime import LoadedKernel


def tiles_for(out_channels: int, n_cols: int = 8) -> TileConfig:
    """AIE tile sizes for a convolution with ``out_channels`` (rows of the product).

    Measured on XDNA 2 (bf16, 8 columns, ResNet-18 shapes): 16x64x64 up to 64
    rows (no padding to 128), 32x32x64 up to 128, 64x32x64 above.
    """
    if out_channels <= 16 * AIE_ROWS:
        return TileConfig(m=16, k=64, n=64, n_cols=n_cols)
    if out_channels <= 32 * AIE_ROWS:
        return TileConfig(m=32, k=32, n=64, n_cols=n_cols)
    return TileConfig(m=64, k=32, n=64, n_cols=n_cols)


def _host_tensor(view: np.ndarray) -> torch.Tensor:
    """A CPU tensor aliasing a mapped buffer (bf16 or float32)."""
    if view.dtype.itemsize == 2:
        return torch.from_numpy(view.view(np.int16)).view(torch.bfloat16)
    return torch.from_numpy(view)


class NpuConv2d:
    """``conv2d(x, weight)`` without bias, ``groups == 1``, any stride/padding/dilation."""

    #: Columns per launch and largest reduction (C*kh*kw) per launch.
    block_cols: int = 4096
    max_reduction: int = 2048

    def __init__(self, n_cols: int = 8, *, zero_copy: bool = True) -> None:
        self.n_cols = n_cols
        self.zero_copy = zero_copy
        self._matmuls: dict[TileConfig, NpuMatmul] = {}

    def _matmul(self, tiles: TileConfig) -> NpuMatmul:
        if tiles not in self._matmuls:
            self._matmuls[tiles] = NpuMatmul(tiles)
        return self._matmuls[tiles]

    @property
    def compiled_shapes(self) -> list[tuple]:
        """(tile m, k, n, padded M, K, N) of every design compiled so far."""
        return [(t.m, t.k, t.n, *s) for t, mm in self._matmuls.items() for s in mm.compiled_shapes]

    def plan(self, out_channels: int, reduction: int, columns: int):
        """Tiles, padded (M, K-part, N-block) and the K-part size for one convolution."""
        tiles = tiles_for(out_channels, self.n_cols)
        parts = -(-reduction // self.max_reduction)
        k_part = _round_up(-(-reduction // parts), tiles.k)
        n_block = min(self.block_cols, _round_up(columns, tiles.n * tiles.n_cols))
        return tiles, tiles.padded(out_channels, k_part, n_block), k_part

    def _buffers(self, rt, entry: LoadedKernel, device: torch.device):
        """[A, B, C] tensors for both buffer sets, on ``device`` when it can map them.

        Stored on the kernel entry: a buffer can be registered with the GPU once.
        """
        kind = "cuda" if device.type == "cuda" and self.zero_copy else "host"
        if kind in entry.aliases:
            return entry.aliases[kind]
        sets, releases = [], []
        for index in (0, 1):
            _, views = rt.buffer_set(entry, index)
            tensors = []
            for view in views:
                mapped = map_to_device(view) if kind == "cuda" else None
                if mapped is None:
                    tensors.append(_host_tensor(view))
                else:
                    tensors.append(mapped[0])
                    releases.append(mapped[1])
            sets.append(tensors)

        def release() -> None:
            entry.aliases.pop(kind, None)
            for unregister in releases:
                unregister()

        entry.finalizers.append(release)
        if releases:
            # Measured on Windows (XRT 2.21, HIP 7): the first NPU launch after
            # hipHostRegister on a buffer can read part of its *old* content
            # (wrong results in ~1% of the outputs, whoever wrote the inputs);
            # every later launch is correct. One throw-away launch per buffer
            # set makes the mapping safe before real data goes through it.
            for index in (0, 1):
                bos = rt.buffer_set(entry, index)[0]
                rt.finish(entry, rt.start(entry, bos, [0, 1]), bos, [2])
        entry.aliases[kind] = sets
        return sets

    # -- convolution ----------------------------------------------------------------

    def __call__(self, x, weight, stride, padding, dilation) -> torch.Tensor:
        n, _, h, w = x.shape
        out_ch, _, kh, kw = weight.shape
        out_h = (h + 2 * padding[0] - dilation[0] * (kh - 1) - 1) // stride[0] + 1
        out_w = (w + 2 * padding[1] - dilation[1] * (kw - 1) - 1) // stride[1] + 1
        length = out_h * out_w
        reduction = weight[0].numel()
        device = x.device

        # bf16 before im2col: the conversion touches 1/(kh*kw) of the data.
        xb = x.detach().to(torch.bfloat16)
        if kh == kw == 1 and tuple(stride) == (1, 1) and tuple(padding) == (0, 0):
            cols = xb.flatten(2)  # 1x1 convolution: im2col is a reshape
        else:
            cols = F.unfold(xb, (kh, kw), dilation=dilation, padding=padding, stride=stride)
        a = weight.detach().reshape(out_ch, reduction).to(torch.bfloat16)

        tiles, (Mp, Kp, Np), k_part = self.plan(out_ch, reduction, n * length)
        # Column blocks: whole images when they fit, else slices of one image.
        if length <= Np:
            per = Np // length
            col_blocks = [(i, min(i + per, n), 0, length) for i in range(0, n, per)]
        else:
            col_blocks = [
                (i, i + 1, p, min(p + Np, length)) for i in range(n) for p in range(0, length, Np)
            ]
        blocks = [(k0, cb) for k0 in range(0, reduction, k_part) for cb in col_blocks]

        out = torch.empty(n, out_ch, length, dtype=torch.float32, device=device)
        mm = self._matmul(tiles)
        rt = mm.runtime
        sync = torch.cuda.synchronize if device.type == "cuda" else (lambda: None)
        with rt.lock:
            entry = mm._kernel(("mm", Mp, Kp, Np))
            sets = self._buffers(rt, entry, device)
            bos = [rt.buffer_set(entry, i)[0] for i in (0, 1)]
            entry.tags.clear()  # this path overwrites A and B
            entry.owners.clear()
            a_part: dict[int, int] = {}  # reduction part held by each set's A buffer
            pending = None
            for i, (k0, (i0, i1, p0, p1)) in enumerate(blocks):
                s = i % 2
                av, bv, _ = sets[s]
                rows, imgs, pos = min(k_part, reduction - k0), i1 - i0, p1 - p0
                inputs = [1]
                if a_part.get(s) != k0:
                    av.zero_()
                    av[:out_ch, :rows].copy_(a[:, k0 : k0 + rows])
                    a_part[s] = k0
                    inputs.insert(0, 0)
                # (imgs, rows, pos) slice of im2col -> (rows, imgs*pos) block, one copy.
                bv[:rows, : imgs * pos].view(rows, imgs, pos).copy_(
                    cols[i0:i1, k0 : k0 + rows, p0:p1].transpose(0, 1)
                )
                if rows < Kp:
                    bv[rows:].zero_()
                if imgs * pos < Np:
                    bv[:rows, imgs * pos :].zero_()
                sync()  # the NPU must see the finished writes
                run = rt.start(entry, bos[s], inputs)
                if pending is not None:
                    self._collect(rt, entry, bos, sets, pending, out)
                pending = (run, s, k0, i0, i1, p0, p1)
            self._collect(rt, entry, bos, sets, pending, out)
            sync()  # result reads must finish before the buffers are reused

        return out.view(n, out_ch, out_h, out_w).to(x.dtype)

    @staticmethod
    def _collect(rt, entry, bos, sets, pending, out) -> None:
        run, s, k0, i0, i1, p0, p1 = pending
        rt.finish(entry, run, bos[s], outputs=[2])
        imgs, pos = i1 - i0, p1 - p0
        out_ch = out.shape[1]
        # (O, imgs*pos) result block -> out[i0:i1, :, p0:p1] (NCHW order).
        c = sets[s][2][:out_ch, : imgs * pos].view(out_ch, imgs, pos).transpose(0, 1)
        if c.device != out.device:
            c = c.to(out.device)
        if k0 == 0:
            out[i0:i1, :, p0:p1].copy_(c)
        else:
            out[i0:i1, :, p0:p1].add_(c)

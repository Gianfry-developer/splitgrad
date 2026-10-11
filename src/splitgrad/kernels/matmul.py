"""bf16 x bf16 -> fp32 matrix multiplication on the XDNA 2 NPU (IRON + XRT).

Two designs, both compiled per *padded* static shape (~2.5 s the first time,
then cached on disk by IRON) and launched through :mod:`splitgrad.kernels.runtime`:

- ``whole_array`` (vendored from mlir-aie): one ``(M, K) @ (K, N)`` product.
- ``batched_matmul`` (derived from it): ``batch`` products in one launch, used
  for ``bmm`` (attention). Without it, each matrix of a batch costs a launch.

Constraints handled here
------------------------
- Alignment: M multiple of ``m * 4`` (4 compute rows), K of ``k``, N of
  ``n * n_cols``. Inputs are zero-padded, outputs cropped.
- One dimension above 16384 does not compile (DMA descriptor limits): large
  products are split into ``max_block`` blocks, partial products along K are
  summed in fp32; batched launches stack at most ``max_stacked_rows`` rows.
- Batches are grouped in chunks of a fixed size (the last one zero-padded), so
  a model needs few distinct compiled shapes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from splitgrad.kernels.runtime import LoadedKernel, runtime, write_bf16

#: Compute-tile rows used by the whole-array designs.
AIE_ROWS = 4


def _round_up(x: int, multiple: int) -> int:
    return -(-x // multiple) * multiple


@dataclass(frozen=True)
class TileConfig:
    """Per-core tile sizes and number of AIE columns used."""

    m: int = 32
    k: int = 32
    n: int = 32
    n_cols: int = 8

    def padded(self, M: int, K: int, N: int) -> tuple[int, int, int]:
        """Smallest shape >= (M, K, N) accepted by the designs."""
        return (
            _round_up(M, self.m * AIE_ROWS),
            _round_up(K, self.k),
            _round_up(N, self.n * self.n_cols),
        )


class NpuMatmul:
    """``a @ b`` (2-D) and batched ``a @ b`` (3-D) on the NPU.

    Inputs are floating-point tensors on any device; they are rounded to bf16
    on that device and copied to the NPU only when needed. Results are float32
    CPU tensors (fp32 accumulation, no output rounding).

    Pass ``b_tag`` (a hashable identifying the *content* of ``b``) and
    ``b_owner`` (the tensor the tag refers to) to skip re-uploading weights
    that are already on the NPU.
    """

    #: Largest (M, K, N) block sent in one 2-D call. Measured on XDNA 2 (IRON
    #: 1.4.4): one dimension up to 16384 compiles, 32768 fails.
    max_block: tuple[int, int, int] = (2048, 2048, 4096)
    #: Upper bound for batch*M and batch*K in one batched launch.
    max_stacked_rows: int = 8192

    def __init__(self, tiles: TileConfig | None = None) -> None:
        from aie.iron import str_to_dtype

        from splitgrad.kernels._vendor.whole_array import whole_array
        from splitgrad.kernels.batched_matmul import batched_matmul

        self.tiles = tiles or TileConfig()
        self._designs = {"mm": whole_array, "bmm": batched_matmul}
        self._np_bf16 = str_to_dtype("bf16")
        self._np_f32 = str_to_dtype("f32")
        self._artifacts: dict[tuple, tuple[Any, Any]] = {}
        self.runtime = runtime()
        #: Number of B uploads skipped because the weights were already on the NPU.
        self.weight_cache_hits = 0

    # -- compilation and loading -------------------------------------------------

    @property
    def compiled_shapes(self) -> list[tuple[int, int, int]]:
        """Padded (M, K, N) of the 2-D designs compiled so far in this process."""
        return [key[1:] for key in self._artifacts if key[0] == "mm"]

    @property
    def compiled_batched_shapes(self) -> list[tuple[int, int, int, int]]:
        """Padded (batch, M, K, N) of the batched designs compiled so far."""
        return [key[1:] for key in self._artifacts if key[0] == "bmm"]

    def _kernel(self, key: tuple) -> LoadedKernel:
        kind, *dims = key
        batch, M, K, N = dims if kind == "bmm" else (1, *dims)
        bf16, f32, t = self._np_bf16, self._np_f32, self.tiles
        if key not in self._artifacts:
            extra = {"batch": batch} if kind == "bmm" else {}
            design = self._designs[kind].specialize(
                A=np.ndarray[(batch * M, K), np.dtype[bf16]],
                B=np.ndarray[(batch * K, N), np.dtype[bf16]],
                C=np.ndarray[(batch * M, N), np.dtype[f32]],
                M=M, K=K, N=N, m=t.m, k=t.k, n=t.n, n_aie_cols=t.n_cols,
                **extra,
            )  # fmt: skip
            self._artifacts[key] = design.compile()
        xclbin_path, insts_path = self._artifacts[key]
        return self.runtime.load(
            (self.tiles, key),
            xclbin_path,
            insts_path,
            [((batch * M, K), bf16), ((batch * K, N), bf16), ((batch * M, N), f32)],
        )

    def invalidate_weights(self) -> None:
        """Forget which weights are on the NPU (call after changing them in place)."""
        self.runtime.invalidate_tags()

    # -- 2-D product ---------------------------------------------------------------

    def __call__(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        *,
        b_tag: Any = None,
        b_owner: Any = None,
    ) -> torch.Tensor:
        (M, K), (K2, N) = a.shape, b.shape
        if K != K2:
            raise ValueError(f"inner dimensions differ: {tuple(a.shape)} @ {tuple(b.shape)}")
        if all(dim <= limit for dim, limit in zip((M, K, N), self.max_block, strict=True)):
            return self._block(a, b, b_tag, b_owner)
        # Too large for one design: split into blocks; partial products along K
        # are summed in fp32, exactly like the on-chip accumulation.
        bm, bk, bn = self.max_block
        out = torch.empty(M, N, dtype=torch.float32)
        for i in range(0, M, bm):
            for j in range(0, N, bn):
                acc = None
                for k in range(0, K, bk):
                    tag = None if b_tag is None else (b_tag, k, j)
                    part = self._block(
                        a[i : i + bm, k : k + bk], b[k : k + bk, j : j + bn], tag, b_owner
                    )
                    acc = part if acc is None else acc + part
                out[i : i + bm, j : j + bn] = acc
        return out

    def _block(self, a: torch.Tensor, b: torch.Tensor, b_tag: Any, b_owner: Any) -> torch.Tensor:
        (M, K), (_, N) = a.shape, b.shape
        with self.runtime.lock:
            entry = self._kernel(("mm", *self.tiles.padded(M, K, N)))
            write_bf16(entry.views[0], a, self._np_bf16)
            inputs = [0]
            if b_tag is not None and entry.tags.get(1) == b_tag:
                self.weight_cache_hits += 1
            else:
                write_bf16(entry.views[1], b, self._np_bf16)
                inputs.append(1)
                entry.tags[1], entry.owners[1] = b_tag, (b_owner if b_tag is not None else None)
            self.runtime.run(entry, inputs=inputs, outputs=[2])
            return torch.from_numpy(np.array(entry.views[2][:M, :N], dtype=np.float32))

    # -- batched product -------------------------------------------------------------

    def bmm(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        *,
        b_tag: Any = None,
        b_owner: Any = None,
    ) -> torch.Tensor:
        """``a`` (B, M, K) @ ``b`` (B, K, N) -> float32 CPU tensor (B, M, N)."""
        (B, M, K), (B2, K2, N) = a.shape, b.shape
        if B != B2 or K != K2:
            raise ValueError(f"incompatible shapes: {tuple(a.shape)} @ {tuple(b.shape)}")
        Mp, Kp, Np = self.tiles.padded(M, K, N)
        chunk = min(B, self.max_stacked_rows // Mp, self.max_stacked_rows // Kp)
        if chunk < 2 or Np > self.max_block[2]:
            # Matrices too large to stack: one 2-D launch each (blocked if needed).
            return torch.stack(
                [
                    self(x, y, b_tag=None if b_tag is None else (b_tag, i), b_owner=b_owner)
                    for i, (x, y) in enumerate(zip(a, b, strict=True))
                ]
            )
        out = torch.empty(B, M, N, dtype=torch.float32)
        for start in range(0, B, chunk):
            stop = min(start + chunk, B)
            tag = None if b_tag is None else (b_tag, start)
            out[start:stop] = self._batched_block(
                a[start:stop], b[start:stop], chunk, (Mp, Kp, Np), tag, b_owner
            )
        return out

    def _padded_bf16_3d(self, t: torch.Tensor, batch: int, rows: int, cols: int) -> np.ndarray:
        buf = torch.zeros(batch, rows, cols, dtype=torch.bfloat16, device=t.device)
        buf[: t.shape[0], : t.shape[1], : t.shape[2]] = t.detach()
        if buf.device.type != "cpu":
            buf = buf.cpu()
        return buf.reshape(batch * rows, cols).view(torch.int16).numpy().view(self._np_bf16)

    def _batched_block(self, a, b, chunk, padded, b_tag, b_owner) -> torch.Tensor:
        n, M, _ = a.shape
        N = b.shape[2]
        Mp, Kp, Np = padded
        with self.runtime.lock:
            entry = self._kernel(("bmm", chunk, Mp, Kp, Np))
            entry.views[0][...] = self._padded_bf16_3d(a, chunk, Mp, Kp)
            inputs = [0]
            if b_tag is not None and entry.tags.get(1) == b_tag:
                self.weight_cache_hits += 1
            else:
                entry.views[1][...] = self._padded_bf16_3d(b, chunk, Kp, Np)
                inputs.append(1)
                entry.tags[1], entry.owners[1] = b_tag, (b_owner if b_tag is not None else None)
            self.runtime.run(entry, inputs=inputs, outputs=[2])
            c = entry.views[2].reshape(chunk, Mp, Np)[:n, :M, :N]
            return torch.from_numpy(np.array(c, dtype=np.float32))

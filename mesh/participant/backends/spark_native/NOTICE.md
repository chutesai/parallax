Selected source: local mesh research `best` at
dfa733801ca946773e95139c23f57ffcec80668a. Per-file original and packaged hashes
are in PROVENANCE.json. Local mesh files have no separate distribution license
in that source tree; linuxpkg retains the project's distribution authorization.

native/chunk_kda.py retains its copyright notice for Songlin Yang, Yu Zhang,
Zhiyuan Li (2023–2026) and MIT license reference. The pinned FLA distribution's
full MIT text is included in LICENSE.FLA.MIT and must accompany the image. No research optimizer is included.

## NVIDIA CUTLASS (one modified header)

- Upstream: NVIDIA CUTLASS, https://github.com/NVIDIA/cutlass
- Version: v4.3.6, file `include/cutlass/gemm/collective/sm120_blockscaled_mma_tma.hpp`
- Licence: BSD-3-Clause, Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES.
  The complete notice, conditions and disclaimer are retained at the top of the file.
- Override in this tree:
  `mesh/participant/backends/spark_native/native/cutlass_overrides/cutlass/gemm/collective/sm120_blockscaled_mma_tma.hpp`
- The build puts `native/cutlass_overrides` ahead of the CUTLASS checkout on the include
  path, so this file replaces the upstream header of the same name.

Changes from upstream: operand A is loaded through an added TMA descriptor that reads a
byte array holding four elements per byte (128x32 bytes per tile), and the operand A term
of the TMA transaction byte count is halved. An added `decode_compact_stage()` rewrites
each loaded stage in place into the 4-bit operand A layout after the consumer waits on
that stage.

The pinned upstream CUTLASS distribution's license also accompanies its headers.

No research binaries, weights, logs, caches, environments or symlinks are shipped.

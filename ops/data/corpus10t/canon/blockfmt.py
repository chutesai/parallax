"""Canonical block format (published). Standalone: numpy + zstandard only; no other import from this package.

Layout per member ``<root>/blocks/<member>/``:
  index.json                 member index: files, block counts, tokens, seeds, spec versions, file sha256s
  <member>-<NNNNN>.blk       concatenated zstd frames, one per block (content size + checksum in each frame header);
                             a block's raw bytes are little-endian u32 tokens: each entry's tokens, followed by EOS
                             (199999) when the entry is the document's final chunk
  <member>-<NNNNN>.side.npz  sidecar of that file (numpy npz, no pickle):
        blk_byte_off, blk_byte_len (u8)   frame byte range in the .blk file
        blk_ntok (u4)                     raw tokens in the block (entries + their EOS)
        blk_sha256 (u1[n,32])             sha256 of the block's raw u32 bytes
        blk_class (u4)                    block class (blocks are class-pure; see T3 block_class)
        blk_entry (u8[n+1])               entry offsets of each block
        e_gid, e_family, e_cluster (u8)   document id (member<<40 | first piece), family id, cluster id
        e_chunk, e_nchunks (u4)           continuation chunk index / count (a doc never straddles a block)
        e_off, e_len (u4)                 token offset in the block and length (EOS excluded)
        e_eos (u1)                        1 when an EOS follows the entry (final chunk)
        e_mult (u4)                       cluster multiplicity (collapsed copies, incl. itself)
        e_flags (u2)                      bit0 merged/re-encoded, bit1 passage-cut piece
        e_label (u4)                      index into index.json "labels" (member-local label table)
A long document's non-final chunks each fill a block by themselves; its final chunk starts the next block, so a
chain of blocks [chunk0][chunk1]...[final + other docs] is contiguous ("block group"); readers keep group order.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
from dataclasses import dataclass
from typing import Any

import numpy as np

EOS = 199999
FORMAT = "canon_blocks:1"
SIDE_DT = {"blk_byte_off": np.uint64, "blk_byte_len": np.uint64, "blk_ntok": np.uint32, "blk_class": np.uint32,
           "blk_entry": np.uint64, "e_gid": np.uint64, "e_family": np.uint64, "e_cluster": np.uint64, "e_chunk": np.uint32,
           "e_nchunks": np.uint32, "e_off": np.uint32, "e_len": np.uint32, "e_eos": np.uint8, "e_mult": np.uint32,
           "e_flags": np.uint16, "e_label": np.uint32}
SIDE_KEYS = ("blk_byte_off", "blk_byte_len", "blk_ntok", "blk_sha256", "blk_class", "blk_entry", "e_gid", "e_family",
             "e_cluster", "e_chunk", "e_nchunks", "e_off", "e_len", "e_eos", "e_mult", "e_flags", "e_label")


def _zstd():
    import zstandard
    return zstandard


@dataclass
class MemberBlocks:
    """All sidecars of one member concatenated (block ids are global within the member)."""

    name: str
    root: pathlib.Path
    index: dict[str, Any]
    file_of_block: np.ndarray       # file ordinal per block
    byte_off: np.ndarray
    byte_len: np.ndarray
    ntok: np.ndarray
    sha: np.ndarray
    klass: np.ndarray
    entry_ptr: np.ndarray           # n_blocks + 1
    e: dict[str, np.ndarray]        # entry arrays
    dir: pathlib.Path | None = None  # the RESOLVED generation directory every read goes to (pinned at open)
    index_sha256: str = ""           # sha256 of the index.json bytes this view was built from

    @property
    def n_blocks(self) -> int:
        return int(self.ntok.size)

    @classmethod
    def open(cls, root: str | pathlib.Path, name: str, verify_files: bool = False) -> "MemberBlocks":
        root = pathlib.Path(root)
        d = (root / "blocks" / name).resolve()      # pin the generation: T3 may swap the symlink later
        raw_index = (d / "index.json").read_bytes()
        index = json.loads(raw_index)
        if index.get("format") != FORMAT:
            raise ValueError(f"{name}: block format {index.get('format')!r} != {FORMAT}")
        parts = []
        import io
        for f in index["files"]:
            raw = (d / f["sidecar"]).read_bytes()          # sidecars are ALWAYS authenticated against the index
            if hashlib.sha256(raw).hexdigest() != f["sidecar_sha256"]:
                raise ValueError(f"{name}/{f['sidecar']}: sidecar sha256 mismatch")
            side = np.load(io.BytesIO(raw), allow_pickle=False)
            if verify_files:
                h = hashlib.sha256((d / f["blocks"]).read_bytes()).hexdigest()
                if h != f["blocks_sha256"]:
                    raise ValueError(f"{name}/{f['blocks']}: sha256 mismatch")
            parts.append({k: side[k] for k in SIDE_KEYS})
        cat = lambda k: np.concatenate([p[k] for p in parts]) if parts else np.zeros(0, SIDE_DT[k])  # noqa: E731
        nb = [p["blk_ntok"].size for p in parts]
        file_of = np.repeat(np.arange(len(parts)), nb)
        eptr, base = [np.zeros(1, np.uint64)], 0
        for p in parts:
            eptr.append(p["blk_entry"][1:] + np.uint64(base))
            base += int(p["blk_entry"][-1])
        e = {k: cat(k) for k in SIDE_KEYS if k.startswith("e_")}
        return cls(name, root, index, file_of, cat("blk_byte_off"), cat("blk_byte_len"), cat("blk_ntok"),
                   np.concatenate([p["blk_sha256"] for p in parts]) if parts else np.zeros((0, 32), np.uint8),
                   cat("blk_class"), np.concatenate(eptr), e, d, hashlib.sha256(raw_index).hexdigest())

    def block_file(self, b: int) -> pathlib.Path:
        return self.dir / self.index["files"][int(self.file_of_block[b])]["blocks"]

    def read_block(self, b: int, verify: bool = True) -> np.ndarray:
        with open(self.block_file(b), "rb") as fh:
            fh.seek(int(self.byte_off[b]))
            data = fh.read(int(self.byte_len[b]))
        raw = _zstd().ZstdDecompressor().decompress(data)
        if verify and hashlib.sha256(raw).digest() != bytes(self.sha[b]):
            raise ValueError(f"{self.name}: block {b} sha256 mismatch")
        tok = np.frombuffer(raw, dtype="<u4")
        if tok.size != int(self.ntok[b]):
            raise ValueError(f"{self.name}: block {b} has {tok.size} tokens, sidecar says {self.ntok[b]}")
        return tok

    def entries(self, b: int) -> slice:
        return slice(int(self.entry_ptr[b]), int(self.entry_ptr[b + 1]))

    def groups(self) -> np.ndarray:
        """Group id per block: a block joins its predecessor's group only when it CONTINUES the predecessor's last
        document (its first entry is a later chunk / piece of the gid that ends the predecessor), so a document's
        chunks stay in order. A block that merely holds a later piece of some other document is its own group."""
        if self.n_blocks == 0:
            return np.zeros(0, np.int64)
        ep = self.entry_ptr.astype(np.int64)
        starts = np.ones(self.n_blocks, bool)
        b = np.arange(1, self.n_blocks)
        nonempty = (ep[b + 1] > ep[b]) & (ep[b] > ep[b - 1])
        fe, pl = ep[b], ep[b] - 1
        fe_c, pl_c = np.minimum(fe, max(ep[-1] - 1, 0)), np.maximum(pl, 0)
        cont = nonempty & (self.e["e_chunk"][fe_c] > 0) & (self.e["e_gid"][fe_c] == self.e["e_gid"][pl_c])
        starts[1:] = ~cont
        return np.cumsum(starts) - 1


class BlockWriter:
    """Append blocks to <member>-<NNNNN>.blk files of about ``file_bytes`` compressed bytes each."""

    def __init__(self, out_dir: pathlib.Path, member: str, file_bytes: int = 1 << 30, level: int = 3,
                 start_file: int = 0):
        self.d = pathlib.Path(out_dir)
        self.d.mkdir(parents=True, exist_ok=True)
        self.member = member
        self.file_bytes = int(file_bytes)
        self.cctx = _zstd().ZstdCompressor(level=level, write_content_size=True, write_checksum=True)
        self.files: list[dict[str, Any]] = []
        self.k = start_file
        self._open()

    def _open(self) -> None:
        self.name = f"{self.member}-{self.k:05d}"
        self.fh = open(self.d / (self.name + ".blk.tmp"), "wb")
        self.pos = 0
        self.side = {k: [] for k in SIDE_KEYS if k != "blk_entry"}
        self.entry_ptr = [0]

    def add(self, tokens: np.ndarray, entries: dict[str, np.ndarray], klass: int) -> None:
        raw = np.ascontiguousarray(tokens, dtype="<u4").tobytes()
        comp = self.cctx.compress(raw)
        self.fh.write(comp)
        s = self.side
        s["blk_byte_off"].append(self.pos)
        s["blk_byte_len"].append(len(comp))
        s["blk_ntok"].append(len(raw) // 4)
        s["blk_sha256"].append(np.frombuffer(hashlib.sha256(raw).digest(), np.uint8))
        s["blk_class"].append(klass)
        n = len(entries["e_gid"])
        self.entry_ptr.append(self.entry_ptr[-1] + n)
        for k, v in entries.items():
            s[k].append(np.asarray(v))
        self.pos += len(comp)
        if self.pos >= self.file_bytes:
            self.close_file()
            self.k += 1
            self._open()

    def close_file(self) -> None:
        import os
        self.fh.flush()
        os.fsync(self.fh.fileno())
        self.fh.close()
        s = self.side
        if not s["blk_ntok"]:
            (self.d / (self.name + ".blk.tmp")).unlink()
            return
        dt = {"blk_byte_off": np.uint64, "blk_byte_len": np.uint64, "blk_ntok": np.uint32, "blk_class": np.uint32,
              "e_gid": np.uint64, "e_family": np.uint64, "e_cluster": np.uint64, "e_chunk": np.uint32,
              "e_nchunks": np.uint32, "e_off": np.uint32, "e_len": np.uint32, "e_eos": np.uint8, "e_mult": np.uint32,
              "e_flags": np.uint16, "e_label": np.uint32}
        arrays = {}
        for k, v in s.items():
            if k == "blk_sha256":
                arrays[k] = np.stack(v).astype(np.uint8)
            elif k.startswith("e_"):
                arrays[k] = np.concatenate(v).astype(dt[k]) if v else np.zeros(0, dt[k])
            else:
                arrays[k] = np.asarray(v, dtype=dt[k])
        arrays["blk_entry"] = np.asarray(self.entry_ptr, dtype=np.uint64)
        side_tmp = self.d / (self.name + ".side.tmp.npz")
        np.savez(side_tmp, **arrays)
        for p in (side_tmp,):                              # durable before they are renamed and indexed
            fd = os.open(p, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        os.replace(self.d / (self.name + ".blk.tmp"), self.d / (self.name + ".blk"))
        os.replace(side_tmp, self.d / (self.name + ".side.npz"))
        fd = os.open(self.d, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        h = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
        self.files.append({"blocks": self.name + ".blk", "sidecar": self.name + ".side.npz",
                           "blocks_sha256": h(self.d / (self.name + ".blk")),
                           "sidecar_sha256": h(self.d / (self.name + ".side.npz")),
                           "n_blocks": int(arrays["blk_ntok"].size), "tokens": int(arrays["blk_ntok"].sum()),
                           "entries": int(arrays["e_gid"].size), "bytes": self.pos})

    def finish(self) -> list[dict[str, Any]]:
        self.close_file()
        return self.files

"""Fast zero-weight-read binary GGUF v2/v3 metadata & tensor footprint inspector.

Parses GGUF headers and tensor descriptor tables in milliseconds without reading
multi-gigabyte weight payloads, enabling exact per-layer Attention vs. FFN vs. MoE
vs. Embedding byte accounting prior to allocation.
"""

from __future__ import annotations

import os
import re
import struct
from dataclasses import dataclass, field
from typing import Any, BinaryIO, Dict, List, Optional, Tuple

GGUF_MAGIC = b"GGUF"

# (block_elements, block_bytes, human_name) for ggml_type enum values
GGML_QUANT_SPECS: Dict[int, Tuple[int, int, str]] = {
    0: (1, 4, "F32"),
    1: (1, 2, "F16"),
    2: (32, 18, "Q4_0"),
    3: (32, 20, "Q4_1"),
    6: (32, 22, "Q5_0"),
    7: (32, 24, "Q5_1"),
    8: (32, 34, "Q8_0"),
    9: (32, 36, "Q8_1"),
    10: (256, 84, "Q2_K"),
    11: (256, 110, "Q3_K"),
    12: (256, 144, "Q4_K"),
    13: (256, 176, "Q5_K"),
    14: (256, 210, "Q6_K"),
    15: (256, 292, "Q8_K"),
    16: (256, 66, "IQ2_XXS"),
    17: (256, 74, "IQ2_XS"),
    18: (256, 98, "IQ3_XXS"),
    19: (256, 50, "IQ1_S"),
    20: (32, 18, "IQ4_NL"),
    21: (256, 110, "IQ3_S"),
    22: (256, 82, "IQ2_S"),
    23: (256, 136, "IQ4_XS"),
    24: (1, 1, "I8"),
    25: (1, 2, "I16"),
    26: (1, 4, "I32"),
    27: (1, 8, "I64"),
    28: (1, 8, "F64"),
    29: (256, 56, "IQ1_M"),
    30: (1, 2, "BF16"),
    34: (256, 54, "TQ1_0"),
    35: (256, 66, "TQ2_0"),
    39: (32, 17, "MXFP4"),
}

_SCALAR_FORMATS: Dict[int, Tuple[str, int]] = {
    0: ("<B", 1),  # UINT8
    1: ("<b", 1),  # INT8
    2: ("<H", 2),  # UINT16
    3: ("<h", 2),  # INT16
    4: ("<I", 4),  # UINT32
    5: ("<i", 4),  # INT32
    6: ("<f", 4),  # FLOAT32
    7: ("<?", 1),  # BOOL
    10: ("<Q", 8),  # UINT64
    11: ("<q", 8),  # INT64
    12: ("<d", 8),  # FLOAT64
}

_BLK_RE = re.compile(r"^blk\.(\d+)\.(.+)$")


@dataclass(frozen=True)
class TensorDescriptor:
    name: str
    shape: Tuple[int, ...]
    ggml_type: int
    offset: int
    byte_size: int

    @property
    def type_name(self) -> str:
        spec = GGML_QUANT_SPECS.get(self.ggml_type)
        return spec[2] if spec else f"TYPE_{self.ggml_type}"

    @property
    def num_elements(self) -> int:
        prod = 1
        for d in self.shape:
            prod *= d
        return prod


@dataclass
class LayerFootprint:
    index: int
    attn_bytes: int = 0
    ffn_dense_bytes: int = 0
    ffn_moe_bytes: int = 0
    norm_other_bytes: int = 0

    @property
    def total_bytes(self) -> int:
        return self.attn_bytes + self.ffn_dense_bytes + self.ffn_moe_bytes + self.norm_other_bytes


@dataclass
class GGUFModelProfile:
    path: str
    file_size_bytes: int
    version: int
    architecture: str
    name: str
    block_count: int
    context_length: int
    embedding_length: int
    feed_forward_length: int
    head_count: int
    head_count_kv: int
    head_dim_k: int
    head_dim_v: int
    vocab_size: int
    expert_count: int
    expert_used_count: int
    dominant_quant: str
    total_parameters: int
    total_tensor_bytes: int
    token_embd_bytes: int
    output_head_bytes: int
    layers: List[LayerFootprint] = field(default_factory=list)
    tensors: List[TensorDescriptor] = field(default_factory=list)
    data_offset: int = 0

    @property
    def is_moe(self) -> bool:
        return self.expert_count > 1 or any(l.ffn_moe_bytes > 0 for l in self.layers)

    @property
    def bits_per_weight(self) -> float:
        if self.total_parameters <= 0:
            return 0.0
        return (self.total_tensor_bytes * 8.0) / self.total_parameters

    @property
    def avg_layer_bytes(self) -> int:
        if not self.layers:
            return 0
        return sum(l.total_bytes for l in self.layers) // len(self.layers)

    @property
    def total_attn_bytes(self) -> int:
        return sum(l.attn_bytes + l.norm_other_bytes for l in self.layers)

    def kv_cache_bytes_per_layer(self, num_ctx: int, bytes_per_elem: float = 2.0) -> int:
        """Exact KV cache byte size per transformer layer at `num_ctx`.

        K cache: num_ctx * head_count_kv * head_dim_k * bytes_per_elem
        V cache: num_ctx * head_count_kv * head_dim_v * bytes_per_elem
        """
        k_elems = num_ctx * self.head_count_kv * self.head_dim_k
        v_elems = num_ctx * self.head_count_kv * self.head_dim_v
        return int((k_elems + v_elems) * bytes_per_elem)


def compute_tensor_bytes(shape: Tuple[int, ...], ggml_type: int) -> int:
    if not shape:
        return 0
    row_elems = shape[0]
    other_elems = 1
    for dim in shape[1:]:
        other_elems *= dim
    spec = GGML_QUANT_SPECS.get(ggml_type)
    if spec is None:
        return row_elems * other_elems * 2
    block_elems, block_bytes, _ = spec
    blocks_per_row = (row_elems + block_elems - 1) // block_elems
    return blocks_per_row * block_bytes * other_elems


def _read_exact(fh: BinaryIO, n: int) -> bytes:
    buf = fh.read(n)
    if len(buf) != n:
        raise ValueError(f"Unexpected EOF in GGUF stream (expected {n} bytes, got {len(buf)})")
    return buf


def _read_string(fh: BinaryIO) -> str:
    (length,) = struct.unpack("<Q", _read_exact(fh, 8))
    if length > 64 * 1024 * 1024:
        raise ValueError(f"Unreasonable GGUF string length: {length}")
    return _read_exact(fh, length).decode("utf-8", errors="replace")


def _read_value(fh: BinaryIO, vtype: int, skip_large_arrays: bool = True) -> Any:
    if vtype in _SCALAR_FORMATS:
        fmt, size = _SCALAR_FORMATS[vtype]
        return struct.unpack(fmt, _read_exact(fh, size))[0]
    if vtype == 8:  # STRING
        return _read_string(fh)
    if vtype == 9:  # ARRAY
        elem_type, count = struct.unpack("<IQ", _read_exact(fh, 12))
        if elem_type in _SCALAR_FORMATS:
            _, size = _SCALAR_FORMATS[elem_type]
            total = size * count
            if skip_large_arrays and count > 64:
                fh.seek(total, os.SEEK_CUR)
                return ("__array_len__", count)
            fmt = _SCALAR_FORMATS[elem_type][0]
            return [struct.unpack(fmt, _read_exact(fh, size))[0] for _ in range(count)]
        if elem_type == 8:
            if skip_large_arrays and count > 64:
                for _ in range(count):
                    (slen,) = struct.unpack("<Q", _read_exact(fh, 8))
                    fh.seek(slen, os.SEEK_CUR)
                return ("__array_len__", count)
            return [_read_string(fh) for _ in range(count)]
        return [_read_value(fh, elem_type, skip_large_arrays=skip_large_arrays) for _ in range(count)]
    raise ValueError(f"Unsupported GGUF metadata value type: {vtype}")


def inspect_gguf(path: str) -> GGUFModelProfile:
    """Inspect a GGUF v2/v3 file header and tensor directory without loading weights."""
    file_size = os.path.getsize(path)
    with open(path, "rb") as fh:
        magic = _read_exact(fh, 4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"File {path} is not a valid GGUF binary (magic={magic!r})")

        (version,) = struct.unpack("<I", _read_exact(fh, 4))
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version: {version}")

        tensor_count, kv_count = struct.unpack("<QQ", _read_exact(fh, 16))
        metadata: Dict[str, Any] = {}

        for _ in range(kv_count):
            key = _read_string(fh)
            (vtype,) = struct.unpack("<I", _read_exact(fh, 4))
            val = _read_value(fh, vtype, skip_large_arrays=True)
            metadata[key] = val

        tensors: List[TensorDescriptor] = []
        quant_bytes_hist: Dict[str, int] = {}
        total_params = 0
        total_tensor_bytes = 0
        token_embd_bytes = 0
        output_head_bytes = 0
        layer_map: Dict[int, LayerFootprint] = {}

        for _ in range(tensor_count):
            tname = _read_string(fh)
            (n_dims,) = struct.unpack("<I", _read_exact(fh, 4))
            dims = tuple(struct.unpack(f"<{n_dims}Q", _read_exact(fh, 8 * n_dims)))
            ggml_type, offset = struct.unpack("<IQ", _read_exact(fh, 12))

            bsize = compute_tensor_bytes(dims, ggml_type)
            desc = TensorDescriptor(
                name=tname,
                shape=dims,
                ggml_type=ggml_type,
                offset=offset,
                byte_size=bsize,
            )
            tensors.append(desc)
            total_params += desc.num_elements
            total_tensor_bytes += bsize

            m = _BLK_RE.match(tname)
            if m:
                lidx = int(m.group(1))
                suffix = m.group(2)
                lf = layer_map.setdefault(lidx, LayerFootprint(index=lidx))
                if suffix.startswith("attn_"):
                    lf.attn_bytes += bsize
                elif "_exps" in suffix or "ffn_gate_inp" in suffix:
                    if "_exps" in suffix:
                        lf.ffn_moe_bytes += bsize
                    else:
                        lf.attn_bytes += bsize  # Router stays with attention in VRAM
                elif suffix.startswith("ffn_") and "norm" not in suffix:
                    lf.ffn_dense_bytes += bsize
                else:
                    lf.norm_other_bytes += bsize

                if ggml_type not in (0, 1, 30):
                    quant_bytes_hist[desc.type_name] = quant_bytes_hist.get(desc.type_name, 0) + bsize
            elif tname.startswith("token_embd"):
                token_embd_bytes += bsize
            elif tname.startswith("output.") or tname == "output":
                output_head_bytes += bsize

        alignment = int(metadata.get("general.alignment", 32))
        pos = fh.tell()
        data_offset = ((pos + alignment - 1) // alignment) * alignment

    arch = str(metadata.get("general.architecture", "llama"))
    name = str(metadata.get("general.name", os.path.basename(path)))

    def _arch_int(suffix: str, default: int = 0) -> int:
        val = metadata.get(f"{arch}.{suffix}")
        return int(val) if isinstance(val, (int, float)) else default

    block_count = _arch_int("block_count", len(layer_map))
    ctx_len = _arch_int("context_length", 4096)
    n_embd = _arch_int("embedding_length", 4096)
    n_ff = _arch_int("feed_forward_length", n_embd * 4)
    n_head = _arch_int("attention.head_count", 32)
    n_head_kv = _arch_int("attention.head_count_kv", n_head)
    default_head_dim = n_embd // max(1, n_head)
    head_dim_k = _arch_int("attention.key_length", default_head_dim)
    head_dim_v = _arch_int("attention.value_length", default_head_dim)
    expert_count = _arch_int("expert_count", 0)
    expert_used = _arch_int("expert_used_count", 0)

    vocab_val = metadata.get("tokenizer.ggml.tokens")
    vocab_size = 0
    if isinstance(vocab_val, tuple) and len(vocab_val) == 2 and vocab_val[0] == "__array_len__":
        vocab_size = int(vocab_val[1])
    elif isinstance(vocab_val, list):
        vocab_size = len(vocab_val)
    else:
        vocab_size = _arch_int("vocab_size", 32000)

    dominant_quant = "F16"
    if quant_bytes_hist:
        dominant_quant = max(quant_bytes_hist.items(), key=lambda kv: kv[1])[0]
    elif tensors:
        dominant_quant = tensors[0].type_name

    layers = [layer_map.get(i, LayerFootprint(index=i)) for i in range(block_count)]

    return GGUFModelProfile(
        path=path,
        file_size_bytes=file_size,
        version=version,
        architecture=arch,
        name=name,
        block_count=block_count,
        context_length=ctx_len,
        embedding_length=n_embd,
        feed_forward_length=n_ff,
        head_count=n_head,
        head_count_kv=n_head_kv,
        head_dim_k=head_dim_k,
        head_dim_v=head_dim_v,
        vocab_size=vocab_size,
        expert_count=expert_count,
        expert_used_count=expert_used,
        dominant_quant=dominant_quant,
        total_parameters=total_params,
        total_tensor_bytes=total_tensor_bytes,
        token_embd_bytes=token_embd_bytes,
        output_head_bytes=output_head_bytes,
        layers=layers,
        tensors=tensors,
        data_offset=data_offset,
    )

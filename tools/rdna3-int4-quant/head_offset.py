"""Print the file offset of output.weight in a GGUF, for examples/rdna3-int4/quantize_head.cpp.

    python head_offset.py qwen38-27b-rotq4-gptq.gguf
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "gguf-py"))
from gguf import GGUFReader, GGMLQuantizationType as QT

if len(sys.argv) != 2:
    sys.exit(__doc__)
r = GGUFReader(sys.argv[1])
t = next((t for t in r.tensors if t.name == "output.weight"), None)
if t is None:
    sys.exit("no output.weight (tied head): the IQ4_XS head cache does not apply, run without it")
K, M = int(t.shape[0]), int(t.shape[1])
if t.tensor_type != QT.Q6_K:
    sys.exit(f"output.weight is {t.tensor_type.name}, quantize_head needs Q6_K (rotate_quantize_split.py --embd q6_k)")
if (K, M) != (5120, 248320):
    sys.exit(f"output.weight is {K} x {M}, quantize_head is built for 5120 x 248320 (Qwen3.8-27B)")
print(t.data_offset)

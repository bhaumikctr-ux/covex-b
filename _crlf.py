from pathlib import Path

paths = [
    "vllm_neuron/_kernels/mlp/qwen3_32b_bf16_mlp_tkg.py",
    "vllm_neuron/functional/qwen3_intree_mlp_bf16.py",
]
for p in paths:
    path = Path(p)
    text = path.read_text(encoding="utf-8")
    # Normalize any mixed endings, then write CRLF.
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    path.write_bytes(text.replace("\n", "\r\n").encode("utf-8"))
    data = path.read_bytes()
    print(p, "bytes", len(data), "CRLF", data.count(b"\r\n"), "LF", data.count(b"\n"))

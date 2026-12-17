"""Convert the two original local Qwen3 models into a separate MLX int8 pair."""

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

from afs.qwen_retrieval import EMBEDDING, MLX_INT8, RERANKER


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def convert(source: Path, target: Path) -> dict:
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten
    from mlx_embeddings.utils import load_model

    cfg = json.loads((source / "config.json").read_text())
    if (
        cfg.get("model_type") != "qwen3" or cfg.get("hidden_size") != 1024
        or not cfg.get("tie_word_embeddings") or cfg.get("quantization")
        or cfg.get("quantization_config")
    ):
        raise ValueError(f"Expected original tied Qwen3 0.6B model in {source}")
    target.mkdir()
    for name in ("tokenizer.json", "tokenizer_config.json", "README.md", "LICENSE"):
        if (source / name).is_file():
            shutil.copyfile(source / name, target / name)
    original = source / "model.safetensors"
    output = target / original.name
    mx.set_cache_limit(64 * 1024**2)
    model = load_model(source, lazy=True)
    model.set_dtype(mx.float16)
    cfg["quantization"] = MLX_INT8
    nn.quantize(model, **cfg["quantization"])
    weights = dict(tree_flatten(model.parameters()))
    scales = [k for k in weights if k.endswith(".scales")]
    if "model.embed_tokens.scales" not in scales or len(scales) != 7 * cfg["num_hidden_layers"] + 1:
        raise ValueError("Expected quantized embeddings and seven projections per layer")
    mx.save_safetensors(str(output), weights, metadata={"format": "mlx"})
    cfg["torch_dtype"] = "float16"
    (target / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    del model, weights
    mx.clear_cache()
    restored = load_model(target, lazy=False)
    if restored.model.embed_tokens.weight.dtype != mx.uint32:
        raise ValueError("Reload did not retain packed embeddings")
    del restored
    mx.clear_cache()
    return {
        "source_sha256": digest(original), "converted_sha256": digest(output),
        "source_bytes": original.stat().st_size, "converted_bytes": output.stat().st_size,
        "quantized_matrices": len(scales), "tokenizer_sha256": digest(target / "tokenizer.json"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path.home() / "models/qwen-retrieval")
    parser.add_argument("--output", type=Path, default=Path.home() / "models/qwen-retrieval-int8")
    args = parser.parse_args()
    source = args.source.resolve(strict=True)
    output = args.output.absolute()
    if output.exists() or output.is_symlink() or output.resolve().is_relative_to(source):
        parser.error("Choose a new output directory outside the source")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        pair = Path(tmp) / "pair"
        pair.mkdir(mode=0o700)
        info = {name: convert(source / name, pair / name) for name in (EMBEDDING, RERANKER)}
        (pair / "manifest.json").write_text(json.dumps(info, indent=2) + "\n")
        pair.rename(output)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()

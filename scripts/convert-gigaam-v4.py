#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=2.0", "safetensors>=0.4", "sentencepiece>=0.2", "huggingface-hub>=0.27", "socksio>=1.0"]
# ///
"""Convert the pinned GigaAM-v4 bilingual e2e RNN-T checkpoint to native wavo GGUF.

    scripts/convert-gigaam-v4.py ~/.cache/huggingface/gigaam-v4-e2e-f16.gguf

The source is downloaded into the shared Hugging Face cache. Python is used only here,
never by wavo or SpeechRuntime. No remote Python code is executed. The source config,
tokenizer, and safetensors are read directly. Only the e2e head is exported; full-context
offline inference is supported, not the source model's streaming state API.

Tensor names and the projection scale follow gigaam/encoder.py and gigaam/decoder.py
at GigaAM commit e9bbf2e773eedd217c6f0d3b89b9728c41332b7d. The Zapformer portion of
encoder.py is adapted from Xiaomi Corp., Daniel Povey and Zengwei Yao (Apache-2.0).
See LICENSE and LICENSE-APACHE-2.0.
"""

import argparse
import hashlib
import json
import re
import struct
import tempfile
from pathlib import Path

import numpy as np
import sentencepiece as spm
from huggingface_hub import snapshot_download
from safetensors import safe_open

SOURCE = "ai-sage/GigaAM-v4"
REVISION = "9fe3ebf50c9e0cce5eed60d546938632238b6a96"
F32, F16, Q8_0 = 0, 1, 8


def string(value):
    encoded = value.encode("utf-8")
    return struct.pack("<Q", len(encoded)) + encoded


def metadata(value):
    if isinstance(value, bool):
        return struct.pack("<I?", 7, value)
    if isinstance(value, int):
        return struct.pack("<II", 4, value)
    if isinstance(value, float):
        return struct.pack("<If", 6, value)
    if isinstance(value, str):
        return struct.pack("<I", 8) + string(value)
    if isinstance(value, list) and value:
        kind = 8 if isinstance(value[0], str) else 4
        pack = string if kind == 8 else lambda x: struct.pack("<I", x)
        return struct.pack("<IIQ", 9, kind, len(value)) + b"".join(map(pack, value))
    raise ValueError(f"unsupported GGUF metadata: {value!r}")


def q8_0(values):
    """GGML Q8_0: F16 scale and 32 signed bytes, rounded half away from zero."""
    values = values.reshape(-1, 32)
    scale = np.abs(values).max(axis=1) / np.float32(127)
    inverse = np.divide(np.float32(1), scale, out=np.zeros_like(scale), where=scale != 0)
    quant = (values * inverse[:, None]).astype(np.float64)
    blocks = np.empty(len(values), dtype=[("d", "<f2"), ("q", "i1", 32)])
    blocks["d"] = scale
    blocks["q"] = np.copysign(np.floor(np.abs(quant) + 0.5), quant)
    return blocks.tobytes()


def tensor_type(name, values, quant):
    # Keep small convolutions, norms, biases, scales, exact RoPE tables and the CPU
    # predictor in F32. Large GPU matrices retain the selected compact representation.
    matrix = values.ndim == 2 and name.endswith(".weight")
    cpu_head = name.startswith(("pred.", "joint.pred.", "joint.out."))
    # OrthogonalLinear uses one matrix in both directions. Quantizing the two
    # row layouts independently would give CPU and GPU different tied weights.
    tied = re.fullmatch(r"encoder\.encoder\.encoders\.\d+\.proj(?:_transpose)?\.weight", name)
    if quant == "f32" or not matrix or cpu_head or tied:
        return F32
    return Q8_0 if quant == "q8_0" and values.shape[-1] % 32 == 0 else F16


def write_gguf(path, kv, tensors, quant):
    # Stream tensor payloads into a temporary file, so memory use is bounded by the
    # largest individual weight. GGUF stores dimensions innermost first.
    with tempfile.TemporaryFile(dir=path.parent) as payload:
        descriptors = []
        for name, values in tensors:
            values = np.asarray(values, dtype=np.float32)
            if not np.isfinite(values).all():
                raise ValueError(f"non-finite tensor: {name}")
            shape = tuple(reversed(values.shape)) or (1,)
            kind = tensor_type(name, values, quant)
            blob = q8_0(values) if kind == Q8_0 else values.astype("<f4" if kind == F32 else "<f2").tobytes()
            if kind == F16 and not np.isfinite(np.frombuffer(blob, dtype="<f2")).all():
                raise ValueError(f"F16 overflow: {name}")
            offset = payload.tell()
            descriptors.append(string(name) + struct.pack(f"<I{len(shape)}QIQ", len(shape), *shape, kind, offset))
            payload.write(blob)
            payload.write(bytes(-len(blob) % 32))
        header = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(descriptors), len(kv)))
        for key, value in kv.items():
            header += string(key) + metadata(value)
        header += b"".join(descriptors)
        with path.open("wb") as out:
            out.write(header)
            out.write(bytes(-len(header) % 32))
            payload.seek(0)
            while block := payload.read(8 << 20):
                out.write(block)


def require(config, key, expected):
    actual = config.get(key)
    if actual != expected:
        raise ValueError(f"unsupported source {key}: {actual!r}; expected {expected!r}")


def build_metadata(config, tokenizer, revision, quant):
    cfg = config["cfg"]
    enc, head, prep = cfg["encoder"], cfg["heads"]["e2e"], cfg["preprocessor"]
    require(cfg, "model_name", "rnnt")
    require(cfg, "encoder_autocast_dtype", "float32")
    if cfg.get("language_conditioning"):
        raise ValueError("language-conditioned models are not GigaAM-v4 bilingual")
    require(enc, "_target_", "gigaam.encoder.ZapformerEncoder")
    require(enc, "in_channels", 64)
    require(enc, "causal_frontend", True)
    require(enc, "dual_mode", True)
    require(enc, "activation", "SiLU")
    require(head, "_target_", "gigaam.decoder.RNNTHead")
    for key, expected in {
        "features": 64, "sample_rate": 16000, "n_fft": 320, "win_length": 320,
        "hop_length": 160, "center": False, "lowfreq": 0, "highfreq": 8000,
        "mel_norm": None, "mel_scale": "htk",
    }.items():
        require(prep, key, expected)
    require(head["decoder"], "pred_rnn_layers", 1)
    require(head["decoder"], "num_classes", 1025)
    require(head["decoder"], "pred_hidden", 320)
    for key, expected in {"enc_hidden": 768, "joint_hidden": 320, "num_classes": 1025, "pred_hidden": 320}.items():
        require(head["joint"], key, expected)
    require(cfg["decodings"]["e2e"], "max_symbols_per_step", 10)
    if tokenizer.get_piece_size() != 1024:
        raise ValueError("expected the 1024-piece GigaAM-v4 e2e SentencePiece vocabulary")
    kv = {
        "general.architecture": "gigaam_v4",
        "general.name": "GigaAM-v4 e2e RNN-T",
        "general.file_type": {"f32": 0, "f16": 1, "q8_0": 7}[quant],
        "general.alignment": 32,
        "general.languages": ["ru", "en"],
        "general.license": "mit",
        "general.source.huggingface.repository": SOURCE,
        "general.source.huggingface.revision": revision,
        "stt.gigaam_v4.schema": 1,
        "stt.gigaam_v4.head_kind": "rnnt",
        "stt.gigaam_v4.output": "e2e",
        "stt.gigaam_v4.predictor.hidden": 320,
        "stt.gigaam_v4.predictor.n_layers": 1,
        "stt.gigaam_v4.joint.hidden": 320,
        "stt.gigaam_v4.joint.num_classes": 1025,
        "stt.gigaam_v4.joint.activation": "relu",
        "stt.gigaam_v4.max_symbols": 10,
        "stt.frontend.sample_rate": 16000,
        "stt.frontend.n_fft": 320,
        "stt.frontend.win_length": 320,
        "stt.frontend.hop_length": 160,
        "stt.frontend.num_mels": 64,
        "stt.frontend.center": False,
        "tokenizer.ggml.model": "bpe",
        "tokenizer.ggml.blank_token_id": 1024,
    }
    arrays = {
        "frontend_channels": [16, 32, 64], "downsampling_factor": [1, 2, 1],
        "encoder_dim": [768, 1024, 768], "num_encoder_layers": [4, 11, 4],
        "num_heads": [12, 16, 12], "query_head_dim": [32, 32, 32],
        "value_head_dim": [32, 32, 32], "feedforward_multiple": [4, 4, 4],
        "conv_params": [5, 0, 5],
    }
    prefix = "stt.gigaam_v4.encoder."
    for key, expected in arrays.items():
        value = enc[key]
        value = [int(x) for x in value.split(",")] if isinstance(value, str) else list(value)
        if value != expected:
            raise ValueError(f"unsupported GigaAM-v4 {key}: {value}")
        kv[prefix + key] = value
    kv.update({
        prefix + "embed_dim": 768,
        prefix + "causal_frontend": True,
        prefix + "activation": "silu",
        prefix + "rope_theta": 10000.0,
        prefix + "max_seq_len": 10000,
        prefix + "projection_weights_scaled": True,
    })
    # Match SentencePiece decoding: control tokens have no text, and <unk> has its
    # configured surface. Keep byte pieces for wavo's existing UTF-8 fallback decoder.
    tokens = []
    for i in range(tokenizer.get_piece_size()):
        piece = tokenizer.id_to_piece(i)
        if tokenizer.is_control(i):
            piece = ""
        elif tokenizer.is_unknown(i):
            piece = tokenizer.decode_ids([i])
        tokens.append(piece)
    kv["tokenizer.ggml.tokens"] = tokens + [""]
    return kv


def tensors(source):
    with safe_open(source / "model.safetensors", framework="np") as weights:
        def get(key):
            return weights.get_tensor("model." + key).astype(np.float32)

        # Store the checkpoint's exact rounded RoPE values once. Recreating the
        # trigonometric tables in F64 would subtly change the checkpoint's F16 tables.
        table = "encoder.encoder.rope_bank.tables.ed32_S10000_b10000."
        cos, sin = get(table + "cos"), get(table + "sin")
        if cos.shape != (1, 1, 10000, 16) or sin.shape != cos.shape:
            raise ValueError("unexpected RoPE table geometry")
        for stack in range(3):
            stem = f"encoder.encoder.encoders.{stack}.rope_bank.tables.ed32_S10000_b10000."
            if not np.array_equal(cos, get(stem + "cos")) or not np.array_equal(sin, get(stem + "sin")):
                raise ValueError("per-stack RoPE tables differ")
        yield "encoder.rope.32", np.concatenate((cos[0, 0], sin[0, 0]), axis=1)
        for key in weights.keys():
            name = key.removeprefix("model.")
            if not name.startswith("encoder.") or ".rope_bank." in name:
                continue
            value = get(name)
            if re.fullmatch(r"encoder\.encoder\.encoders\.\d+\.proj\.weight", name):
                # OrthogonalLinear applies this scale in forward(), in both directions.
                value *= np.float32(value.shape[1] ** -0.5 / 0.3)
                yield name.replace(".proj.weight", ".proj_transpose.weight"), value.T.copy()
            yield name, value
        names = {
            "decoder.embed.weight": "pred.embed.weight",
            "decoder.lstm.weight_ih_l0": "pred.lstm.0.Wx",
            "decoder.lstm.weight_hh_l0": "pred.lstm.0.Wh",
            "joint.enc.weight": "joint.enc.weight", "joint.enc.bias": "joint.enc.bias",
            "joint.pred.weight": "joint.pred.weight", "joint.pred.bias": "joint.pred.bias",
            "joint.joint_net.1.weight": "joint.out.weight", "joint.joint_net.1.bias": "joint.out.bias",
        }
        for name, target in names.items():
            yield target, get("heads.e2e." + name)
        yield "pred.lstm.0.bias", get("heads.e2e.decoder.lstm.bias_ih_l0") + get("heads.e2e.decoder.lstm.bias_hh_l0")
        yield "frontend.window", get("preprocessor.featurizer.0.spectrogram.window")
        yield "frontend.mel_filterbank", get("preprocessor.featurizer.0.mel_scale.fb").T.copy()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path)
    parser.add_argument("--quant", choices=("f32", "f16", "q8_0"), default="f16")
    parser.add_argument("--revision", default=REVISION, help="immutable 40-character source commit")
    parser.add_argument("--force", action="store_true", help="replace an existing output file")
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.revision):
        parser.error("--revision must be an immutable 40-character lowercase Git commit")
    if args.out.exists() and not args.force:
        parser.error(f"{args.out} already exists; use --force to replace it")
    source = Path(snapshot_download(SOURCE, revision=args.revision,
        allow_patterns=["config.json", "model.safetensors", "e2e_tokenizer.model", "LICENSE"]))
    config = json.loads((source / "config.json").read_text())
    tokenizer = spm.SentencePieceProcessor(model_file=str(source / "e2e_tokenizer.model"))
    kv = build_metadata(config, tokenizer, args.revision, args.quant)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".gigaam-v4-", dir=args.out.parent) as temp:
        converted = Path(temp) / "model.gguf"
        write_gguf(converted, kv, tensors(source), args.quant)
        converted.replace(args.out)
    digest = hashlib.sha256()
    with args.out.open("rb") as file:
        while block := file.read(8 << 20):
            digest.update(block)
    print(f"file: {args.out}")
    print(f"size: {args.out.stat().st_size}")
    print(f"sha256: {digest.hexdigest()}")
    print(f"source: {SOURCE}@{args.revision}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Logos: Command line interface and loader for ultra-compact deep-voiced Kokoro-82M TTS.
Unpacks KKR5 mixed-precision binaries (FP16/INT8/INT4-g64 + bitmasks + SVD factors)
into materialized low-rank PyTorch modules for CPU and GPU synthesis.
"""

import argparse
import json
import math
import struct
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf


MODEL_FILENAME = "logos_v1.0.pbin"
RELEASE_URL = "https://github.com/jaadu611/phonos/releases/download/v2.0/logos_v1.0.pbin"
VALID_LANG_CODES = ("a", "b", "e", "f", "h", "i", "p", "j", "z")
VOICE_EXAMPLES = [
    ("af_bella", "American Female -- warm, conversational"),
    ("af_sky", "American Female -- soft, breathy"),
    ("am_adam", "American Male -- clear, technical"),
    ("bf_emma", "British Female -- expressive"),
    ("bm_george", "British Male -- narrative, deep"),
]
_MATERIALIZED_SVD_KEYS = frozenset({
    "bert.encoder.embedding_hidden_mapping_in.weight",
    "bert_encoder.weight",
    *(f"text_encoder.cnn.{i}.0.weight" for i in range(3)),
    *(f"decoder.decode.{i}.{attr}.weight" for i in range(4) for attr in ("conv1", "conv2", "conv1x1")),
})


def _download_checkpoint(dest_path: Path) -> bool:
    """Download logos_v1.0.pbin from GitHub Releases if not present locally."""
    import urllib.request

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_name(dest_path.name + ".part")
    print(f"Model checkpoint not found locally. Downloading {dest_path.name} from GitHub Releases...")
    print(f"  Source: {RELEASE_URL}")

    try:
        with urllib.request.urlopen(RELEASE_URL, timeout=30) as resp, tmp_path.open("wb") as out_f:
            total_size = int(resp.headers.get("Content-Length") or 0)
            downloaded = 0
            while chunk := resp.read(1 << 16):
                out_f.write(chunk)
                downloaded += len(chunk)
                if total_size > 0:
                    percent = min(100, int(downloaded * 100 / total_size))
                    sys.stdout.write(
                        f"\r  Download Progress: {percent}% ({downloaded / (1024**2):.1f}/{total_size / (1024**2):.1f} MB)"
                    )
                    sys.stdout.flush()
        tmp_path.replace(dest_path)
        print("\n  Download completed successfully.")
        return True
    except Exception as e:
        print(f"\n  Download failed ({e}).", file=sys.stderr)
        if tmp_path.exists():
            tmp_path.unlink()
        return False


def _resolve_model_path(explicit_path: str | None = None) -> Path:
    """Locate the Logos KKR5 checkpoint across checkpoints/, ~/models/, and repository root."""
    if explicit_path:
        p = Path(explicit_path).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"Model file not found: {p}")
        return p

    repo_root = Path(__file__).resolve().parent
    search_dirs = [repo_root / "checkpoints", Path.home() / "models", repo_root]
    for directory in search_dirs:
        candidate = directory / MODEL_FILENAME
        if candidate.is_file():
            return candidate

    fallback = repo_root / "checkpoints" / MODEL_FILENAME
    if _download_checkpoint(fallback):
        return fallback

    searched = ", ".join(str(d) for d in search_dirs)
    raise FileNotFoundError(
        f"Could not locate or download {MODEL_FILENAME} in: {searched}. "
        f"Pass --model /path/to/{MODEL_FILENAME} explicitly."
    )


def _read_kkr5_container(path: Path, with_blob: bool = True) -> tuple[dict, memoryview | None, int]:
    """Read KKR5 binary manifest and optionally return tensor payload view."""
    if path.suffix != ".pbin":
        raise ValueError(f"Unsupported checkpoint format '{path.suffix}'. Expected .pbin.")

    if with_blob:
        raw_bytes = path.read_bytes()
        if raw_bytes[:4] != b"KKR5":
            raise ValueError(f"Invalid KKR5 binary header in {path}")
        hdr_len = struct.unpack("<Q", raw_bytes[4:12])[0]
        manifest = json.loads(raw_bytes[12 : 12 + hdr_len].decode("utf-8"))
        return manifest, memoryview(raw_bytes)[12 + hdr_len :], hdr_len

    # Read only the fixed header + JSON manifest when inspecting .pbin files
    with path.open("rb") as f:
        prefix = f.read(12)
        if len(prefix) < 12 or prefix[:4] != b"KKR5":
            raise ValueError(f"Invalid KKR5 binary header in {path}")
        hdr_len = struct.unpack("<Q", prefix[4:12])[0]
        manifest = json.loads(f.read(hdr_len).decode("utf-8"))
    return manifest, None, hdr_len


def _slice_bytes(blob: memoryview, ref: dict) -> bytes:
    """Extract raw contiguous bytes referenced by a KKR5 manifest offset/length pair."""
    off, length = ref["__b__"]
    return bytes(blob[off : off + length])


def _decode_int4(data_bytes: bytes, sc_bytes: bytes, n: int, gs: int, shape: tuple[int, ...]) -> "torch.Tensor":
    """Dequantize nibble-packed group-wise symmetric INT4 values to float32."""
    import torch

    packed = np.frombuffer(data_bytes, dtype=np.uint8)
    hi = ((packed >> 4) & 0x0F).astype(np.int16) - 8
    lo = (packed & 0x0F).astype(np.int16) - 8
    q = np.empty(packed.size * 2, dtype=np.float32)
    q[0::2] = hi
    q[1::2] = lo
    q = q[:n]

    scales = np.frombuffer(sc_bytes, dtype=np.float16).astype(np.float32)
    pad = (gs - (n % gs)) % gs
    if pad:
        q = np.concatenate([q, np.zeros(pad, dtype=np.float32)])
    deq = (q.reshape(-1, gs) * scales[:, None]).reshape(-1)[:n]
    return torch.from_numpy(deq.copy()).reshape(shape)


def _decode_int8(data_bytes: bytes, sc_bytes: bytes, shape: tuple[int, ...], ch_dim: int = 0) -> "torch.Tensor":
    """Dequantize per-channel symmetric INT8 tensor with FP16 scales to float32."""
    import torch

    qi = np.frombuffer(data_bytes, dtype=np.int8).astype(np.float32)
    scales = np.frombuffer(sc_bytes, dtype=np.float16).astype(np.float32)
    if len(shape) == 1:
        deq = qi * float(scales[0])
        return torch.from_numpy(deq.copy()).reshape(shape)
    if ch_dim == 1 and len(shape) == 3:
        w = qi.reshape(shape[1], -1) * scales[:, None]
        return torch.from_numpy(w.reshape(shape[1], shape[0], shape[2]).transpose(1, 0, 2).copy())
    w = qi.reshape(shape[0], -1) * scales[:, None]
    return torch.from_numpy(w.reshape(shape).copy())


def _decode_entry(entry: dict, blob: memoryview) -> "torch.Tensor":
    """Recursively decode any KKR5 manifest tensor entry into a float32 tensor."""
    import torch

    kind = entry["type"]
    shape = tuple(entry["shape"])

    if kind == "fp16":
        raw = np.frombuffer(_slice_bytes(blob, entry["data"]), dtype=np.float16)
        return torch.from_numpy(raw.astype(np.float32).copy()).reshape(shape)

    if kind == "int8":
        return _decode_int8(
            _slice_bytes(blob, entry["data"]),
            _slice_bytes(blob, entry["sc"]),
            shape,
            entry.get("ch_dim", 0),
        )

    if kind == "int4":
        return _decode_int4(
            _slice_bytes(blob, entry["data"]),
            _slice_bytes(blob, entry["sc"]),
            entry["n"],
            entry["gs"],
            shape,
        )

    if kind == "svd":
        a = _decode_entry(entry["A"], blob)
        b = _decode_entry(entry["B"], blob)
        return (a @ b).reshape(shape)

    if kind.startswith("sparse_"):
        total = int(np.prod(shape))
        mask_packed = np.frombuffer(_slice_bytes(blob, entry["bitmask"]), dtype=np.uint8)
        nz_mask = np.unpackbits(mask_packed)[:total].astype(bool)
        flat = torch.zeros(total, dtype=torch.float32)
        if kind == "sparse_fp16":
            vals = np.frombuffer(_slice_bytes(blob, entry["data"]), dtype=np.float16).astype(np.float32)
            flat[torch.from_numpy(nz_mask)] = torch.from_numpy(vals.copy())
        elif kind == "sparse_int4":
            vals = _decode_entry(entry["payload"], blob)
            flat[torch.from_numpy(nz_mask)] = vals
        else:
            raise ValueError(f"Unsupported sparse tensor type: {kind}")
        return flat.reshape(shape)

    raise ValueError(f"Unsupported KKR5 tensor type: {kind}")


def load_kkr5_checkpoint(
    path: Path, materialize_svd: bool = True
) -> tuple[dict[str, "torch.Tensor"], dict[str, tuple["torch.Tensor", "torch.Tensor"]]]:
    """Read a KKR5 binary (.pbin) into a state dict and unpacked SVD factor pairs."""
    import torch

    manifest, blob, _ = _read_kkr5_container(path, with_blob=True)

    state_dict: dict[str, torch.Tensor] = {}
    svd_factors: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

    for entry in manifest["params"]:
        name = entry["name"]
        if entry["type"] == "svd":
            a = _decode_entry(entry["A"], blob)
            b = _decode_entry(entry["B"], blob)
            if materialize_svd and name in _MATERIALIZED_SVD_KEYS:
                svd_factors[name] = (a, b)
            else:
                state_dict[name] = (a @ b).reshape(tuple(entry["shape"]))
        else:
            state_dict[name] = _decode_entry(entry, blob)

    np_dtypes = {
        "torch.int64": np.int64,
        "torch.int32": np.int32,
        "torch.float32": np.float32,
        "torch.float16": np.float16,
    }
    for buf in manifest["buffers"]:
        np_dt = np_dtypes.get(buf["dtype"])
        if np_dt is None:
            raise ValueError(f"Unsupported buffer dtype {buf['dtype']} for {buf['name']}")
        off, ln = buf["offset"], buf["len"]
        arr = np.frombuffer(bytes(blob[off : off + ln]), dtype=np_dt).copy().reshape(tuple(buf["shape"]))
        state_dict[buf["name"]] = torch.from_numpy(arr)

    return state_dict, svd_factors


def _factorize_linear_from_ab(lin: "torch.nn.Linear", a: "torch.Tensor", b: "torch.Tensor") -> "torch.nn.Sequential":
    """Replace a Linear module with a 2-layer low-rank bottleneck using decoded (A, B) factors."""
    import torch.nn as nn

    rank = int(a.shape[1])
    l1 = nn.Linear(lin.in_features, rank, bias=False)
    l2 = nn.Linear(rank, lin.out_features, bias=(lin.bias is not None))
    l1.weight.data.copy_(b.to(dtype=lin.weight.dtype))
    l2.weight.data.copy_(a.to(dtype=lin.weight.dtype))
    if lin.bias is not None:
        l2.bias.data.copy_(lin.bias.data)
    return nn.Sequential(l1, l2).to(lin.weight.device)


def _factorize_conv1d_from_ab(conv: "torch.nn.Conv1d", a: "torch.Tensor", b: "torch.Tensor") -> "torch.nn.Sequential":
    """Replace a Conv1d module with (Conv1d(k) -> Conv1d(1x1)) low-rank bottleneck layers."""
    import torch.nn as nn

    c_out, c_in, k = conv.weight.shape
    rank = int(a.shape[1])
    c1 = nn.Conv1d(c_in, rank, kernel_size=k, padding=conv.padding, dilation=conv.dilation, bias=False)
    c2 = nn.Conv1d(rank, c_out, kernel_size=1, bias=(conv.bias is not None))
    c1.weight.data.copy_(b.view(rank, c_in, k).to(dtype=conv.weight.dtype))
    c2.weight.data.copy_(a.view(c_out, rank, 1).to(dtype=conv.weight.dtype))
    if conv.bias is not None:
        c2.bias.data.copy_(conv.bias.data)
    return nn.Sequential(c1, c2).to(conv.weight.device)


def _prepare_pruned_architecture(model) -> None:
    """Apply structural graph modifications matching Logos v1.0 (excised pooler + fused weight norm)."""
    import torch

    model.bert.pooler = None
    model.bert.pooler_activation = None

    emb = model.bert.embeddings
    emb.token_type_embeddings = None

    def clean_embeddings_forward(input_ids=None, token_type_ids=None, position_ids=None, inputs_embeds=None):
        seq_len = (input_ids.size() if input_ids is not None else inputs_embeds.size()[:-1])[1]
        if position_ids is None:
            position_ids = emb.position_ids[:, :seq_len]
        if inputs_embeds is None:
            inputs_embeds = emb.word_embeddings(input_ids)
        return emb.dropout(emb.LayerNorm(inputs_embeds + emb.position_embeddings(position_ids)))

    emb.forward = clean_embeddings_forward

    groups = [
        model.predictor.F0,
        model.predictor.N,
        model.text_encoder.cnn,
        model.decoder.encode,
        model.decoder.decode,
        model.decoder.asr_res,
        model.decoder.generator,
    ]
    for grp in groups:
        for mod in grp.modules():
            if hasattr(mod, "weight_g"):
                torch.nn.utils.remove_weight_norm(mod)


def _materialize_svd_layers(model, svd_factors: dict[str, tuple["torch.Tensor", "torch.Tensor"]]) -> None:
    """Swap dense SVD-compressed Linear and Conv1d modules to low-rank bottleneck blocks."""
    lin_map = [
        ("bert.encoder.embedding_hidden_mapping_in.weight", model.bert.encoder, "embedding_hidden_mapping_in"),
        ("bert_encoder.weight", model, "bert_encoder"),
    ]
    for key, parent, attr in lin_map:
        if key in svd_factors:
            a, b = svd_factors[key]
            setattr(parent, attr, _factorize_linear_from_ab(getattr(parent, attr), a, b))

    for i in range(3):
        key = f"text_encoder.cnn.{i}.0.weight"
        if key in svd_factors:
            a, b = svd_factors[key]
            model.text_encoder.cnn[i][0] = _factorize_conv1d_from_ab(model.text_encoder.cnn[i][0], a, b)

    for idx in range(4):
        blk = model.decoder.decode[idx]
        for attr in ("conv1", "conv2", "conv1x1"):
            key = f"decoder.decode.{idx}.{attr}.weight"
            if key in svd_factors:
                a, b = svd_factors[key]
                setattr(blk, attr, _factorize_conv1d_from_ab(getattr(blk, attr), a, b))


_KOKORO_CONFIG_JSON = r'''{
  "istftnet": {
    "upsample_kernel_sizes": [20, 12],
    "upsample_rates": [10, 6],
    "gen_istft_hop_size": 5,
    "gen_istft_n_fft": 20,
    "resblock_dilation_sizes": [
      [1, 3, 5],
      [1, 3, 5],
      [1, 3, 5]
    ],
    "resblock_kernel_sizes": [3, 7, 11],
    "upsample_initial_channel": 512
  },
  "dim_in": 64,
  "dropout": 0.2,
  "hidden_dim": 512,
  "max_conv_dim": 512,
  "max_dur": 50,
  "multispeaker": true,
  "n_layer": 3,
  "n_mels": 80,
  "n_token": 178,
  "style_dim": 128,
  "text_encoder_kernel_size": 5,
  "plbert": {
    "hidden_size": 768,
    "num_attention_heads": 12,
    "intermediate_size": 2048,
    "max_position_embeddings": 512,
    "num_hidden_layers": 12,
    "dropout": 0.1
  },
  "vocab": {
    ";": 1,
    ":": 2,
    ",": 3,
    ".": 4,
    "!": 5,
    "?": 6,
    "—": 9,
    "…": 10,
    "\"": 11,
    "(": 12,
    ")": 13,
    "“": 14,
    "”": 15,
    " ": 16,
    "\u0303": 17,
    "ʣ": 18,
    "ʥ": 19,
    "ʦ": 20,
    "ʨ": 21,
    "ᵝ": 22,
    "\uAB67": 23,
    "A": 24,
    "I": 25,
    "O": 31,
    "Q": 33,
    "S": 35,
    "T": 36,
    "W": 39,
    "Y": 41,
    "ᵊ": 42,
    "a": 43,
    "b": 44,
    "c": 45,
    "d": 46,
    "e": 47,
    "f": 48,
    "h": 50,
    "i": 51,
    "j": 52,
    "k": 53,
    "l": 54,
    "m": 55,
    "n": 56,
    "o": 57,
    "p": 58,
    "q": 59,
    "r": 60,
    "s": 61,
    "t": 62,
    "u": 63,
    "v": 64,
    "w": 65,
    "x": 66,
    "y": 67,
    "z": 68,
    "ɑ": 69,
    "ɐ": 70,
    "ɒ": 71,
    "æ": 72,
    "β": 75,
    "ɔ": 76,
    "ɕ": 77,
    "ç": 78,
    "ɖ": 80,
    "ð": 81,
    "ʤ": 82,
    "ə": 83,
    "ɚ": 85,
    "ɛ": 86,
    "ɜ": 87,
    "ɟ": 90,
    "ɡ": 92,
    "ɥ": 99,
    "ɨ": 101,
    "ɪ": 102,
    "ʝ": 103,
    "ɯ": 110,
    "ɰ": 111,
    "ŋ": 112,
    "ɳ": 113,
    "ɲ": 114,
    "ɴ": 115,
    "ø": 116,
    "ɸ": 118,
    "θ": 119,
    "œ": 120,
    "ɹ": 123,
    "ɾ": 125,
    "ɻ": 126,
    "ʁ": 128,
    "ɽ": 129,
    "ʂ": 130,
    "ʃ": 131,
    "ʈ": 132,
    "ʧ": 133,
    "ʊ": 135,
    "ʋ": 136,
    "ʌ": 138,
    "ɣ": 139,
    "ɤ": 140,
    "χ": 142,
    "ʎ": 143,
    "ʒ": 147,
    "ʔ": 148,
    "ˈ": 156,
    "ˌ": 157,
    "ː": 158,
    "ʰ": 162,
    "ʲ": 164,
    "↓": 169,
    "→": 171,
    "↗": 172,
    "↘": 173,
    "ᵻ": 177
  }
}'''


def _build_empty_kokoro_model():
    """Build uninitialized Kokoro KModel skeleton locally, skipping the 312 MiB kokoro-v1_0.pth download."""
    import torch
    from kokoro.model import AlbertConfig, CustomAlbert, Decoder, KModel, ProsodyPredictor, TextEncoder

    cfg = json.loads(_KOKORO_CONFIG_JSON)
    model = KModel.__new__(KModel)
    torch.nn.Module.__init__(model)
    model.repo_id = "hexgrad/Kokoro-82M"
    model.vocab = cfg["vocab"]
    model.bert = CustomAlbert(AlbertConfig(vocab_size=cfg["n_token"], **cfg["plbert"]))
    model.bert_encoder = torch.nn.Linear(model.bert.config.hidden_size, cfg["hidden_dim"])
    model.context_length = model.bert.config.max_position_embeddings
    model.predictor = ProsodyPredictor(
        style_dim=cfg["style_dim"],
        d_hid=cfg["hidden_dim"],
        nlayers=cfg["n_layer"],
        max_dur=cfg["max_dur"],
        dropout=cfg["dropout"],
    )
    model.text_encoder = TextEncoder(
        channels=cfg["hidden_dim"],
        kernel_size=cfg["text_encoder_kernel_size"],
        depth=cfg["n_layer"],
        n_symbols=cfg["n_token"],
    )
    model.decoder = Decoder(
        dim_in=cfg["hidden_dim"],
        style_dim=cfg["style_dim"],
        dim_out=cfg["n_mels"],
        disable_complex=False,
        **cfg["istftnet"],
    )
    return model


def _infer_lang_code(voice: str, lang_code: str | None = None) -> str:
    """Resolve Kokoro G2P language code from explicit value or standard voice prefix."""
    if lang_code is not None:
        return lang_code
    first_voice = voice.split(",")[0].strip()
    name = Path(first_voice).stem if first_voice.endswith(".pt") else first_voice
    if not first_voice.endswith(".pt") and name[:1] in VALID_LANG_CODES:
        return name[:1]
    if first_voice.endswith(".pt") and len(name) >= 3 and name[0] in VALID_LANG_CODES and name[1] in ("f", "m"):
        return name[:1]
    return "a"


def _resolve_voice_spec(voice: str) -> str:
    """Resolve Kokoro voice IDs (or comma blends) to bundled .pt files inside voices/."""
    voices_dir = Path(__file__).resolve().parent / "voices"
    resolved = []
    for part in voice.split(","):
        v = part.strip()
        if not v:
            continue
        if v.endswith(".pt"):
            p = Path(v).expanduser()
            if not p.is_file():
                raise FileNotFoundError(f"Voice file not found: {p}")
            resolved.append(str(p))
            continue
        local = voices_dir / f"{v}.pt"
        if not local.is_file():
            raise FileNotFoundError(
                f"Voice '{v}' not found in {voices_dir}. Run `python logos.py voices` or pass a local .pt path."
            )
        resolved.append(str(local))
    if not resolved:
        raise ValueError("Voice specification must not be empty.")
    return ",".join(resolved)


def load_logos_pipeline(
    model_path: str | None = None,
    lang_code: str | None = None,
    device: str = "auto",
    materialize_svd: bool = True,
    voice: str = "bm_george",
):
    """Initialize Kokoro KPipeline backed by the compressed Logos KKR5 binary."""
    import kokoro
    import torch

    resolved_lang = _infer_lang_code(voice, lang_code)
    if device == "auto":
        resolved_device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        resolved_device = device
    if resolved_device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested (--device cuda) but no GPU is available.")

    ckpt_path = _resolve_model_path(model_path)
    state_dict, svd_factors = load_kkr5_checkpoint(ckpt_path, materialize_svd=materialize_svd)

    model = _build_empty_kokoro_model()
    _prepare_pruned_architecture(model)

    # Drop Albert persistent=False position/token buffers incompatible with strict state loading
    pos_ids = state_dict.pop("bert.embeddings.position_ids", None)
    state_dict.pop("bert.embeddings.token_type_ids", None)
    if pos_ids is not None and hasattr(model.bert.embeddings, "position_ids"):
        model.bert.embeddings.position_ids.copy_(pos_ids)

    missing, unexpected = model.load_state_dict(state_dict, strict=not materialize_svd)
    if unexpected or (materialize_svd and set(missing) != set(svd_factors.keys())):
        raise RuntimeError(f"KKR5 model state mismatch: missing={missing}, unexpected={unexpected}")
    if materialize_svd:
        _materialize_svd_layers(model, svd_factors)
    model = model.to(resolved_device).eval()

    pipe = kokoro.KPipeline(lang_code=resolved_lang, repo_id="hexgrad/Kokoro-82M", model=model, device=resolved_device)
    return pipe, ckpt_path, resolved_device


def synthesize(pipe, text: str, voice: str = "bm_george", speed: float = 1.0, device: str = "cpu", fp16: bool = True) -> np.ndarray:
    """Run Logos speech synthesis and return a float32 24kHz waveform array."""
    if not text.strip():
        raise ValueError("Input text must not be empty.")
    if not math.isfinite(speed) or speed <= 0:
        raise ValueError("--speed must be a positive finite number.")
    voice_spec = _resolve_voice_spec(voice)

    import torch

    chunks = []
    use_amp = fp16 and device.startswith("cuda")
    with torch.inference_mode():
        if use_amp:
            with torch.amp.autocast("cuda", dtype=torch.float16):
                for _, _, audio in pipe(text, voice=voice_spec, speed=speed):
                    chunks.append(audio.cpu())
        else:
            for _, _, audio in pipe(text, voice=voice_spec, speed=speed):
                chunks.append(audio.cpu())

    if not chunks:
        raise RuntimeError("No audio segments generated for input text.")
    return torch.cat(chunks, dim=0).float().numpy()


def cmd_speak(args) -> None:
    """Synthesize speech from text using Logos v1.0."""
    if not args.text.strip():
        raise ValueError("Input text must not be empty.")
    if not math.isfinite(args.speed) or args.speed <= 0:
        raise ValueError("--speed must be a positive finite number.")

    out_path = Path(args.output)
    if out_path.is_dir():
        raise IsADirectoryError(f"Output path is a directory: {out_path}")
    resolved_voice = _resolve_voice_spec(args.voice)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    t_load = time.perf_counter()
    pipe, ckpt_path, device = load_logos_pipeline(
        model_path=args.model,
        lang_code=args.lang,
        device=args.device,
        materialize_svd=not args.no_materialize,
        voice=args.voice,
    )
    load_s = time.perf_counter() - t_load
    size_mib = ckpt_path.stat().st_size / (1024**2)
    print(f"Loaded {ckpt_path.name} ({size_mib:.2f} MiB) on {device.upper()} in {load_s:.2f}s")

    t_gen = time.perf_counter()
    wav = synthesize(
        pipe,
        text=args.text,
        voice=resolved_voice,
        speed=args.speed,
        device=device,
        fp16=not args.no_fp16,
    )
    gen_s = time.perf_counter() - t_gen
    dur_s = len(wav) / 24000.0
    rtf = dur_s / gen_s if gen_s > 0 else 0.0

    sf.write(str(out_path), wav, 24000)
    print(f"Synthesized {dur_s:.2f}s audio in {gen_s:.3f}s ({rtf:.1f}x real-time) -> {out_path}")


def cmd_voices(_args) -> None:
    """List showcase and bundled Kokoro voices available locally in voices/."""
    print("\nShowcase voices verified with Logos v1.0:")
    for vid, desc in VOICE_EXAMPLES:
        print(f"  {vid:<12s} {desc}")
    bundled = sorted(p.stem for p in (Path(__file__).resolve().parent / "voices").glob("*.pt"))
    if bundled:
        print(f"\nAll bundled local voices ({len(bundled)}):")
        print("  " + ", ".join(bundled))
    print()


def cmd_info(args) -> None:
    """Inspect a KKR5 binary container header without loading PyTorch weights."""
    ckpt_path = _resolve_model_path(args.model)
    manifest, _, hdr_len = _read_kkr5_container(ckpt_path, with_blob=False)

    counts: dict[str, int] = {}
    for entry in manifest["params"]:
        counts[entry["type"]] = counts.get(entry["type"], 0) + 1

    print(f"\nLogos Checkpoint: {ckpt_path}")
    print(f"  File Size:   {ckpt_path.stat().st_size / (1024**2):.2f} MiB (header {hdr_len:,} bytes)")
    print(f"  Tensors:     {len(manifest['params'])} params, {len(manifest['buffers'])} buffers")
    print(f"  Encoding:    {counts}\n")


def main() -> None:
    """Parse CLI arguments and dispatch Logos TTS command."""
    if len(sys.argv) > 1 and not any(a in ("speak", "voices", "info", "-h", "--help") for a in sys.argv[1:]):
        sys.argv.insert(1, "speak")

    parser = argparse.ArgumentParser(
        prog="logos",
        description="Logos v1.0: Ultra-Compact Deep-Voiced Kokoro-82M TTS (33.60 MiB KKR5)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python logos.py "The old clock tower chimed quietly in the rain." -v bm_george -o out.wav
  python logos.py speak "Hello world" --device cpu -o out_cpu.wav
  python logos.py voices
  python logos.py info
        """,
    )
    sub = parser.add_subparsers(dest="command")

    speak_p = sub.add_parser("speak", help="Synthesize speech from text")
    speak_p.add_argument("text", help="Text prompt to synthesize")
    speak_p.add_argument("--voice", "-v", default="bm_george", help="Voice ID (default: bm_george)")
    speak_p.add_argument(
        "--lang",
        "-l",
        default=None,
        choices=VALID_LANG_CODES,
        help="Kokoro G2P language code (default: auto-detected from voice prefix)",
    )
    speak_p.add_argument("--speed", "-s", type=float, default=1.0, help="Speech rate multiplier (default: 1.0)")
    speak_p.add_argument("--output", "-o", default="logos_out.wav", help="Output WAV path")
    speak_p.add_argument("--model", "-m", help="Explicit path to logos_v1.0.pbin")
    speak_p.add_argument("--device", "-d", default="auto", choices=["auto", "cuda", "cpu"], help="Execution device")
    speak_p.add_argument("--no-fp16", action="store_true", help="Disable CUDA AMP FP16 autocast")
    speak_p.add_argument("--no-materialize", action="store_true", help="Keep dense reconstructed matrices instead of low-rank blocks")

    sub.add_parser("voices", help="Show tested showcase voices")

    info_p = sub.add_parser("info", help="Show KKR5 binary container metadata")
    info_p.add_argument("--model", "-m", help="Path to .pbin checkpoint")

    args = parser.parse_args()
    if not args.command:
        parser.print_help()
        sys.exit(1)

    try:
        if args.command == "speak":
            cmd_speak(args)
        elif args.command == "voices":
            cmd_voices(args)
        elif args.command == "info":
            cmd_info(args)
    except KeyboardInterrupt:
        print("\nInterrupted by user", file=sys.stderr)
        sys.exit(1)
    except Exception as exc:
        print(f"Error: {str(exc).strip() or type(exc).__name__}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

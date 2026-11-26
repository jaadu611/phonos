#!/usr/bin/env python3
"""
Phonos: Command line interface for 44.1kHz speech restoration and enhancement.
Loads PHN2 mixed-precision binaries (phonos_v2.0.pbin, zero bitsandbytes dependency)
with low-rank materialized Conv2d UNet blocks, or falls back to legacy
phonos_v1.0.pt mixed NF4/FP8 bundles.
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


MODEL_CANDIDATES = ("phonos_v2.0.pbin", "phonos_v1.0.pt")
RELEASE_URLS = {
    "phonos_v2.0.pbin": "https://github.com/jaadu611/phonos/releases/download/v2.0/phonos_v2.0.pbin",
    "phonos_v1.0.pt": "https://github.com/jaadu611/phonos/releases/download/v1.0/phonos_v1.0.pt",
}


def main():
    """Parse CLI arguments and dispatch audio enhancement or inspection."""
    if len(sys.argv) > 1 and not any(a in ("enhance", "info", "-h", "--help") for a in sys.argv[1:]):
        sys.argv.insert(1, "enhance")

    parser = argparse.ArgumentParser(
        prog="phonos",
        description="Phonos v2.0: Ultra-Compact 44.1kHz Speech Restoration & Enhancement",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python cli.py recording.wav -o restored.wav
  python cli.py enhance recording.wav --no-exciter -o restored.wav
  python cli.py enhance recording.wav --device cpu --model checkpoints/phonos_v2.0.pbin -o restored_cpu.wav
  python cli.py info recording.wav
  python cli.py info checkpoints/phonos_v2.0.pbin
        """,
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    enhance_parser = subparsers.add_parser("enhance", help="Restore and enhance degraded speech")
    enhance_parser.add_argument("input", help="Input audio file path")
    enhance_parser.add_argument("--output", "-o", help="Output file path (default: <input>_restored.wav)")
    enhance_parser.add_argument("--model", "-m", help="Explicit path to .pbin or legacy .pt checkpoint")
    enhance_parser.add_argument("--device", "-d", default="auto", choices=["auto", "cuda", "cpu"], help="Execution device")
    enhance_parser.add_argument(
        "--chunk-size",
        type=float,
        default=5.0,
        help="Chunk duration in seconds (default: 5.0, keeps peak VRAM low)",
    )
    enhance_parser.add_argument(
        "--no-exciter",
        action="store_true",
        help="Disable harmonic presence exciter and output raw neural restoration",
    )
    enhance_parser.add_argument(
        "--materialize",
        action="store_true",
        help="Expand SVD Conv2d blocks into 2-layer bottleneck modules instead of fusing at load",
    )

    info_parser = subparsers.add_parser("info", help="Show audio or PHN2 container metadata")
    info_parser.add_argument("input", help="Audio file (.wav/.flac/etc.) or .pbin model file path")

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(1)

    try:
        if args.command == "enhance":
            cmd_enhance(args)
        elif args.command == "info":
            cmd_info(args)
    except KeyboardInterrupt:
        print("\nInterrupted by user", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        err_msg = str(e).strip() or type(e).__name__
        print(f"Error: {err_msg}", file=sys.stderr)
        sys.exit(1)


def _resolve_model_path(explicit_path: str | None = None) -> Path:
    """Resolve checkpoint across checkpoints/, ~/models/, and repository root."""
    if explicit_path:
        p = Path(explicit_path).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"Model checkpoint not found: {p}")
        return p

    repo_root = Path(__file__).resolve().parent
    search_dirs = [repo_root / "checkpoints", Path.home() / "models", repo_root]
    for directory in search_dirs:
        for fname in MODEL_CANDIDATES:
            candidate = directory / fname
            if candidate.is_file():
                return candidate

    fallback = repo_root / "checkpoints" / MODEL_CANDIDATES[0]
    if download_checkpoint(fallback):
        return fallback
    raise FileNotFoundError(f"Could not locate {MODEL_CANDIDATES[0]} (or fallback weights) in checkpoints/ or ~/models/.")


def _read_phn2_container(path: Path, with_blob: bool = True) -> tuple[dict, memoryview | None]:
    """Read PHN2 header metadata and optionally keep the tensor payload."""
    if with_blob:
        raw = path.read_bytes()
        if raw[:4] != b"PHN2":
            raise ValueError(f"Invalid PHN2 container header in {path}")
        hdr_len = struct.unpack("<Q", raw[4:12])[0]
        manifest = json.loads(raw[12 : 12 + hdr_len].decode("utf-8"))
        return manifest, memoryview(raw)[12 + hdr_len :]

    # Read only the fixed header + JSON manifest when inspecting .pbin files
    with path.open("rb") as f:
        prefix = f.read(12)
        if len(prefix) < 12 or prefix[:4] != b"PHN2":
            raise ValueError(f"Invalid PHN2 container header in {path}")
        hdr_len = struct.unpack("<Q", prefix[4:12])[0]
        manifest = json.loads(f.read(hdr_len).decode("utf-8"))
    return manifest, None


def _slice_bytes(blob: memoryview, ref: list[int]) -> bytes:
    """Slice contiguous bytes using an [offset, length] reference from a PHN2 header."""
    off, length = ref
    return bytes(blob[off : off + length])


def _decode_grouped_int(data_bytes: bytes, sc_bytes: bytes, n: int, gs: int, bits: int, shape: list[int]):
    """Unpack group-wise symmetric INT4 (nibble), INT5 (5B/8w), or INT6 (3B/4w) weights."""
    import torch

    qmax = (1 << (bits - 1)) - 1
    packed = np.frombuffer(data_bytes, dtype=np.uint8)

    if bits == 4:
        q = np.empty(packed.size * 2, dtype=np.float32)
        q[0::2] = ((packed >> 4) & 0x0F).astype(np.int16) - qmax
        q[1::2] = (packed & 0x0F).astype(np.int16) - qmax
    elif bits == 5:
        rem = (-packed.size) % 5
        if rem:
            packed = np.concatenate([packed, np.zeros(rem, dtype=np.uint8)])
        n_blk = packed.size // 5
        blk = np.zeros((n_blk, 8), dtype=np.uint8)
        blk[:, :5] = packed.reshape(n_blk, 5)
        u64 = blk.view(np.uint64).reshape(-1)
        q_blk = np.empty((n_blk, 8), dtype=np.float32)
        for i in range(8):
            q_blk[:, i] = ((u64 >> np.uint64(5 * i)) & np.uint64(0x1F)).astype(np.int16) - qmax
        q = q_blk.reshape(-1)
    elif bits == 6:
        rem = (-packed.size) % 3
        if rem:
            packed = np.concatenate([packed, np.zeros(rem, dtype=np.uint8)])
        n_blk = packed.size // 3
        blk = np.zeros((n_blk, 4), dtype=np.uint8)
        blk[:, :3] = packed.reshape(n_blk, 3)
        u32 = blk.view(np.uint32).reshape(-1)
        q_blk = np.empty((n_blk, 4), dtype=np.float32)
        for i in range(4):
            q_blk[:, i] = ((u32 >> np.uint32(6 * i)) & np.uint32(0x3F)).astype(np.int16) - qmax
        q = q_blk.reshape(-1)
    else:
        raise ValueError(f"Unsupported grouped integer bit-width: {bits}")

    q = q[:n]
    scales = np.frombuffer(sc_bytes, dtype=np.float16).astype(np.float32)
    pad = (gs - (n % gs)) % gs
    if pad:
        q = np.concatenate([q, np.zeros(pad, dtype=np.float32)])
    deq = (q.reshape(-1, gs) * scales[:, None]).reshape(-1)[:n]
    return torch.from_numpy(deq.copy()).reshape(tuple(shape))


def _decode_phn2_entry(entry: dict, blob: memoryview):
    """Recursively decode one PHN2 manifest tensor entry into a PyTorch tensor."""
    import torch

    kind = entry["type"]
    shape = entry["shape"]

    if kind == "raw":
        np_dt = {
            "torch.int64": np.int64,
            "torch.int32": np.int32,
            "torch.float32": np.float32,
            "torch.float16": np.float16,
            "torch.bool": np.bool_,
        }[entry["dtype"]]
        arr = np.frombuffer(_slice_bytes(blob, entry["data"]), dtype=np_dt).copy().reshape(tuple(shape))
        return torch.from_numpy(arr)

    if kind == "fp16":
        arr = np.frombuffer(_slice_bytes(blob, entry["data"]), dtype=np.float16).astype(np.float32).copy()
        return torch.from_numpy(arr).reshape(tuple(shape))

    if kind == "int8":
        qi = np.frombuffer(_slice_bytes(blob, entry["data"]), dtype=np.int8).astype(np.float32)
        sc = np.frombuffer(_slice_bytes(blob, entry["sc"]), dtype=np.float16).astype(np.float32)
        if len(shape) <= 1:
            return torch.from_numpy((qi * float(sc[0])).copy()).reshape(tuple(shape))
        return torch.from_numpy((qi.reshape(shape[0], -1) * sc[:, None]).reshape(tuple(shape)).copy())

    if kind in ("int4", "int5", "int6"):
        return _decode_grouped_int(
            _slice_bytes(blob, entry["data"]),
            _slice_bytes(blob, entry["sc"]),
            entry["n"],
            entry["gs"],
            int(kind[3:]),
            shape,
        )

    if kind == "svd":
        a = _decode_phn2_entry(entry["A"], blob)
        b = _decode_phn2_entry(entry["B"], blob)
        return (a @ b).reshape(tuple(shape))

    if kind.startswith("sparse_"):
        total = int(np.prod(shape))
        mask_packed = np.frombuffer(_slice_bytes(blob, entry["bitmask"]), dtype=np.uint8)
        nz_mask = np.unpackbits(mask_packed)[:total].astype(bool)
        vals = _decode_phn2_entry(entry["payload"], blob)
        flat = torch.zeros(total, dtype=torch.float32)
        flat[torch.from_numpy(nz_mask)] = vals
        return flat.reshape(tuple(shape))

    raise ValueError(f"Unsupported PHN2 tensor type: {kind}")


def load_phn2_checkpoint(path: Path, materialize: bool = False) -> tuple[dict, dict, dict]:
    """Read a PHN2 binary (.pbin) into generator/vocoder state dicts and optional SVD factors."""
    manifest, blob = _read_phn2_container(path, with_blob=True)

    gen_sd, voc_sd, svd_factors = {}, {}, {}
    for entry in manifest["generator"]:
        name = entry["name"]
        if entry["type"] == "svd":
            a = _decode_phn2_entry(entry["A"], blob)
            b = _decode_phn2_entry(entry["B"], blob)
            if materialize:
                svd_factors[name] = (a, b)
            else:
                gen_sd[name] = (a @ b).reshape(tuple(entry["shape"]))
        else:
            gen_sd[name] = _decode_phn2_entry(entry, blob)

    for entry in manifest["vocoder"]:
        voc_sd[entry["name"]] = _decode_phn2_entry(entry, blob)

    return gen_sd, voc_sd, svd_factors


def _fold_vocoder_weight_norm(voc_model) -> None:
    """Fold ParametrizationList weight normalization cleanly into Conv1d/ConvTranspose1d parameters."""
    import torch

    for mod in list(voc_model.modules()):
        if hasattr(mod, "parametrizations") and "weight" in mod.parametrizations:
            torch.nn.utils.parametrize.remove_parametrizations(mod, "weight", leave_parametrized=True)
            w = mod.weight.detach().clone()
            delattr(mod, "weight")
            mod.register_parameter("weight", torch.nn.Parameter(w))


def _materialize_unet_svd(generator, svd_factors: dict) -> None:
    """Replace SVD-compressed UNet Conv2d layers with 2-stage low-rank bottleneck blocks."""
    import torch.nn as nn

    for key, (a, b) in svd_factors.items():
        mod_path = key.rsplit(".weight", 1)[0]
        parts = mod_path.split(".")
        parent = generator
        for part in parts[:-1]:
            parent = getattr(parent, part)
        conv = getattr(parent, parts[-1])

        c_out, c_in, kh, kw = conv.weight.shape
        rank = int(a.shape[1])
        c1 = nn.Conv2d(
            c_in,
            rank,
            kernel_size=(kh, kw),
            stride=conv.stride,
            padding=conv.padding,
            dilation=conv.dilation,
            bias=False,
        )
        c2 = nn.Conv2d(rank, c_out, kernel_size=1, bias=(conv.bias is not None))
        c1.weight.data.copy_(b.view(rank, c_in, kh, kw).to(dtype=conv.weight.dtype, device=conv.weight.device))
        c2.weight.data.copy_(a.view(c_out, rank, 1, 1).to(dtype=conv.weight.dtype, device=conv.weight.device))
        if conv.bias is not None:
            c2.bias.data.copy_(conv.bias.data)
        setattr(parent, parts[-1], nn.Sequential(c1, c2).to(conv.weight.device))


def _install_voicefixer_package_stubs() -> None:
    """Stub voicefixer package roots so importing submodules skips 597 MB Zenodo auto-downloads."""
    import importlib.util
    import types

    if "voicefixer.restorer" in sys.modules and "voicefixer.vocoder" in sys.modules:
        return
    spec = importlib.util.find_spec("voicefixer")
    if spec is None or not spec.submodule_search_locations:
        raise ImportError("Could not locate installed 'voicefixer' package.")
    vf_root = Path(next(iter(spec.submodule_search_locations)))
    for pkg_name, subdir in (
        ("voicefixer", None),
        ("voicefixer.restorer", "restorer"),
        ("voicefixer.vocoder", "vocoder"),
    ):
        if pkg_name not in sys.modules:
            pkg = types.ModuleType(pkg_name)
            pkg.__path__ = [str(vf_root / subdir if subdir else vf_root)]
            pkg.__package__ = pkg_name
            sys.modules[pkg_name] = pkg


def _build_empty_vocoder(sample_rate: int = 44100):
    """Build VoiceFixer Vocoder skeleton without reading ~/.cache/voicefixer/synthesis_module."""
    import torch
    from voicefixer.vocoder.base import Vocoder
    from voicefixer.vocoder.config import Config
    from voicefixer.vocoder.model.generator import Generator

    Config.refresh(sample_rate)
    voc = Vocoder.__new__(Vocoder)
    torch.nn.Module.__init__(voc)
    voc.rate = sample_rate
    voc.model = Generator(Config.cin_channels)
    voc.model.eval()
    voc.weight_torch = Config.get_mel_weight_torch(percent=1.0)[None, None, None, ...]
    for p in voc.model.parameters():
        p.requires_grad = False
    return voc


def _init_empty_voicefixer():
    """Instantiate VoiceFixer and neural skeleton with zero Zenodo checkpoint download or torch.load."""
    import torch

    _install_voicefixer_package_stubs()
    import voicefixer.restorer.model as vf_restorer_model
    from voicefixer.base import VoiceFixer as VFWrapper

    orig_vocoder_cls = vf_restorer_model.Vocoder
    try:
        vf_restorer_model.Vocoder = _build_empty_vocoder
        fe_model = vf_restorer_model.VoiceFixer(channels=2, sample_rate=44100)
    finally:
        vf_restorer_model.Vocoder = orig_vocoder_cls

    fe_model.eval()
    vf = VFWrapper.__new__(VFWrapper)
    torch.nn.Module.__init__(vf)
    vf._model = fe_model
    return vf


def safe_trim_center(est, ref):
    """Align estimation tensor duration to reference samples by center cropping or padding."""
    import torch

    target_len = ref.shape[-1]
    if est.shape[-1] > target_len:
        diff = est.shape[-1] - target_len
        left = diff // 2
        return est[..., left : left + target_len]
    elif est.shape[-1] < target_len:
        diff = target_len - est.shape[-1]
        left = diff // 2
        return torch.nn.functional.pad(est, (left, diff - left))
    return est


def apply_harmonic_exciter(
    wav: np.ndarray,
    sample_rate: int = 44100,
    cutoff_hz: float = 4000.0,
    drive: float = 1.5,
    blend: float = 0.30,
) -> np.ndarray:
    """
    Restore vocal presence and high-frequency air.
    Filters audio above cutoff_hz with a Butterworth highpass, applies soft tanh saturation
    to synthesize harmonic overtones, and blends the result back with peak limiting.
    """
    from scipy.signal import butter, sosfilt

    sos = butter(4, cutoff_hz, "highpass", fs=sample_rate, output="sos")
    highs = sosfilt(sos, wav)
    sat_highs = np.tanh(highs * drive)
    excited = wav + blend * sat_highs
    peak = np.max(np.abs(excited))
    if peak > 1.0:
        excited = (excited / peak) * 0.98
    return excited.astype(np.float32)


def restore_voicefixer_16bit(
    vf,
    input_path: Path,
    output_path: Path,
    cuda: bool = True,
    chunk_size: float = 5.0,
    exciter: bool = True,
):
    """
    Restore degraded audio in chunks using VoiceFixer with FP16 autocast on CUDA.
    Applies neural denoising and dereverberation, vocoder harmonic synthesis,
    and optional high-frequency harmonic presence excitation.
    """
    if not math.isfinite(chunk_size) or chunk_size <= 0:
        raise ValueError("--chunk-size must be a positive finite number.")

    import torch
    _install_voicefixer_package_stubs()
    from voicefixer.restorer.model import from_log
    from voicefixer.tools.pytorch_util import tensor2numpy

    with torch.no_grad():
        wav_10k = vf._load_wav(str(input_path), sample_rate=44100)
        if wav_10k.shape[0] == 0:
            raise ValueError(f"Input audio is empty: {input_path}")

        use_cuda = cuda and torch.cuda.is_available()
        vf._model = vf._model.cuda() if use_cuda else vf._model.cpu()
        vf._model.eval()

        res = []
        seg_length = max(1, int(44100 * chunk_size))
        break_point = seg_length
        while break_point < wav_10k.shape[0] + seg_length:
            segment = wav_10k[break_point - seg_length : break_point]

            # Symmetrically pad segments under 2048 samples to satisfy STFT reflection bounds (n_fft // 2 = 1024)
            if len(segment) < 2048:
                total_pad = 2048 - len(segment)
                left_pad = total_pad // 2
                right_pad = total_pad - left_pad
                seg_input = np.pad(segment, (left_pad, right_pad))
            else:
                seg_input = segment

            sp, mel_noisy = vf._pre(vf._model, seg_input, cuda=use_cuda)
            del sp

            gen = vf._model.generator
            with torch.amp.autocast("cuda", enabled=use_cuda):
                clean = gen.denoiser(mel_noisy) * mel_noisy
                clean_log = torch.log10(torch.clamp(clean, min=1e-8))
                mel_log = torch.log10(torch.clamp(mel_noisy, min=1e-8))
                unet_in = torch.cat([mel_log, clean_log], dim=1)
                denoised_mel = from_log(gen.unet(unet_in)["mel"] + clean_log).float()
                del clean, clean_log, mel_log, unet_in

            out = vf._model.vocoder(denoised_mel, cuda=use_cuda)
            del denoised_mel
            trimmed = safe_trim_center(out, segment)
            res.append(trimmed.cpu())
            del out, trimmed
            if use_cuda:
                torch.cuda.empty_cache()
            break_point += seg_length

        np_wav = np.asarray(tensor2numpy(torch.cat(res, -1).squeeze(0)), dtype=np.float32).squeeze()
        if exciter:
            np_wav = apply_harmonic_exciter(np_wav, sample_rate=44100)
        # Keep peak strictly below 1.0 before PCM_16 quantization to avoid full-scale int16 wrap clicks
        peak = float(np.max(np.abs(np_wav)))
        if peak >= 1.0:
            np_wav = (np_wav / peak) * 0.98
        sf.write(str(output_path), np_wav, 44100, subtype="PCM_16")


def download_checkpoint(dest_path: Path):
    """Download quantized model weights from GitHub Releases if not present locally."""
    url = RELEASE_URLS.get(dest_path.name)
    if not url:
        print(f"Error: No GitHub Release URL configured for {dest_path.name}.", file=sys.stderr)
        return False

    import urllib.request

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_name(dest_path.name + ".part")
    print(f"Model checkpoint not found locally. Downloading {dest_path.name} from GitHub Releases...")
    print(f"  Source: {url}")

    try:
        with urllib.request.urlopen(url, timeout=30) as resp, tmp_path.open("wb") as out_f:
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
        print(f"Error: Could not automatically download {dest_path.name}. Please place it in {dest_path.parent}", file=sys.stderr)
        return False


def _load_legacy_pt_checkpoint(vf, ckpt_path: Path, use_cuda: bool) -> str:
    """Dequantize and load legacy phonos_v1.0.pt mixed NF4/FP8 weights into VoiceFixer."""
    import torch

    try:
        import bitsandbytes.functional as Fbnb
    except ImportError as exc:
        raise RuntimeError("Legacy .pt checkpoints require bitsandbytes (`pip install bitsandbytes>=0.42.0`).") from exc

    torch.serialization.add_safe_globals([Fbnb.QuantState])
    bundle = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    gen_weights = bundle["generator"]["weights"]
    gen_meta = bundle["generator"]["meta"]
    gen_sd = vf._model.generator.state_dict()
    for k, v in gen_weights.items():
        if k in gen_sd:
            m = gen_meta[k]
            if m["type"] == "nf4":
                deq = Fbnb.dequantize_nf4(v.cuda() if use_cuda else v, m["state"])
                if m["pad"] > 0:
                    deq = deq[: -m["pad"]]
                gen_sd[k].copy_(deq.view(m["orig_shape"]).to(gen_sd[k].dtype))
            else:
                gen_sd[k].copy_((v.float() / m["scale"]).to(gen_sd[k].dtype))
    vf._model.generator.load_state_dict(gen_sd)

    voc_bundle = bundle["vocoder"]
    voc_sd = vf._model.vocoder.state_dict()
    for k, v in voc_bundle["weights"].items():
        mapped_k = "model." + k
        mapped_k = mapped_k.replace(".weight_g", ".parametrizations.weight.original0").replace(
            ".weight_v", ".parametrizations.weight.original1"
        )
        if mapped_k in voc_sd:
            scale = voc_bundle["scales"].get(k, 1.0)
            voc_sd[mapped_k].copy_((v.float() / scale).to(voc_sd[mapped_k].dtype))
    vf._model.vocoder.load_state_dict(voc_sd)
    size_mb = ckpt_path.stat().st_size / (1024**2)
    return f"Loaded {ckpt_path.name} ({size_mb:.1f} MB Legacy Mixed NF4/FP8)"


def cmd_enhance(args):
    """Load compressed Phonos checkpoint into VoiceFixer and restore speech in the target file."""
    input_path = Path(args.input)
    if not input_path.is_file():
        print(f"Error: File not found: {input_path}", file=sys.stderr)
        sys.exit(1)

    chunk_size = getattr(args, "chunk_size", 5.0)
    if not math.isfinite(chunk_size) or chunk_size <= 0:
        raise ValueError("--chunk-size must be a positive finite number.")

    output_path = Path(args.output) if args.output else input_path.parent / f"{input_path.stem}_restored.wav"
    if output_path.is_dir():
        raise IsADirectoryError(f"Output path is a directory: {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    import torch

    use_cuda = (args.device == "cuda") or (args.device == "auto" and torch.cuda.is_available())
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested (--device cuda) but no GPU is available.")
    device_name = torch.cuda.get_device_name(0) if use_cuda else "CPU"

    print("Pipeline: Universal 44.1kHz Speech Restoration (Denoise + Dereverb + Formant Synthesis)")
    print("Initializing Phonos neural architecture...")
    vf = _init_empty_voicefixer()

    ckpt_path = _resolve_model_path(args.model)
    size_mib = ckpt_path.stat().st_size / (1024**2)

    if ckpt_path.suffix == ".pbin":
        _fold_vocoder_weight_norm(vf._model.vocoder.model)
        materialize = getattr(args, "materialize", False)
        gen_sd, voc_sd, svd_factors = load_phn2_checkpoint(ckpt_path, materialize=materialize)
        missing, unexpected = vf._model.generator.load_state_dict(gen_sd, strict=not materialize)
        if unexpected or set(missing) != set(svd_factors.keys()):
            raise RuntimeError(f"PHN2 generator state mismatch: missing={missing}, unexpected={unexpected}")
        vf._model.vocoder.load_state_dict(voc_sd, strict=True)
        if materialize and svd_factors:
            _materialize_unet_svd(vf._model.generator, svd_factors)
        ckpt_info = f"Loaded {ckpt_path.name} ({size_mib:.2f} MiB PHN2 Mixed-Precision + Low-Rank SVD)"
        del gen_sd, voc_sd, svd_factors
    elif ckpt_path.suffix == ".pt":
        ckpt_info = _load_legacy_pt_checkpoint(vf, ckpt_path, use_cuda)
    else:
        raise ValueError(f"Unsupported checkpoint format '{ckpt_path.suffix}'. Expected .pbin or legacy .pt.")

    if use_cuda:
        torch.cuda.empty_cache()

    print(f"Model Checkpoint: {ckpt_info}")
    accel_note = " (16-bit Tensor Core Accelerated)" if use_cuda else ""
    print(f"Processing on {device_name}{accel_note}...")

    t0 = time.perf_counter()
    restore_voicefixer_16bit(
        vf=vf,
        input_path=input_path,
        output_path=output_path,
        cuda=use_cuda,
        chunk_size=chunk_size,
        exciter=not getattr(args, "no_exciter", False),
    )
    elapsed = time.perf_counter() - t0

    info = sf.info(str(output_path))
    speed = info.duration / elapsed if elapsed > 0 else 0.0
    print(f"Done in {elapsed:.2f}s ({speed:.1f}x real-time).")
    print(f"Restored 44.1kHz studio audio saved to: {output_path}")


def cmd_info(args):
    """Display audio metadata or PHN2 packed binary container inspection."""
    path = Path(args.input)
    if not path.is_file():
        print(f"Error: File not found: {path}", file=sys.stderr)
        sys.exit(1)

    if path.suffix == ".pbin":
        manifest, _ = _read_phn2_container(path, with_blob=False)
        counts: dict[str, int] = {}
        for section in ("generator", "vocoder"):
            for entry in manifest[section]:
                counts[entry["type"]] = counts.get(entry["type"], 0) + 1
        print(f"\nPhonos PHN2 Checkpoint: {path}")
        print(f"  Version:     {manifest.get('version', '2.0')} ({manifest.get('sample_rate', 44100)} Hz)")
        print(f"  File Size:   {path.stat().st_size / (1024**2):.2f} MiB")
        print(f"  Tensors:     gen={len(manifest['generator'])}, voc={len(manifest['vocoder'])}")
        print(f"  Encoding:    {counts}\n")
        return

    if path.suffix == ".pt":
        print(f"\nLegacy Checkpoint: {path} ({path.stat().st_size / (1024**2):.2f} MiB PyTorch NF4/FP8 bundle)\n")
        return

    info = sf.info(str(path))
    print(f"\nAudio File Metadata: {path.name}")
    print(f"  Duration:     {info.duration:.2f} seconds")
    print(f"  Sample Rate:  {info.samplerate} Hz")
    print(f"  Channels:     {info.channels}")
    print(f"  Format:       {info.format} ({info.subtype})")
    print(f"  Frames:       {info.frames:,}\n")


if __name__ == "__main__":
    main()

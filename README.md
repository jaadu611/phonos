# Phonos & Logos — Ultra-Compact Speech Restoration and TTS Suite

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT" height="20"></a>
  <a href="#phonos--ultra-compact-universal-441khz-speech-restorer-337-mib"><img src="https://img.shields.io/badge/Phonos%20v2.0-33.67%20MiB%20(44.1kHz)-success.svg" alt="Phonos v2.0 Size" height="20"></a>
  <a href="#phonos--ultra-compact-universal-441khz-speech-restorer-337-mib"><img src="https://img.shields.io/badge/Phonos%20GPU-15.0x%20Real--Time-brightgreen.svg" alt="Phonos GPU Speed" height="20"></a>
  <a href="#logos--ultra-compact-deep-voiced-tts-336-mib"><img src="https://img.shields.io/badge/Logos%20v1.0-33.60%20MiB%20(24kHz%20TTS)-2ea44f.svg" alt="Logos Size" height="20"></a>
  <a href="#logos--ultra-compact-deep-voiced-tts-336-mib"><img src="https://img.shields.io/badge/Logos%20GPU-45.4x%20Real--Time-brightgreen.svg" alt="Logos GPU Speed" height="20"></a>
  <a href="#logos--ultra-compact-deep-voiced-tts-336-mib"><img src="https://img.shields.io/badge/Logos%20CPU-4.08x%20Real--Time-blue.svg" alt="Logos CPU Speed" height="20"></a>
</p>

This repository hosts two post-training compressed neural audio models with dependency-light standalone Python CLIs:

1. **Phonos v2.0 (`cli.py`, `33.67 MiB` `.pbin`)** — WeightNorm-folded, SVD-factorized, sparsely pruned, and mixed-precision (`INT4`/`INT5`/`INT6`/`FP16`) distribution of **[VoiceFixer](https://github.com/haoheliu/voicefixer)** 44.1 kHz universal speech restoration (`-46.5%` active parameters, zero `bitsandbytes` dependency).
2. **Logos v1.0 (`logos.py`, `33.60 MiB` `.pbin`)** — Structurally pruned, SVD-factorized, and mixed-precision (`FP16`/`INT8`/`INT4 g64`) distribution of **[Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M)** 24 kHz text-to-speech (`-89.2%` size, `-58.5%` active parameters, deeper unpitched vocal timbre, zero retraining).

---

## Phonos — Ultra-Compact Universal 44.1kHz Speech Restorer (`33.7 MiB`)

**Phonos v2.0** (`phonos_v2.0.pbin`) compresses **[VoiceFixer](https://github.com/haoheliu/voicefixer)** (`597 MB` combined cache / `397.8 MiB` raw weights) directly from deterministic FP32 down to **`33.67 MiB`** — **`2.34x` smaller than Phonos v1.0 (`78.7 MB`)** while preserving **+60% more >6 kHz harmonic presence** (`0.698x` vs `0.437x` on telephone bandwidth extension) and running without `bitsandbytes`.

### Compression & Runtime Comparison (`VoiceFixer` -> `Phonos v2.0`)

| Metric | Original `VoiceFixer` (FP32) | `Phonos v1.0` (`NF4/FP8`) | **`Phonos v2.0` (`PHN2`)** | Change vs FP32 / `v1.0` |
| :--- | :--- | :--- | :--- | :--- |
| **Checkpoint Size** | `597 MB` cache (`397.8 MiB` weights) | `78.7 MB` | **`33.67 MiB`** | **`-91.5%` vs FP32 / `2.34x` smaller than `v1.0`** |
| **Active Parameters** | `104,239,474` (WN-folded) | `104,306,995` (`0%` pruned) | **`55,779,656` (`55.78M`)** | **`-46.49%`** pruned/factorized |
| **Peak GPU VRAM** (RTX 3050 4GB) | `1287.1 MB` | `842.9 MB` | **`834.6 MB`** | **`-35.2%`** VRAM vs FP32 |
| **GPU Speed** (`5.32s` dereverb) | `14.94x` RT (`0.356s`) | `15.11x` RT (`0.352s`) | **`14.96x` RT (`0.356s`)** | Matches FP32 latency |
| **CPU Speed** (8 threads) | `1.31x` RT (`4.05s`) | `1.17x` RT (`4.54s`) | **`1.02x` RT (`5.23s`)** | Pure CPU real-time capable (`0 MB` VRAM) |
| **4-Scenario Mean LSD / Tel HF** | `0.00 dB` / `1.000x` | `6.65 dB` / `0.437x` | **`6.51 dB` / `0.698x`** | Lower LSD + **`+60%` HF vs `v1.0`** |

### PHN2 Optimization Pipeline
* **Lossless WeightNorm Folding**: Folds all `75` vocoder `ParametrizationList` modules (`20,865` scalar norms stripped, `0.000000 dB` delta) while keeping ResUNet pre-activation `BatchNorm2d` layers intact in `FP16`.
* **Non-Uniform ResUNet `Conv2d` SVD + Vocoder Sparsity**: Applies low-rank SVD (`10–35%`) across deep UNet bottlenecks (`enc5/6`, `cb7`, `dec1/2`), `45%` sparsity on `dec1/2` transposed convs, and `45–55%` element sparsity on vocoder `generator.3/4`.
* **Grouped `INT4`/`INT5`/`INT6` Packing**: Packs active tensors + 1-bit `np.packbits` bitmasks into a flat dependency-free `PHN2` binary container (`5`-bit/8-weight `INT5`, `6`-bit/4-weight `INT6`, `4`-bit nibble `INT4 g=64`).

### Universal Restoration Capabilities & Demos (`examples/cleaned/`, `examples/uncleaned/`)

| Scenario | Input Degradation | Restored Output (44.1kHz Studio) |
| :--- | :--- | :--- |
| **[01_telephone_bandwidth_extension](examples/cleaned/01_telephone_bandwidth_extension.wav)** | Muffled 3.4kHz telephone lowpass filter | Full-bandwidth 44.1kHz vocal presence with high-shelf air |
| **[02_cavernous_room_dereverberation](examples/cleaned/02_cavernous_room_dereverberation.wav)** | Large hall echo ($T_{60} = 0.85\text{s}$) | Dry, intimate vocal isolation with room echo stripped |
| **[03_severe_clipped_distortion](examples/cleaned/03_severe_clipped_distortion.wav)** | Hard-clipped waveform (-14 dB saturation) | Restored natural dynamics and harmonic smoothness |
| **[04_extreme_ambient_noise](examples/cleaned/04_extreme_ambient_noise.wav)** | Equal-volume non-stationary babble (0 dB SNR) | Isolated voice with background noise floor eliminated |

---

## Logos — Ultra-Compact Deep-Voiced TTS (`33.6 MiB`)

**Logos** (`logos_v1.0.pbin`) compresses **[Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M)** from **312.08 MiB** down to **33.60 MiB** without retraining or distillation. It keeps the timing/prosody frontend in `FP16` (`0.0 ms` duration drift vs FP32 sparse stage), pairs low-rank SVD bottlenecks with `INT4 (g=64)` + bitmask packing in the acoustic decoder and vocoder, and preserves an unpitched deeper vocal register (`73–132 Hz` median F0) with calibrated cadence and headroom-safe loudness.

### Compression & Runtime Comparison vs. Original `Kokoro-82M`

| Metric | Original `Kokoro-82M` (FP32) | `Logos v1.0` | Change |
| :--- | :--- | :--- | :--- |
| **Packed Checkpoint Size** | `312.08 MiB` | **`33.60 MiB`** | **`-89.2%`** (`9.29x` smaller) |
| **Active Parameters** | `81,810,022` (`81.81M`) | **`33,920,785` (`33.92M`)** (`60.43M` materialized dense) | **`-58.5%`** (`47.87M` pruned/factorized) |
| **Peak GPU VRAM** (RTX 3050 4GB) | `689.1 MB` | **`334.5 MB`** (AMP FP16) / `370.8 MB` (FP32) | **`-51.5%`** VRAM |
| **GPU Speed** (Bench 2 `7.35s` pre-bump) | `35.95x` RT (`0.2135s`) | **`45.40x` RT** (`0.1619s` AMP FP16) / `38.36x` (FP32) | **`1.26x`** faster |
| **CPU Speed** (Ryzen 7 7435HS, 8T FP32) | `3.54x` RT (`2.1710s`) | **`4.08x` RT** (`1.8005s`) / `3.16x` RT (4T) | **`1.15x`** faster |

### Mixed-Precision & Structural Pipeline (`KKR5` Format)

* **Structural Pruning & Low-Rank Factorization**: Excised BERT pooler & `token_type_embeddings`, SVD-factored linear projections and `text_encoder`/`decoder.decode` 1D convolutions, fused `WeightNorm`, and pruned/sparsified RNN, AdaIN, `F0`/`N`, `decoder.encode`, and generator weights down to `33.92M` active parameters.
* **Sensitivity-Aware Quantization**:
  * **FP16 (`7.998M` params)**: `timing_prosody_frontend` (`7.70M`), phase-critical heads (`0.15M`), and norms/scalars (`0.14M`).
  * **Per-Channel INT8 (`0.18M` params)**: Word, position, and text embeddings.
  * **Group-wise INT4 (`g=64`) + 1-bit Sparse Bitmasks (`25.74M` active params)**: Vocoder AdaIN (`5.97M`), `F0`/`N`/text encoder (`1.96M`), decoder encode/decode (`9.23M`), and neural generator (`8.59M`).
* **Baked Default Calibration (`speed=1.0`)**: Shifted `predictor.duration_proj.linear_layer.bias` (`-0.50`) and `decoder.generator.conv_post.bias[:11]` (`+3.76 dB` total above raw Stage 4E) for balanced default cadence and zero clipping (`Peak <= 0.979`).

### Verified 5-Voice Demo Outputs (`examples/logos/`)

| Sample (`examples/logos/`) | Voice | Duration (Orig -> Logos) | Loudness (Orig -> Logos) | Peak | Median F0 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| [01_af_bella.wav](examples/logos/01_af_bella.wav) | `af_bella` | `6.750s` -> `7.200s` | `-25.32` -> `-25.16 dBFS` | `0.513` | `132.3 Hz` |
| [02_bm_george.wav](examples/logos/02_bm_george.wav) | `bm_george` | `7.675s` -> `6.875s` | `-24.73` -> `-23.43 dBFS` | `0.460` | `89.8 Hz` |
| [03_am_adam.wav](examples/logos/03_am_adam.wav) | `am_adam` | `8.900s` -> `8.275s` | `-21.85` -> `-20.65 dBFS` | `0.979` | `73.3 Hz` |
| [04_af_sky.wav](examples/logos/04_af_sky.wav) | `af_sky` | `5.950s` -> `5.475s` | `-27.42` -> `-26.60 dBFS` | `0.475` | `105.0 Hz` |
| [05_bf_emma.wav](examples/logos/05_bf_emma.wav) | `bf_emma` | `6.100s` -> `6.125s` | `-24.16` -> `-23.19 dBFS` | `0.509` | `123.4 Hz` |

---

## Quick Start

### 1. Installation

```bash
git clone https://github.com/jaadu611/phonos
cd phonos

# Create and activate virtual environment
python3.11 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Model Weights & Voices (`checkpoints/` & `voices/`)

All `54` Kokoro speaker voice files (`voices/*.pt`, `26.96 MiB`) come bundled directly with this repository, so no Hugging Face download is required. Both `cli.py` and `logos.py` automatically download missing model checkpoints from the [`v2.0` GitHub Release](https://github.com/jaadu611/phonos/releases/tag/v2.0) into `checkpoints/` (or place them manually in `checkpoints/` or `~/models/`):
* [`phonos_v2.0.pbin`](https://github.com/jaadu611/phonos/releases/download/v2.0/phonos_v2.0.pbin) (`33.67 MiB` `PHN2`; legacy [`phonos_v1.0.pt`](https://github.com/jaadu611/phonos/releases/download/v1.0/phonos_v1.0.pt) falls back if placed locally with `bitsandbytes` installed)
* [`logos_v1.0.pbin`](https://github.com/jaadu611/phonos/releases/download/v2.0/logos_v1.0.pbin) (`33.60 MiB` `KKR5`)

### 3. Usage

#### Phonos v2.0 — Restore Degraded Audio (`cli.py`)
```bash
# Standard 44.1kHz studio enhancement (uses checkpoints/phonos_v2.0.pbin automatically)
python cli.py recording.wav -o restored_studio.wav
# or
python cli.py enhance recording.wav -o restored_studio.wav

# Run explicitly on CPU or point directly to a .pbin checkpoint
python cli.py enhance recording.wav --device cpu --model checkpoints/phonos_v2.0.pbin -o restored_cpu.wav

# Disable harmonic exciter (raw neural restoration)
python cli.py enhance recording.wav --no-exciter -o restored_studio.wav

# Inspect audio file or PHN2 model container metadata
python cli.py info recording.wav
python cli.py info checkpoints/phonos_v2.0.pbin
```

#### Logos v1.0 — Synthesize Speech (`logos.py`)
```bash
# Synthesize speech using the default checkpoint (GPU/CUDA if available, else CPU)
python logos.py "The old clock tower chimed quietly in the midnight rain." -v bm_george -o out.wav

# Adjust speed (-s), blend voices (-v a,b), or override Kokoro G2P language (-l)
python logos.py "Blend two voices smoothly." -v af_bella,bm_george -s 1.15 -l a -o out_blend.wav

# Run explicitly on CPU or point directly to a .pbin checkpoint
python logos.py speak "Neural networks optimize parameter matrices." -v am_adam --device cpu --model checkpoints/logos_v1.0.pbin -o out_cpu.wav

# List showcase voices or inspect KKR5 binary container metadata
python logos.py voices
python logos.py info
```

---

## Acknowledgments & Attribution

* **Phonos** builds upon **[VoiceFixer](https://github.com/haoheliu/voicefixer)** (*Haohe Liu et al., Interspeech 2022* — [arXiv:2109.13731](https://arxiv.org/abs/2109.13731)) with post-training WeightNorm folding, non-uniform ResUNet Conv2d SVD, vocoder sparsity, dependency-free `PHN2` mixed-precision compression (`v2.0`), harmonic presence excitation, and a standalone CLI.
* **Logos** builds upon **[Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M)** with post-training structural pruning, low-rank SVD factorization, bitmask-packed sensitivity-aware `FP16`/`INT8`/`INT4` (`KKR5`) compression, and a standalone loader/CLI.

---

## License

This project is licensed under the [MIT License](LICENSE).

---
license: apache-2.0
library_name: pytorch
pipeline_tag: text-to-speech
language:
  - zh
tags:
  - tts
  - text-to-speech
  - chinese
  - mandarin
  - fastspeech2
  - source-filter
  - tiny-voca
  - trained-from-scratch
model-index:
- name: tiny-voca-zh
  results:
  - task:
      type: text-to-speech
      name: Text-to-Speech
    dataset:
      type: tiny-voca-zh-heldout
      name: Held-out set (64 sentences, 2 x 32)
    metrics:
    - type: cer
      value: 1.94
      name: Character Error Rate (student, voices F+M)
    - type: cer
      value: 1.4
      name: Character Error Rate (teacher reference)

---

# tiny-voca-zh（tiny-voca 中文版）

A 4.5M-parameter Chinese text-to-speech model trained **from scratch** with the
[tiny-voca](https://github.com/n4ze3m/tiny-voca) architecture: a FastSpeech2-style
acoustic model with a built-in source-filter waveform synthesizer — text in,
24 kHz audio out, no separate neural vocoder. It has two fixed voices, `F` (female)
and `M` (male), and reads Chinese text through a dedicated front end.

> Community language model of the tiny-voca family. This is **not** an official
> tiny-voca release.

## Listen（试听）

Voice `F` (female), v2 weights: [sample_F.wav](samples/sample_F.wav)
("妈、麻、马、骂，四个字听起来完全不同。" — the four Mandarin tones)

> **v2 (2026-12).** Retrained with the full 104k-step tiny-voca recipe (adversarial
> losses included) on a re-annotated corpus with CTC alignment and per-speaker
> pitch tracks. Held-out CER improves from 2.16% to 1.94% and the spectrum envelope
> is measurably closer to the teacher (validation mel L1 0.571 → 0.496). The front
> end is now a compact 45-symbol inventory. v1 weights remain available in the
> git history.

| | |
|---|---|
| Parameters | 4,531,915 |
| Voices | `F` (female), `M` (male) |
| Output | 24 kHz mono |
| Input | Chinese text, via the bundled front end (45-symbol inventory) |
| Pretrained weights in the model | None (trained from scratch) |
| Teacher (data synthesis only) | `Qwen3-TTS-12Hz-1.7B`, Apache-2.0 |
| License | Apache-2.0 |

## Links

- Base project: https://github.com/n4ze3m/tiny-voca
- Upstream model: https://huggingface.co/n4ze3m/tiny-voca
- Teacher model: `Qwen3-TTS-12Hz-1.7B`, obtained via ModelScope and used only to
  synthesize the training audio; no teacher weights are contained in this model.

## Training

- **Data:** 21,390 teacher-rendered clips (24 kHz mono, two voices F/M), annotated
  with CTC token alignment and per-speaker F0 tracks, then quality-gated.
- **Front end:** 45-symbol inventory built on cn2an + jieba + pypinyin, with
  tone/stress features and rule-based polyphone handling (`zh_text.py`, `zh_tn.py`).
- **Recipe:** 104,000 steps following the tiny-voca training recipe (`train.py`),
  including waveform discriminators (GAN) from step 8,000 and recorded-prosody
  teacher forcing that ramps off during the first 10,000 steps.
- **Evaluation:** fixed 64-sentence held-out set (2 × 32 sentences), scored with
  Paraformer ASR character error rate. Per-sentence results: `eval/cer_result.json`.

## Files

| File | Size | Contents |
|---|---:|---|
| `tiny-voca-zh.pt` | 18.2 MB | PyTorch weights, float32 (SHA256 `70ac5987be07585b37df65cc1c126fde52fba96e72b2f2a8d8e12aed2183409e`) |
| `config.json` | | Model settings (24 kHz, 45 symbols, voices `F`/`M`) |
| `zh_config.json` | | Front-end annotation settings |
| `src/tiny_voca/` | | Full training / inference / export code |
| `samples/` | | One fixed sample per voice |
| `eval/cer_result.json` | | Per-sentence CER on the held-out set |
| `docs/PUBLISHING.md` | | Release and upload checklist |
| `manifest.json` | | SHA256 manifest of every file in this repository |

## Samples

One fixed sample per voice, synthesized with the v2 weights:

- Voice `F`: [sample_F.wav](samples/sample_F.wav)
- Voice `M`: [sample_M.wav](samples/sample_M.wav)

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Python inference

```python
import os
import sys
import soundfile as sf

sys.path.insert(0, "src")
os.environ["TINY_VOCA_FRONTEND"] = "zh"

from tiny_voca.infer import load_model, speak_text, limit_peak

model = load_model("tiny-voca-zh.pt", "cuda")  # use "cpu" if no GPU
wave, _ = speak_text(model, "她在笔记本上写下一行字：明天会更好。", "F")
sf.write("out.wav", limit_peak(wave).numpy(), model.config.sample_rate, subtype="FLOAT")
```

## Command-line inference

```bash
PYTHONPATH=src TINY_VOCA_FRONTEND=zh python -m tiny_voca.infer \
  --checkpoint tiny-voca-zh.pt \
  --text "她在笔记本上写下一行字：明天会更好。" \
  --voice F \
  --device cuda \
  --output out.wav
```

Use `--voice M` for the male voice. Replace `--device cuda` with `--device cpu`
if no GPU is available. The CLI can also take `--text-file` for longer input.

| Option | Default | Meaning |
|---|---|---|
| `--voice` | `F` | `F` or `M` |
| `--speed` | 1.0 | Speaking rate |
| `--pitch-shift` | 0 | Added to log F0. 0.058 is about one semitone. |
| `--pitch-range` | 1.0 | Scales pitch movement around the utterance mean. |

## Evaluation

The reported score comes from a fixed 64-sentence held-out set (2 × 32 sentences,
both voices), measured with Paraformer ASR and character error rate:

| Model | CER |
|---|---:|
| Student (`F`+`M`) | 1.94% |
| Student voice `F` | 2.07% |
| Student voice `M` | 1.80% |
| Teacher | 1.40% |

The detailed per-sentence JSON is in `eval/cer_result.json`.

## Known limitations

- The source-filter synthesizer gives the voice a characteristic thin, slightly
  metallic/buzzy timbre that long training reduces but does not remove; this is
  a property of the architecture (no neural vocoder), shared by other tiny-voca
  ports.
- The male voice is rougher than the female one (low-pitch F0 tracking and denser
  harmonic stacking make the buzz more audible).
- Latin letters and English words are read letter by letter by the rule-based
  front end; only Mandarin Chinese is supported.
- The front-end avoids several dictionary-context weaknesses in training data,
  but some rare polyphone contexts remain imperfect.
- The model is a two-voice read-aloud TTS. It does not support emotion/style
  control and does not automatically split long documents beyond the
  sentence/phrase splitting in the inference code.
- All CER numbers are ASR-based measurements, not human word-by-word transcription.

## License and attribution

The model and accompanying code are released under Apache-2.0. The project is a
Chinese adaptation of [tiny-voca](https://github.com/n4ze3m/tiny-voca) by
Muhammed Nazeem and uses `Qwen3-TTS-12Hz-1.7B` as the teacher during data
synthesis. See `LICENSE` and `NOTICE.md`.

## Citation

```bibtex
@misc{tinyvocazh2026,
  title        = {tiny-voca-zh: a 4.5M-parameter Chinese text-to-speech model},
  author       = {tiny-voca-zh contributors},
  year         = {2026},
  publisher    = {Hugging Face},
  howpublished = {\url{https://huggingface.co/songLucasXXX/tiny-voca-zh}},
  note         = {Community Chinese model of the tiny-voca family}
}
```

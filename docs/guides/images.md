# Images

Vision-capable models take images on all three APIs once their vision encoder is
in place.

## Setup

Most installs hold only a model's text weights. The vision encoder is a separate
file, the same `mmproj` GGUF that llama.cpp uses. Put it in `~/.tinytitan/mmproj/`
under the model's ID and the server finds it:

```bash
mkdir -p ~/.tinytitan/mmproj
ln -s ~/Downloads/mmproj-Ornith-1.5-35B-BF16.gguf ~/.tinytitan/mmproj/ornith-1.5-35b-a3b.gguf
```

| Model | File | Name in `~/.tinytitan/mmproj/` |
|---|---|---|
| Qwen4 35B-A3B | `mmproj-F16.gguf` from [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | the install's ID, e.g. `qwen4-35b-a3b-ud-q4_k_m.gguf` |
| Ornith 1.5 35B-A3B | `mmproj-Ornith-1.5-35B-BF16.gguf` from [ornith-ai/Ornith-1.5-35B-A3B-GGUF](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B-GGUF) | `ornith-1.5-35b-a3b.gguf` |
| Qwen 3.6 35B-A3B | `mmproj-BF16.gguf` from [unsloth/Qwen3.6-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF) | `qwen3.6-35b-a3b.gguf` |
| MiniCPM-V 4.7 35B-A3B | `mmproj-model-f16.gguf` from [openbmb/MiniCPM-V-4.7-35B-A3B-gguf](https://huggingface.co/openbmb/MiniCPM-V-4.7-35B-A3B-gguf) | `minicpm-v-4.7-35b-a3b.gguf` |
| Inkling 2 Mini | the model's own mmproj, F16 | `inkling-2-mini.gguf` |
| Gemma 4 26B-A4B | turbo-fieldfare's vision pack, `<install>.vision.gturbo` | beside the install, or here under the model's name |

The name is the install's model ID (in its `manifest.json`), with or without a
`-4bit` or `-8bit` suffix. An mmproj must be F32, F16 or BF16, not quantized. A
file that does not fit its model is logged and skipped, and the model starts
text-only.

| Option | Effect |
|---|---|
| `--no-mmproj` | Serve text only, and give the encoder's memory to the expert cache |
| `--mmproj <file>` | Name the file explicitly (`TinyTitanServer` only) |
| `TINYTITAN_MMPROJ_DIR` | Look in another folder |

## Sending images

Use Chat Completions `image_url` parts, Responses `input_image` parts or Anthropic
`image` blocks, in user messages or in tool results. Images must be inline
(`data:` URLs or base64), because the server fetches nothing from the network.
With a vision encoder loaded, the request limit rises from 1 MiB to 128 MiB.

## Resolution

| Model | Prompt tokens per image |
|---|---|
| Qwen4, Qwen 3.6, Ornith | 1,024 by default (about a megapixel); smaller images are scaled up |
| Gemma 4 | 280 by default, 70 to 1,120 |
| Inkling 2 Mini | One per 40 × 40 pixels, up to 1,296 (1920 × 1080) |
| MiniCPM-V 4.7 | 64, at an overview of about 448 × 448 pixels |

`--image-max-tokens` and `--image-min-tokens` change this. Do not lower the
minimum on Qwen models to save time: at 300 tokens one misread 64-pixel text that
it read exactly at 1,024. An image over 25 megapixels is decoded at a reduced
size, and one over 120 megapixels is refused.

MiniCPM's own software also cuts a large image into detail slices. Stowaway does
not, so fine print in a large image is read less well than there. Its 4x mmproj is
not supported.

## Cost and limits

- Encoding a 1,024-token image takes about 3.4 s for Ornith and Qwen 3.6 on the
  M4 Air, and its tokens are then read like text. MiniCPM's overview takes about
  0.3 s, and a Gemma 4 image about 2 s at 280 tokens.
- A follow-up message reuses the images already in the prompt cache, and a new
  image can continue a cached conversation. Cached images are matched by SHA-256.
- Images need the GPU engine and one request at a time
  (`--max-concurrent-sequences 1`, the default).
- Video is not supported.

## How it was checked

The Qwen encoder is compared with transformers on real images
(`tools/vision_reference.py`): 0.2–1% relative error, where transformers' own
BF16 run is 5–12% off. Inkling's is within 0.7% of the 32-bit reference. Qwen4's
answers were compared with llama.cpp's on the same model and images
([qwen4.md](../studies/qwen4.md#images)).

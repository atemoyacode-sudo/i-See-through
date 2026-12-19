# i-See-through

**Separate a single character illustration into editable layers and relative depth maps.**

**[Download models · ZIP · 191.8 MB](https://huggingface.co/Takenoko12345678/i-See-through/resolve/8555cb3be880001cb3c8535cb02bdb3fd1c6dbb0/i-See-through-models-v0.1.0.zip?download=true)** · [Quick start](#quick-start) · [Models](#models) · [Outputs](#outputs) · [Benchmarks](benchmarks/RESULTS.md) · [Training](training/README.md) · [日本語](docs/README.ja.md)

![A single illustration opens into six groups of hair, facial features, clothing and footwear](examples/violet.gif)

*The center shows the [input illustration](examples/violet.png). The six groups around it show all 19 visible layers predicted by the CLI. [Recreate the animation](#verification)*

i-See-through is an independent CPU implementation inspired by [See-through](https://github.com/shitagaki-lab/see-through). Four ONNX models totaling **191.7 MB** predict body and facial layers, refine colors in occluded regions, and estimate relative depth. Inference runs locally with ONNX Runtime.

## Violet comparison

On the GIF input, layer separation and depth estimation took **7.96 s** with i-See-through and **307.92 s** with See-through, including PNG writes and excluding initial model loading. We ran each once at 576 × 1024 on the same Apple M5 with 32 GiB of memory. i-See-through used four CPU threads. See-through used the original weights with a low-memory MPS configuration adapted for macOS. System swap usage rose by up to 2.08 GiB during its depth stage.

![Violet benchmark showing runtime, model size, mask overlap and color agreement with the input](benchmarks/violet-comparison-color-ja.png)

In the reconstructed images, **83.62%** of foreground pixels were within 5 levels of the input in every RGB channel for i-See-through, compared with **25.89%** for See-through. Exact RGB matches were 29.18% and 0.08%, respectively. We compared both images on white over 309,149 pixels with input alpha ≥ 128. i-See-through reuses visible colors from the input, so this measures color preservation in the composite. [View the measurements and settings (CSV)](benchmarks/violet-comparison-color.csv).

## Quick start

Use Python 3.11 or later. We tested Python 3.12 on an Apple M5.

You can download the [models on Hugging Face](https://huggingface.co/Takenoko12345678/i-See-through) without an account.

1. [Download the v0.1.0 model ZIP](https://huggingface.co/Takenoko12345678/i-See-through/resolve/8555cb3be880001cb3c8535cb02bdb3fd1c6dbb0/i-See-through-models-v0.1.0.zip?download=true) and extract it. Place the included `models/` folder next to `pyproject.toml`. The result should include `models/body.onnx`. You can also [download via the CLI](#models).
2. Run these commands from the project root.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
i-seethrough --models-dir models --check-models
i-seethrough examples/violet.png --models-dir models -o out/violet
```

Use a **new output directory** for each run. The CLI also accepts standard input via `-` and runs as `python -m i_seethrough`. For best results, use a single front-facing illustrated character on a transparent background. Supply a still image of at most 20 million pixels.

## Models

The [v0.1.0 bundle](https://huggingface.co/Takenoko12345678/i-See-through/resolve/8555cb3be880001cb3c8535cb02bdb3fd1c6dbb0/i-See-through-models-v0.1.0.zip?download=true) contains all four models, the manifest, the model card and license files. Its SHA-256 is `872933e1e3c0a66c47bf198a39e997bcc787eceec71d3fcfd09aac3bf659e364`.

To download just the weights with the Hugging Face CLI, run the following from the project root.

```sh
python -m pip install huggingface_hub
hf download Takenoko12345678/i-See-through body.onnx head.onnx refiner.onnx depth.onnx --revision 8555cb3be880001cb3c8535cb02bdb3fd1c6dbb0 --local-dir models
i-seethrough --models-dir models --check-models
```

For individual downloads, click a filename below and save the file in `models/`. To use a different directory, set `I_SEETHROUGH_MODELS` or pass `--models-dir`. The CLI checks SHA-256 against the packaged [manifest](src/i_seethrough/MANIFEST.json) before loading a session. Both the short names and the versioned filenames in the manifest work.

| File | Stage | Size |
| --- | --- | ---: |
| [`body.onnx`](https://huggingface.co/Takenoko12345678/i-See-through/resolve/8555cb3be880001cb3c8535cb02bdb3fd1c6dbb0/body.onnx?download=true) | Body layers and head region | 72.9 MB |
| [`head.onnx`](https://huggingface.co/Takenoko12345678/i-See-through/resolve/8555cb3be880001cb3c8535cb02bdb3fd1c6dbb0/head.onnx?download=true) | Facial features | 44.5 MB |
| [`refiner.onnx`](https://huggingface.co/Takenoko12345678/i-See-through/resolve/8555cb3be880001cb3c8535cb02bdb3fd1c6dbb0/refiner.onnx?download=true) | Refine color and alpha in overlapping tiles | 1.6 MB |
| [`depth.onnx`](https://huggingface.co/Takenoko12345678/i-See-through/resolve/8555cb3be880001cb3c8535cb02bdb3fd1c6dbb0/depth.onnx?download=true) | Relative depth per part | 72.8 MB |

To run just the two part predictors, add `--no-refiner --no-depth`. Use `--threads N` to control CPU parallelism, or `--help` for all options.

## Outputs

| Original illustration | Transparent CLI input | Reconstructed image |
| :---: | :---: | :---: |
| ![Original illustration](examples/violet-original.png) | ![Input with background removed](examples/violet.png) | ![Composite of the 19 visible layers](examples/violet-composite.png) |

We removed the background separately before running the CLI. The example produced 19 visible layers, a hidden coarse head, a hidden source reference and 19 depth maps. The GIF groups related parts for display. Some color from the face and clothing remains in the back hair.

| File | Contents |
| --- | --- |
| `layers.psd` | Named layers in fixed stacking order and a hidden source reference |
| `layers.zip` | RGBA layers, raw and smoothed depth maps, the source canvas, composite and JSON manifest |
| `input/` | Individual PNG files on a shared canvas |
| `layers.json` | Order, visibility, bounds and map filenames |
| `composite.png` and `thumb.jpg` | Visible layers stacked together and a small preview |
| `run.json` | Model hashes, timings, canvas size and part counts |

The model canvas is cropped and padded to a 1024-pixel long edge. Depth ranges from 0 (near) to 255 (far) and is relative within the image. See the [format notes](docs/output-format.md).

To animate `layers.psd` in the browser without Cubism, you can drop it into [LivLiv Player](https://github.com/livliv-dev/player)'s [browser importer](https://livliv-dev.github.io/player/example/import.html) (Apache-2.0, WebGL2; maps the 24 See-through layer names client-side for blinking, lip sync, and webcam face tracking).

The model may confuse parts or leave traces of hair or clothing in occluded areas. Check the output before rigging, especially for complex poses, unusual accessories or non-human subjects.

## Training

The [training guide](training/README.md) covers preparing teacher outputs, training the body, head, refiner and depth models, and exporting them to ONNX. You can [test the full pipeline on synthetic data](training/README.md#try-it-without-a-dataset) without downloading any weights. The original training data and initial refiner checkpoint are excluded.

## Verification

```sh
python checks/verify_outputs.py out/violet
python -m unittest discover -s tests -v
python examples/animate_violet.py out/violet/layers.zip out/violet.gif
```

The checker reopens both exports and compares layer order, visibility, coordinates, color and alpha values. The animation script uses the Violet layout. Labels use English when a Japanese font is unavailable. Pass `--font path/to/font.ttf` to select a Japanese font. Two tests require local weights and skip when those files are unavailable.

## Acknowledgements and terms

The student models were trained using outputs from [See-through: Single-image Layer Decomposition for Anime Characters](https://doi.org/10.1145/3799902.3811209) by Lin et al. The teacher models include [LayerDiff 3D](https://huggingface.co/layerdifforg/seethroughv0.0.2_layerdiff3d) and [Marigold Depth](https://huggingface.co/layerdifforg/seethroughv0.0.1_marigold).

The CLI code is licensed under [Apache 2.0](LICENSE). The model weights also carry upstream Open RAIL++-M and Open RAIL-M use restrictions. Review the [model card](MODEL_CARD.md), [NOTICE](NOTICE) and [upstream terms](third_party/) before using or distributing them. The example illustration and its derivatives are credited separately in [NOTICE](NOTICE).

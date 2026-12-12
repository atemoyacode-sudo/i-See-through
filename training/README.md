# Training i-See-through

[日本語](README.ja.md) · [Project and model terms](https://github.com/atemoyacode-sudo/i-See-through/blob/main/NOTICE)

This directory contains the PyTorch student models, data preparation, losses, training loops and ONNX exports for the four v0.1.0 stages. Start with teacher outputs you have permission to use. The original images, teacher outputs, train/validation filenames, cloud jobs and checkpoints are excluded. The code shows the training method. Reproducing the released weights exactly would also require the original data, split and Refiner initialization.

## Try it without a dataset

From the [i-See-through project root](../README.md), run the following in a fresh Python 3.11 environment.

```sh
python -m pip install . -r training/requirements.txt
python -m training.smoke
```

The smoke test uses four synthetic samples, trains each stage for one step, checks both Refiner initialization paths, exports the four models and runs them together through the CPU inference pipeline. It uses a temporary directory and requires no downloads after setup. Allow about 1 GiB of temporary space. This checks the pipeline only. Assess visual quality on your own data. Training dependencies remain separate from the CLI.

## Prepare teacher archives

Provide one `training/work/teachers/<id>.tar` per image, using anonymous, unique IDs. Each archive has one top-level directory with the following PNGs. Names follow `BODY_TAGS` and `HEAD_TAGS` in [student_model.py](coarse/student_model.py), including spaces.

| Inside the directory | Required content |
| --- | --- |
| `src_img.png`, `src_head.png` | Full RGBA canvas and teacher head crop |
| `<tag>.png` | All 13 body layers and 11 head layers aligned to the full canvas |
| `head_res/<tag>.png` | All 11 head layers aligned to the head crop |

Use transparent RGBA files for absent parts. For depth, provide a second `training/work/depth_targets/<id>.tar` with one directory of grayscale `<tag>_depth.png` files. Exclude the merged `head` layer. Values range from 0 (near) to 255 (far). Missing depth targets are masked out. Use only trusted inputs and checkpoints.

## Body and head

```sh
w=training/work
python -m training.coarse.prepare_data "$w/teachers" "$w/samples"
python -m training.coarse.train_stage1 --which body --data "$w/samples" --out "$w/body" --epochs 40 --batch 16 --aug strong --wd 0.05
python -m training.coarse.train_stage1 --which head --data "$w/samples" --out "$w/head" --epochs 40 --batch 16 --aug strong --wd 0.05 --val_split "$w/body/split.json"
```

The trainers select the highest validation mask IoU and write `best.pt`, `last.pt` and `body.onnx` or `head.onnx`. The default validation fraction is 5%. The original training reused a fixed split with 1,779 training and 67 validation samples. For a new dataset, reserve at least two validation images by adjusting `--val_frac`. The downstream stages use every other validation ID starting at index 1 (subset A). Index 0 and the remaining even indices form the held-out subset B. Use fresh work directories whenever changing inputs, splits or model files. Preparation skips existing samples.

## Refiner

```sh
w=training/work
for subset in train valA; do
  python -m training.refiner.prep "$w/$subset" --set "$subset" --teachers "$w/teachers" --split "$w/body/split.json" --body "$w/body/body.onnx" --head "$w/head/head.onnx" --workers 1
done
python -m training.refiner.train --tiles "$w/train" --val_tiles "$w/valA" --out "$w/refiner" --batch 16 --minutes 80
```

This example starts from random weights and uses teacher alpha. It saves `last.pt` and `refiner_last.onnx`. The tile trainer loads its data into memory. Use `--limit_files` to try a smaller training subset.

**Released R2 recipe.** The original run started from an earlier guided Refiner checkpoint and used a frozen copy to anchor alpha with L1 weight 5. It completed 3,901 steps in 80 minutes. To use that objective with your own compatible PyTorch state dictionary, add `--initial training/work/initial.pt --keep_alpha 5` to the training command. The earlier checkpoint is excluded. The distributed ONNX file supports inference only. Time-based schedules give different step counts on different machines.

## Depth

```sh
w=training/work
python -m training.depth.prep --teachers "$w/teachers" --depth "$w/depth_targets" --split "$w/body/split.json" --body "$w/body/body.onnx" --head "$w/head/head.onnx" --out "$w/targets" --workers 1
python -m training.depth.train --data "$w/targets" --split "$w/body/split.json" --student "$w/body/best.pt" --out "$w/depth" --batch 12 --minutes 90 --lr_steps 4222 --max_steps 4222
python -m training.depth.export "$w/depth/best.pt" "$w/depth/depth.onnx"
```

The depth model expands the body backbone to 28 channels and predicts 23 depth planes. Training stops at the time or step limit, whichever comes first. Choose a batch size that fits the training split. The original D1 run restarted its optimizer at step 3,900 and finished at step 4,222. Use `--resume`, `--start_step` and `--lr_steps` to resume from your own depth weights. The exporter compares PyTorch and ONNX Runtime on one random input.

## Scope and attribution

Adapted from the project's original training scripts. Changes include parameterized paths, shared inference preprocessing, guarded entry points for multiprocessing, a random-start Refiner option and a synthetic smoke test. The body and head models use the project's original CoarsePartDecomposer. The guided Refiner comes from the same prototype, credited in the project NOTICE. Refer to the project [LICENSE](https://github.com/atemoyacode-sudo/i-See-through/blob/main/LICENSE), [NOTICE](https://github.com/atemoyacode-sudo/i-See-through/blob/main/NOTICE) and [model card](https://github.com/atemoyacode-sudo/i-See-through/blob/main/MODEL_CARD.md) for code and model terms. Keep local IDs, logs, generated files and checkpoints out of source control. The CLI verifies the distributed model hashes by default. Use the smoke test or a separate directory for your own exports.

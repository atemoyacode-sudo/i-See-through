# CPU benchmarks

## Reference runs

The [saved measurements](results.json) come from the original lab CLI before extraction. Both images used the same four ONNX files and one set of CPU sessions on an Apple M5 with 32 GiB of memory, Python 3.11.15, ONNX Runtime 1.31.0 and four threads.

| Input | Model canvas | Inference, median of 3 | Depth stage, median | Final export, 1 run |
| --- | --- | ---: | ---: | ---: |
| 015 | 320 × 1024 | 2.733 s | 93.7 ms | 0.427 s |
| 019 | 704 × 1024 | 3.080 s | 96.5 ms | 0.563 s |

Inference includes refinement and depth. It excludes model loading, canvas preparation and writing files. The export column starts after individual PNGs are on disk. Peak process RSS across the entire benchmark was 4.26 GB. The host already had swap in use. These measurements describe two specific inputs, which are excluded from the repository.

## Standalone CLI

On the included Iris image (768 × 1024), one standalone run used 214 refinement tiles. It took **11.26 s** for inference and **13.54 s** from input through export on Apple M5, Python 3.12.13, ONNX Runtime 1.32.0 and four threads. Each reference image used 56 tiles. Image content affects the amount of refinement work.

Run the benchmark from the repository root after installation and model setup.

```sh
python benchmarks/run_benchmark.py --models-dir models --inputs examples/iris.png --runs 3
```

Use `--out another-run.json` to keep separate runs. Each image is prepared once, all runs share the same sessions, and the final result is exported once. The report omits input and model paths.

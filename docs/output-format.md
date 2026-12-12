# Layer archive format

`layers.zip` contains `layers.json`, `src_img.png`, `composite.png` and `layers/`. The source is the cropped and padded model canvas. All PNGs are aligned to its pixel grid. The loose copies of the part files are in `input/`.

Schema 1 records `width`, `height`, `source`, `composite`, `depth` (boolean), `stack_order` (back to front) and `layers`. Each entry provides a semantic `tag`, Japanese `label`, `file`, `visible`, `empty`, `bbox` and `pixels`.

* Resolve `file`, `raw_depth_file` and `depth_file` relative to `layers/` in the archive. Filenames can contain spaces.
* `bbox` is the nonzero alpha rectangle [left, top, right, bottom] with exclusive upper bounds, or null. `pixels` counts alpha values above 127. Fewer than 30 such pixels marks a layer as empty.
* The 24 candidate channels include empty predictions. The PSD omits empty layers. The coarse head, when present, starts hidden. The PSD also includes a hidden source reference.
* For each nonempty part except the coarse head, `raw_depth_file` gives an 8-bit relative estimate, and `depth_file` gives a smoothed version for parallax. The latter fills pixels outside the part with its median depth before a 5-pixel Gaussian blur. `depth_median` is normalized to [0, 1]. Mask maps with their matching RGBA alpha. Raw predictions for empty parts may be present as unreferenced PNGs.
* With `--no-depth`, the depth flag is false and all map fields are absent. Depth uses a near-to-far scale within an image and does not change the PSD stacking order.

"""学習した深度モデルを ONNX にする（入力 "x" (1,28,384,192)、出力 "depth" (1,23,384,192)）。

    python -m training.depth.export runs/d1/best.pt exports/depth_d1_fp32.onnx
"""
import argparse
import time

import numpy as np
import onnxruntime as ort
import torch

from .model import PartDepthNet


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("output")
    args = parser.parse_args()
    ckpt, out = args.checkpoint, args.output
    m = PartDepthNet(student_path=None)
    m.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    m.eval()
    x = torch.rand(1, 28, 384, 192)
    torch.onnx.export(m, (x,), out, input_names=["x"], output_names=["depth"], opset_version=17,
                      do_constant_folding=True, dynamo=False)
    with torch.no_grad():
        ref = m(x).numpy()
    ort.disable_telemetry_events()
    so = ort.SessionOptions(); so.intra_op_num_threads = 4
    s = ort.InferenceSession(out, so, providers=["CPUExecutionProvider"])
    y = s.run(None, {"x": x.numpy()})[0]
    np.testing.assert_allclose(y, ref, atol=1e-4, rtol=1e-4)
    ts = []
    for _ in range(5):
        t = time.perf_counter(); s.run(None, {"x": x.numpy()}); ts.append(time.perf_counter() - t)
    print(f"max diff {np.abs(y - ref).max():.2e}, CPU 4 threads median {1000 * np.median(ts):.0f} ms")



if __name__ == "__main__":
    main()

"""Export a deployed FocusNano-Det to ONNX, audit its ops, and benchmark CPU latency.

    python tools/export_onnx.py --size s --imgsz 640 [--weights ckpt.pt] [--out focusnano_s.onnx]

Outputs (default, NMS-free): boxes (B,K,4 xyxy px), conf (B,K), labels (B,K) with K = max_det.
With --dense: boxes (B,N,4) and scores (B,N,C); run NMS outside the graph.
"""
import argparse
import collections
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from focusnano.models import FocusNanoConfig, FocusNanoDet, count_params  # noqa: E402

EDGE_SAFE = {"Conv", "Relu", "Clip", "HardSwish", "Add", "Mul", "Sigmoid", "Concat", "Slice",
             "Resize", "ReduceMean", "Unsqueeze", "Transpose", "Reshape", "Softmax", "Gather",
             "ReduceSum", "Sub", "Div", "Constant", "Shape", "Split", "Range", "Expand",
             "Cast", "Squeeze", "MatMul", "Identity", "ConstantOfShape", "Where", "Equal",
             "Tile", "Flatten", "TopK", "ReduceMax", "ArgMax", "GatherElements",
             "Max"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", default="s", choices=["n", "s"])
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--weights", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--dense", action="store_true", help="export dense outputs (needs NMS)")
    args = ap.parse_args()

    model = FocusNanoDet(FocusNanoConfig.preset(args.size))
    if args.weights:
        model.load_state_dict(torch.load(args.weights, map_location="cpu")["model"])
    model.eval().deploy()
    if args.dense:
        model.cfg.max_det = 0
    names = ["boxes", "scores"] if (args.dense or model.head_o2o is None) else ["boxes", "conf", "labels"]
    print(f"deployed params: {count_params(model):,}")

    out = args.out or f"focusnano_{args.size}_{args.imgsz}.onnx"
    x = torch.randn(1, 3, args.imgsz, args.imgsz)
    torch.onnx.export(model, (x,), out, input_names=["images"], output_names=names,
                      opset_version=17, dynamo=False)
    print(f"saved {out} ({os.path.getsize(out) / 1e6:.1f} MB)")

    import onnx
    ops = collections.Counter(n.op_type for n in onnx.load(out).graph.node)
    unsafe = {k: v for k, v in ops.items() if k not in EDGE_SAFE}
    print("ops:", dict(ops.most_common()))
    print("non-standard ops:", unsafe or "none")

    import onnxruntime as ort
    sess = ort.InferenceSession(out, providers=["CPUExecutionProvider"])
    inp = x.numpy()
    for _ in range(5):
        sess.run(None, {"images": inp})
    t = []
    for _ in range(args.runs):
        t0 = time.perf_counter()
        sess.run(None, {"images": inp})
        t.append((time.perf_counter() - t0) * 1000)
    print(f"ONNX Runtime CPU latency @{args.imgsz}: median {np.median(t):.1f} ms, "
          f"p90 {np.percentile(t, 90):.1f} ms ({os.cpu_count()} threads available)")


if __name__ == "__main__":
    main()

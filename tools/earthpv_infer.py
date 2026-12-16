"""Run EarthPV's segmentation model on one composite (called by pvmapper/ground/earthpv.py in the EarthPV environment).

usage: python -I earthpv_infer.py CHECKPOINT IN.npy OUT.npy
IN: (10, H, W) uint16 composite in EarthPV's scale; OUT: (H, W) uint8 probability × 255.
Overlap-add of 224-px windows with a Hann taper at the stride EarthPV uses (infer.run_inference), so no window seams.
"""
import sys

import numpy as np
from earthpv.config import CHIP_SIZE
from earthpv.infer import _model_args, load_model, predict_window, token_patch_px, window_stride


def main(ckpt, src, dst):
    arr = np.load(src)
    task, device, task_type = load_model(ckpt)
    stride = window_stride(token_patch_px(_model_args(ckpt)))
    _, H, W = arr.shape
    hann = np.outer(np.hanning(CHIP_SIZE), np.hanning(CHIP_SIZE)).astype("float32") + 1e-3
    acc = np.zeros((H, W), "float32")
    wacc = np.zeros((H, W), "float32")
    rows = sorted(set(list(range(0, max(H - CHIP_SIZE, 0) + 1, stride)) + [max(H - CHIP_SIZE, 0)]))
    cols = sorted(set(list(range(0, max(W - CHIP_SIZE, 0) + 1, stride)) + [max(W - CHIP_SIZE, 0)]))
    for r in rows:
        for c in cols:
            win = np.zeros((arr.shape[0], CHIP_SIZE, CHIP_SIZE), arr.dtype)
            h, w = min(CHIP_SIZE, H - r), min(CHIP_SIZE, W - c)
            win[:, :h, :w] = arr[:, r:r + h, c:c + w]
            if (win[:, :h, :w] > 0).mean() < 0.2:
                continue
            p = predict_window(win, task, device, task_type)
            acc[r:r + h, c:c + w] += p[:h, :w] * hann[:h, :w]
            wacc[r:r + h, c:c + w] += hann[:h, :w]
    prob = np.where(wacc > 0, acc / np.maximum(wacc, 1e-6), 0.0)
    np.save(dst, (np.clip(prob, 0, 1) * 255).astype("uint8"))


if __name__ == "__main__":
    main(*sys.argv[1:4])

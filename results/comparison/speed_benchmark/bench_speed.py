"""Time YOLO11s, RT-DETR-L and Faster R-CNN on the same GPU with the same scope.

Scope, identical for all three: a decoded image already in host memory (numpy, HxWx3)
-> host-to-device copy -> each model's own preprocessing (resize/letterbox, normalize)
-> forward -> postprocessing (decode, NMS where the model uses it) -> boxes on the host.
JPEG decoding is excluded for all. FP16 autocast for all. 640 input (long side).
Timed with torch.cuda.synchronize() around each call, after warmup, on the same 256 BDD100K
val images, at batch 1 and batch 16, at confidence 0.001 (mAP setting) and 0.25 (deployment).

Weights: Faster R-CNN uses the trained 11-epoch checkpoint. YOLO11s and RT-DETR-L use the
public COCO checkpoints of the same architectures, because the trained BDD checkpoints are in
teammates' private scratch folders. Speed depends on the architecture and input size, not the
trained weights; the head has 80 classes instead of 10 (a negligible share of compute), and the
number of boxes reaching NMS can differ somewhat from the trained models.

    python bench_speed.py --images <val dir> --frcnn <best.pt> --out speed_results.json
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch


def timed(fn, batches, warmup=10):
    for b in batches[:warmup]:
        fn(b)
    torch.cuda.synchronize()
    times = []
    for b in batches:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn(b)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000 / len(b))
    return {"ms_per_image_median": round(statistics.median(times), 3),
            "ms_per_image_mean": round(statistics.mean(times), 3),
            "ms_per_image_p90": round(sorted(times)[int(0.9 * (len(times) - 1))], 3),
            "calls": len(times)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--frcnn", required=True)
    ap.add_argument("--scripts", required=True, help="frcnn_deliverables/scripts (for build_model)")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--out", default="speed_results.json")
    ap.add_argument("--subsets", default="", help="subsets.json: time each victoria/<condition> list separately")
    a = ap.parse_args()

    torch.backends.cudnn.benchmark = True
    dev = torch.device("cuda")

    def load(names):
        bgr = [cv2.imread(str(Path(a.images) / n)) for n in names]  # decoded once, outside timing
        return bgr, [cv2.cvtColor(im, cv2.COLOR_BGR2RGB) for im in bgr]

    if a.subsets:
        subs = json.loads(Path(a.subsets).read_text())
        groups = {}
        for cond in ("clear", "rainy", "night", "snowy"):
            names = sorted(subs[f"victoria/{cond}"])
            random.Random(535).shuffle(names)
            groups[cond] = names[: a.n]
        settings = [(0.25, 1), (0.25, 16)]
    else:
        names = sorted(p.name for p in Path(a.images).glob("*.jpg"))
        random.Random(535).shuffle(names)
        groups = {"all": names[: a.n]}
        settings = [(0.001, 1), (0.001, 16), (0.25, 1), (0.25, 16)]
    out = {"device": torch.cuda.get_device_name(0), "images_per_group": a.n,
           "torch": torch.__version__, "results": {}}

    from ultralytics import RTDETR, YOLO
    import ultralytics
    out["ultralytics"] = ultralytics.__version__
    sys.path.insert(0, a.scripts)
    from common import build_model

    frcnn = {}

    def load_frcnn(conf):
        if conf not in frcnn:
            m = build_model(pretrained=False, size=640, score_thresh=conf, max_det=300).to(dev).eval()
            ck = torch.load(a.frcnn, map_location=dev, weights_only=False)
            m.load_state_dict(ck["model"])
            frcnn[conf] = m
        return frcnn[conf]

    yolo = YOLO("yolo11s.pt")
    rtdetr = RTDETR("rtdetr-l.pt")

    for group, names in groups.items():
      imgs_bgr, imgs_rgb = load(names)
      for conf, bs in settings:
            batches = [imgs_bgr[i:i + bs] for i in range(0, len(imgs_bgr) - bs + 1, bs)]
            batches_rgb = [imgs_rgb[i:i + bs] for i in range(0, len(imgs_rgb) - bs + 1, bs)]
            key = f"conf{conf}_batch{bs}" if group == "all" else f"{group}_conf{conf}_batch{bs}"
            res = {}

            def run_ultra(model):
                def f(b):
                    r = model.predict(b, imgsz=640, conf=conf, half=True, batch=len(b), max_det=300,
                                      device=0, verbose=False)
                    for x in r:
                        x.boxes.xyxy.cpu()
                return f

            res["YOLO11s"] = timed(run_ultra(yolo), batches)
            res["RT-DETR-L"] = timed(run_ultra(rtdetr), batches)

            m = load_frcnn(conf)

            @torch.no_grad()
            def run_frcnn(b):
                ims = [torch.from_numpy(x).to(dev, non_blocking=True).permute(2, 0, 1).float().div_(255) for x in b]
                with torch.autocast("cuda", dtype=torch.float16):
                    o = m(ims)
                for x in o:
                    x["boxes"].cpu()

            res["Faster R-CNN"] = timed(run_frcnn, batches_rgb)
            # Ultralytics' own split for the last call (preprocess / inference / postprocess, ms per image)
            yolo.predict(batches[0], imgsz=640, conf=conf, half=True, batch=bs, device=0, verbose=False)
            res["YOLO11s"]["ultralytics_split"] = {k: round(v, 3) for k, v in yolo.predictor.speed.items()}
            rtdetr.predict(batches[0], imgsz=640, conf=conf, half=True, batch=bs, device=0, verbose=False)
            res["RT-DETR-L"]["ultralytics_split"] = {k: round(v, 3) for k, v in rtdetr.predictor.speed.items()}
            out["results"][key] = res
            print(key, {k: v["ms_per_image_median"] for k, v in res.items()}, flush=True)

    Path(a.out).write_text(json.dumps(out, indent=2))
    print("wrote", a.out)


if __name__ == "__main__":
    main()

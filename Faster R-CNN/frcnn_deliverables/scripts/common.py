"""Shared pieces for the fine-tuned Faster R-CNN track.

Built to match Victoria's YOLO11s setup (YOLO/yolo_deliverables and the
"YOLO11s Training Configuration" tab of the team notes doc):

- the same 10 BDD100K classes in the same order as her data.yaml
- the same ground truth: boxes clipped to the image, zero-area boxes dropped,
  which reproduces her 185,526 validation boxes exactly
- the same input scale: long side 640, so a 1280x720 frame runs at 640x360
- the same metrics: Ultralytics' matching and AP code, reimplemented here so
  precision, recall, mAP50 and mAP50-95 mean exactly what her
  condition_results.csv means
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image

# Same order and ids as YOLO/yolo_deliverables/configs/data.yaml.
CLASSES = [
    "person", "rider", "car", "truck", "bus",
    "train", "motor", "bike", "traffic light", "traffic sign",
]
NC = len(CLASSES)

# The team schema (roadmap.txt) uses these names for the headline classes.
TEAM_NAME = {"motor": "motorcycle", "bike": "bicycle"}
HEADLINE_IDS = [CLASSES.index(c) for c in
                ["person", "car", "truck", "bus", "train", "motor", "bike", "traffic light"]]

IMG_W, IMG_H = 1280, 720
IOUV = np.linspace(0.5, 0.95, 10)


# ----------------------------------------------------------------- data

def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_annotations(path: str | Path) -> list[dict]:
    with open(path) as f:
        return json.load(f)["images"]


class BDDDetection(torch.utils.data.Dataset):
    """BDD100K frames resized so the long side is `size`.

    Returns a uint8 CHW tensor (converted to float on the GPU), the target
    dict torchvision expects (labels are class id + 1, since 0 is
    background), and the scale used, so boxes can be mapped back.
    """

    def __init__(self, records, image_dir, size=640, train=False):
        self.records = records
        self.image_dir = Path(image_dir)
        self.size = size
        self.train = train

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        r = self.records[i]
        img = Image.open(self.image_dir / r["name"]).convert("RGB")
        w, h = img.size
        s = self.size / max(w, h)
        nw, nh = round(w * s), round(h * s)
        img = img.resize((nw, nh), Image.BILINEAR)
        t = torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1)

        boxes = torch.tensor(r["boxes"], dtype=torch.float32).reshape(-1, 4) * s
        labels = torch.tensor(r["classes"], dtype=torch.int64) + 1
        if self.train and random.random() < 0.5:
            t = t.flip(-1)
            boxes = torch.stack([nw - boxes[:, 2], boxes[:, 1], nw - boxes[:, 0], boxes[:, 3]], 1)
        return t, {"boxes": boxes, "labels": labels}, {"name": r["name"], "scale": s}


def collate(batch):
    return tuple(zip(*batch))


# ----------------------------------------------------------------- model

def build_model(pretrained=True, size=640, score_thresh=0.001, max_det=300):
    """torchvision Faster R-CNN ResNet-50-FPN v2, COCO weights, 10-class head.

    min_size = max_size = size makes the internal resize a no-op on frames
    the dataset already scaled to a long side of `size`.
    """
    from torchvision.models.detection import (
        FasterRCNN_ResNet50_FPN_V2_Weights, fasterrcnn_resnet50_fpn_v2)
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

    weights = FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1 if pretrained else None
    model = fasterrcnn_resnet50_fpn_v2(
        weights=weights, min_size=size, max_size=size,
        box_score_thresh=score_thresh, box_detections_per_img=max_det)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, NC + 1)
    return model


@torch.no_grad()
def predict(model, images, metas, device, amp=True):
    """Run the model; returns boxes in original-image pixels, xyxy."""
    imgs = [im.to(device, non_blocking=True).float().div_(255) for im in images]
    with torch.autocast(device_type=device.type, dtype=torch.float16,
                        enabled=amp and device.type == "cuda"):
        out = model(imgs)
    results = []
    for o, m in zip(out, metas):
        results.append({
            "name": m["name"],
            "boxes": (o["boxes"].float() / m["scale"]).cpu().numpy(),
            "scores": o["scores"].float().cpu().numpy(),
            "classes": (o["labels"] - 1).cpu().numpy(),
        })
    return results


# ------------------------------------------------- Ultralytics-style metrics
# Ported from Ultralytics 8.4.218, the version Victoria trained and validated with:
# ultralytics/utils/metrics.py (ap_per_class, compute_ap, smooth)
# and BaseValidator.match_predictions, so these numbers are computed the same
# way as Victoria's model.val() output.

def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU matrix (len(a), len(b)) for xyxy boxes."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(br - tl, 0, None).prod(2)
    area_a = (a[:, 2:] - a[:, :2]).prod(1)
    area_b = (b[:, 2:] - b[:, :2]).prod(1)
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-7)


def match_predictions(pred_cls, true_cls, iou):
    """Ultralytics 8.4.218 default matching (COCO-style greedy).

    iou is (n_gt, n_pred) with predictions in descending confidence order.
    Each prediction, in that order, claims its best unclaimed same-class
    target at each IoU threshold. Returns bool (n_pred, 10) true positives.
    """
    correct = np.zeros((len(pred_cls), len(IOUV)), dtype=bool)
    iou = iou * (true_cls[:, None] == pred_cls[None, :])
    matched = np.zeros((iou.shape[0], len(IOUV)), dtype=bool)
    cols = np.arange(len(IOUV))
    for j in np.flatnonzero((iou >= IOUV.min()).any(0)):
        available = np.where(matched, 0, iou[:, j, None])
        k = available.argmax(0)
        correct[j] = available[k, cols] >= IOUV
        matched[k, cols] |= correct[j]
    return correct


def image_stats(gt_boxes, gt_cls, pred_boxes, pred_scores, pred_cls):
    """Per-image (tp, conf, pred_cls, target_cls), the Ultralytics stats tuple."""
    gt_boxes = np.asarray(gt_boxes, dtype=np.float64).reshape(-1, 4)
    gt_cls = np.asarray(gt_cls, dtype=np.int64)
    pred_boxes = np.asarray(pred_boxes, dtype=np.float64).reshape(-1, 4)
    pred_cls = np.asarray(pred_cls, dtype=np.int64)
    pred_scores = np.asarray(pred_scores, dtype=np.float64)
    order = np.argsort(-pred_scores, kind="stable")   # matching assumes confidence order
    pred_boxes, pred_cls, pred_scores = pred_boxes[order], pred_cls[order], pred_scores[order]
    if len(pred_cls) == 0:
        tp = np.zeros((0, len(IOUV)), dtype=bool)
    elif len(gt_cls) == 0:
        tp = np.zeros((len(pred_cls), len(IOUV)), dtype=bool)
    else:
        tp = match_predictions(pred_cls, gt_cls, box_iou(gt_boxes, pred_boxes))
    return tp, pred_scores, pred_cls, gt_cls


def _smooth(y, f=0.05):
    nf = round(len(y) * f * 2) // 2 + 1
    p = np.ones(nf // 2)
    yp = np.concatenate((p * y[0], y, p * y[-1]), 0)
    return np.convolve(yp, np.ones(nf) / nf, mode="valid")


def _compute_ap(recall, precision):
    # 8.4.218 sentinels: precision falls to 0 just past the highest recall reached.
    mrec = np.concatenate(([0.0], recall, [recall[-1] if len(recall) else 1.0], [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0], [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    trapz = getattr(np, "trapezoid", None) or np.trapz
    return trapz(np.interp(x, mrec, mpre), x)


def ap_per_class(tp, conf, pred_cls, target_cls, eps=1e-16):
    i = np.argsort(-conf)
    tp, conf, pred_cls = tp[i], conf[i], pred_cls[i]
    unique_classes, nt = np.unique(target_cls, return_counts=True)
    nc = unique_classes.shape[0]
    x = np.linspace(0, 1, 1000)
    ap = np.zeros((nc, tp.shape[1]))
    p_curve, r_curve = np.zeros((nc, 1000)), np.zeros((nc, 1000))
    for ci, c in enumerate(unique_classes):
        i = pred_cls == c
        n_l, n_p = nt[ci], i.sum()
        if n_p == 0 or n_l == 0:
            continue
        fpc = (1 - tp[i]).cumsum(0)
        tpc = tp[i].cumsum(0)
        recall = tpc / (n_l + eps)
        r_curve[ci] = np.interp(-x, -conf[i], recall[:, 0], left=0)
        precision = tpc / (tpc + fpc)
        p_curve[ci] = np.interp(-x, -conf[i], precision[:, 0], left=1)
        for j in range(tp.shape[1]):
            ap[ci, j] = _compute_ap(recall[:, j], precision[:, j])
    f1 = 2 * p_curve * r_curve / (p_curve + r_curve + eps)
    k = _smooth(f1.mean(0), 0.1).argmax() if nc else 0
    return p_curve[:, k], r_curve[:, k], ap, unique_classes


def summarize(stats_list, class_ids=None):
    """Combine per-image stats into Ultralytics' mp, mr, map50, map.

    class_ids restricts scoring to those classes (for the team's 8 headline
    classes). Matching is class-specific, so filtering after matching gives
    the same result as filtering before it.
    """
    if not stats_list:
        return None
    tp = np.concatenate([s[0] for s in stats_list])
    conf = np.concatenate([s[1] for s in stats_list])
    pcls = np.concatenate([s[2] for s in stats_list])
    tcls = np.concatenate([s[3] for s in stats_list])
    if class_ids is not None:
        keep = np.isin(pcls, class_ids)
        tp, conf, pcls = tp[keep], conf[keep], pcls[keep]
        tcls = tcls[np.isin(tcls, class_ids)]
    p, r, ap, ucls = ap_per_class(tp, conf, pcls, tcls)
    return {
        "precision": float(p.mean()) if len(p) else 0.0,
        "recall": float(r.mean()) if len(r) else 0.0,
        "mAP50": float(ap[:, 0].mean()) if len(ap) else 0.0,
        "mAP50-95": float(ap.mean()) if len(ap) else 0.0,
        "per_class_ap50_95": {CLASSES[c]: float(a) for c, a in zip(ucls, ap.mean(1))},
        "images": len(stats_list),
        "instances": int(len(tcls)),
    }


def fitness(m):
    """Ultralytics' checkpoint-selection score."""
    return 0.1 * m["mAP50"] + 0.9 * m["mAP50-95"]


# --------------------------------------------- confusion and per-image counts

def match_pairs(gt_boxes, pred_boxes, iou_thr):
    """Ultralytics ConfusionMatrix matching: one-to-one pairs by IoU, any class."""
    iou = box_iou(np.asarray(gt_boxes).reshape(-1, 4), np.asarray(pred_boxes).reshape(-1, 4))
    x = np.where(iou > iou_thr)
    if not x[0].shape[0]:
        return np.zeros((0, 2), dtype=int)
    m = np.concatenate((np.stack(x, 1), iou[x[0], x[1]][:, None]), 1)
    if x[0].shape[0] > 1:
        m = m[m[:, 2].argsort()[::-1]]
        m = m[np.unique(m[:, 1], return_index=True)[1]]
        m = m[m[:, 2].argsort()[::-1]]
        m = m[np.unique(m[:, 0], return_index=True)[1]]
    return m[:, :2].astype(int)


def confusion_update(matrix, gt_boxes, gt_cls, pred_boxes, pred_cls, iou_thr=0.45):
    """Rows are predicted class, columns true class; index NC is background."""
    pairs = match_pairs(gt_boxes, pred_boxes, iou_thr)
    gi = {g: p for g, p in pairs}
    pi = {p for _, p in pairs}
    for g, c in enumerate(gt_cls):
        matrix[pred_cls[gi[g]] if g in gi else NC, c] += 1
    for p, c in enumerate(pred_cls):
        if p not in pi:
            matrix[c, NC] += 1


def image_counts(gt_boxes, gt_cls, pred_boxes, pred_cls, iou_thr=0.5):
    """The columns of Victoria's per_image_results.csv."""
    pairs = match_pairs(gt_boxes, pred_boxes, iou_thr)
    tp = sum(int(gt_cls[g] == pred_cls[p]) for g, p in pairs)
    cls_err = len(pairs) - tp
    return {
        "ground_truth_objects": len(gt_cls),
        "predicted_objects": len(pred_cls),
        "true_positives": tp,
        "missed_detections": len(gt_cls) - tp - cls_err,
        "false_positives": len(pred_cls) - tp - cls_err,
        "classification_errors": cls_err,
    }

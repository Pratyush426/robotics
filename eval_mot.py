import argparse
import csv
import glob
import os
import time
from collections import defaultdict

import cv2
import numpy as np

try:
    import motmetrics as mm
except ImportError:
    mm = None

from detector import ObjectDetector
from tracker import create_tracker


def load_mot_detections(det_path, min_conf=0.0):
    """Load MOTChallenge det/det.txt into {frame_idx: [(x1, y1, x2, y2), ...]}."""
    dets = defaultdict(list)
    with open(det_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) < 7:
                continue
            frame_id = int(float(parts[0]))
            x, y, w, h = float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])
            conf = float(parts[6])
            if conf >= min_conf and w > 0 and h > 0:
                dets[frame_id].append((int(round(x)), int(round(y)), int(round(x + w)), int(round(y + h))))
    return dets


def load_mot_gt(gt_path):
    """Load MOTChallenge gt/gt.txt (pedestrians, class=1, flag=1) into {frame_idx: [(id, x, y, w, h), ...]}."""
    gt = defaultdict(list)
    with open(gt_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) < 8:
                continue
            frame_id = int(float(parts[0]))
            obj_id = int(float(parts[1]))
            x, y, w, h = float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])
            flag = int(float(parts[6]))
            cls_id = int(float(parts[7]))
            if flag == 1 and cls_id == 1 and w > 0 and h > 0:
                gt[frame_id].append((obj_id, x, y, w, h))
    return gt


def run_sequence(seq_dir, tracker_type, mode="public", detector=None):
    """Run a single MOT17 sequence and return MOTChallenge lines, accumulator, and FPS."""
    if mm is None:
        raise ImportError("py-motmetrics is required for MOT17 evaluation. Install with: pip install motmetrics")

    img_dir = os.path.join(seq_dir, "img1")
    gt_path = os.path.join(seq_dir, "gt", "gt.txt")
    det_path = os.path.join(seq_dir, "det", "det.txt")

    img_files = sorted(glob.glob(os.path.join(img_dir, "*.jpg")))
    if not img_files:
        raise RuntimeError(f"No images found in {img_dir}")

    gt_data = load_mot_gt(gt_path)
    pub_dets = load_mot_detections(det_path) if mode == "public" else None

    tracker = create_tracker(tracker_type)
    acc = mm.MOTAccumulator(auto_id=True)
    mot_lines = []

    t_start = time.perf_counter()
    for frame_idx, img_path in enumerate(img_files, start=1):
        if mode == "public":
            rects = pub_dets.get(frame_idx, [])
        else:
            frame = cv2.imread(img_path)
            raw_rects, labels = detector.detect_dnn(frame)
            rects = [r for r, lbl in zip(raw_rects, labels) if lbl == "person"]

        _, rect_dict = tracker.update(rects)

        pred_ids = []
        pred_boxes_xywh = []
        for obj_id, (x1, y1, x2, y2) in rect_dict.items():
            w, h = x2 - x1, y2 - y1
            if w <= 0 or h <= 0:
                continue
            pred_ids.append(obj_id)
            pred_boxes_xywh.append([x1, y1, w, h])
            mot_lines.append(f"{frame_idx},{obj_id},{x1},{y1},{w},{h},1,-1,-1,-1\n")

        gt_frame = gt_data.get(frame_idx, [])
        gt_ids = [g[0] for g in gt_frame]
        gt_boxes_xywh = [[g[1], g[2], g[3], g[4]] for g in gt_frame]

        dists = mm.distances.iou_matrix(gt_boxes_xywh, pred_boxes_xywh, max_iou=0.5)
        acc.update(gt_ids, pred_ids, dists)

    elapsed = time.perf_counter() - t_start
    fps = len(img_files) / elapsed if elapsed > 0 else 0.0
    return mot_lines, acc, fps


def save_comparison_plot(rows, out_path):
    """Save bar chart comparing MOTA, IDF1, and FPS across trackers."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return

    trackers = [r["tracker"] for r in rows]
    mota = [r["mota"] * 100.0 for r in rows]
    idf1 = [r["idf1"] * 100.0 for r in rows]

    x = np.arange(len(trackers))
    width = 0.35
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(x - width / 2, mota, width, label="MOTA (%)")
    ax.bar(x + width / 2, idf1, width, label="IDF1 (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(trackers)
    ax.set_ylabel("Score (%)")
    ax.set_title("MOT17 Tracker Comparison")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Evaluate trackers on MOT17 train sequences")
    parser.add_argument("--mot-dir", required=True, help="Path to MOT17/train directory")
    parser.add_argument("--mode", choices=["public", "dnn"], default="public", help="Detection source")
    parser.add_argument("--out-dir", default="results", help="Output directory for results and plots")
    args = parser.parse_args()

    if mm is None:
        raise ImportError("py-motmetrics is not installed. Run: pip install motmetrics")

    os.makedirs(args.out_dir, exist_ok=True)
    seq_dirs = sorted(
        d for d in glob.glob(os.path.join(args.mot_dir, "MOT17-*")) if os.path.isdir(d)
    )
    if not seq_dirs:
        raise RuntimeError(f"No MOT17-* sequence directories found in {args.mot_dir}")

    detector = ObjectDetector() if args.mode == "dnn" else None
    mh = mm.metrics.create()
    summary_rows = []

    for tracker_type in ["centroid", "hungarian", "kalman_hungarian"]:
        accs = []
        seq_names = []
        fps_list = []

        for seq_dir in seq_dirs:
            seq_name = os.path.basename(seq_dir)
            mot_lines, acc, fps = run_sequence(seq_dir, tracker_type, mode=args.mode, detector=detector)
            accs.append(acc)
            seq_names.append(seq_name)
            fps_list.append(fps)

            out_txt = os.path.join(args.out_dir, f"{seq_name}_{tracker_type}_{args.mode}.txt")
            with open(out_txt, "w", encoding="utf-8") as f:
                f.writelines(mot_lines)

        summary = mh.compute_many(
            accs,
            metrics=["mota", "idf1", "num_switches", "num_false_positives", "num_misses"],
            names=seq_names,
            generate_overall=True,
        )
        overall = summary.loc["OVERALL"]
        summary_rows.append(
            {
                "tracker": tracker_type,
                "mode": args.mode,
                "mota": float(overall["mota"]),
                "idf1": float(overall["idf1"]),
                "id_switches": int(overall["num_switches"]),
                "fp": int(overall["num_false_positives"]),
                "fn": int(overall["num_misses"]),
                "fps": float(np.mean(fps_list)),
            }
        )

    csv_path = os.path.join(args.out_dir, "mot17_results.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    md_path = os.path.join(args.out_dir, "mot17_results.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(f"# MOT17 Evaluation ({args.mode} detections)\n\n")
        f.write("| Tracker | MOTA | IDF1 | ID Switches | FP | FN | CPU FPS |\n")
        f.write("|---|---:|---:|---:|---:|---:|---:|\n")
        for r in summary_rows:
            f.write(
                f"| {r['tracker']} | {r['mota']*100:.2f}% | {r['idf1']*100:.2f}% | "
                f"{r['id_switches']} | {r['fp']} | {r['fn']} | {r['fps']:.1f} |\n"
            )

    save_comparison_plot(summary_rows, os.path.join(args.out_dir, "mot17_comparison.png"))
    print(f"Saved {csv_path} and {md_path}")


if __name__ == "__main__":
    main()

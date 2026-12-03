import argparse
import csv
import cv2
import numpy as np
from analytics import calculate_robotics_data, load_calibration
from config import KNOWN_WIDTH_PERSON
from detector import ObjectDetector


def evaluate_distance(csv_path, calibration_path="calibration.yaml", known_width=KNOWN_WIDTH_PERSON):
    detector = ObjectDetector()
    calib = load_calibration(calibration_path)

    dist_abs_errs = []
    dist_pct_errs = []
    angle_abs_errs = []
    skipped = 0

    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            img = cv2.imread(row["image_path"])
            if img is None:
                skipped += 1
                continue

            rects, _ = detector.detect_dnn(img)
            if not rects:
                skipped += 1
                continue

            # Pick largest bounding box as primary target
            best_rect = max(rects, key=lambda r: (r[2] - r[0]) * (r[3] - r[1]))
            pred_dist, pred_angle = calculate_robotics_data(
                img.shape[1], best_rect, known_width=known_width, calibration=calib
            )

            true_dist = float(row["true_distance_m"])
            true_angle = float(row["true_angle_deg"])

            err_d = abs(pred_dist - true_dist)
            dist_abs_errs.append(err_d)
            if true_dist > 0:
                dist_pct_errs.append((err_d / true_dist) * 100.0)
            angle_abs_errs.append(abs(pred_angle - true_angle))

    if not dist_abs_errs:
        raise RuntimeError("No valid detections evaluated.")

    return {
        "evaluated": len(dist_abs_errs),
        "skipped": skipped,
        "distance_mae_m": float(np.mean(dist_abs_errs)),
        "distance_mape_pct": float(np.mean(dist_pct_errs)) if dist_pct_errs else 0.0,
        "angle_mae_deg": float(np.mean(angle_abs_errs)),
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate monocular distance and bearing accuracy")
    parser.add_argument("--csv", required=True, help="CSV with columns: image_path,true_distance_m,true_angle_deg")
    parser.add_argument("--calibration", default="calibration.yaml", help="Path to calibration.yaml")
    parser.add_argument("--known-width", type=float, default=KNOWN_WIDTH_PERSON, help="Known target width in meters")
    args = parser.parse_args()

    res = evaluate_distance(args.csv, args.calibration, args.known_width)
    print(f"Evaluated: {res['evaluated']} images (skipped: {res['skipped']})")
    print(f"Distance MAE:  {res['distance_mae_m']:.3f} m")
    print(f"Distance MAPE: {res['distance_mape_pct']:.2f} %")
    print(f"Angle MAE:     {res['angle_mae_deg']:.2f} deg")


if __name__ == "__main__":
    main()

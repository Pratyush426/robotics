import argparse
import glob
import os
import cv2
import numpy as np


def calibrate_camera(image_paths, cols=9, rows=6, square_size=0.025, output_path="calibration.yaml"):
    """Run checkerboard camera calibration and save intrinsics to calibration.yaml."""
    pattern_size = (cols, rows)
    objp = np.zeros((rows * cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_size

    obj_points = []
    img_points = []
    img_size = None

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

    for path in image_paths:
        img = cv2.imread(path)
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if img_size is None:
            img_size = (gray.shape[1], gray.shape[0])

        found, corners = cv2.findChessboardCorners(gray, pattern_size, None)
        if found:
            corners_refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
            obj_points.append(objp)
            img_points.append(corners_refined)

    if not obj_points:
        raise RuntimeError(f"No valid {cols}x{rows} checkerboard corners found in {len(image_paths)} images.")

    ret, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
        obj_points, img_points, img_size, None, None
    )

    total_err = 0.0
    total_pts = 0
    for i in range(len(obj_points)):
        proj, _ = cv2.projectPoints(obj_points[i], rvecs[i], tvecs[i], camera_matrix, dist_coeffs)
        err = cv2.norm(img_points[i], proj, cv2.NORM_L2)
        total_err += err ** 2
        total_pts += len(obj_points[i])
    mean_reproj_error = float(np.sqrt(total_err / total_pts))

    fs = cv2.FileStorage(output_path, cv2.FILE_STORAGE_WRITE)
    fs.write("camera_matrix", camera_matrix)
    fs.write("dist_coeffs", dist_coeffs)
    fs.write("image_width", int(img_size[0]))
    fs.write("image_height", int(img_size[1]))
    fs.write("reprojection_error", mean_reproj_error)
    fs.release()

    return camera_matrix, dist_coeffs, mean_reproj_error, len(obj_points)


def main():
    parser = argparse.ArgumentParser(description="Checkerboard camera calibration")
    parser.add_argument("--images", required=True, help="Directory or glob pattern of checkerboard images")
    parser.add_argument("--cols", type=int, default=9, help="Inner corners per row (default: 9)")
    parser.add_argument("--rows", type=int, default=6, help="Inner corners per column (default: 6)")
    parser.add_argument("--square-size", type=float, default=0.025, help="Square size in meters (default: 0.025)")
    parser.add_argument("--output", default="calibration.yaml", help="Output YAML path (default: calibration.yaml)")
    args = parser.parse_args()

    if os.path.isdir(args.images):
        paths = sorted(
            glob.glob(os.path.join(args.images, "*.jpg"))
            + glob.glob(os.path.join(args.images, "*.png"))
            + glob.glob(os.path.join(args.images, "*.jpeg"))
        )
    else:
        paths = sorted(glob.glob(args.images))

    K, dist, reproj_err, n_used = calibrate_camera(
        paths, cols=args.cols, rows=args.rows, square_size=args.square_size, output_path=args.output
    )
    print(f"Calibrated using {n_used}/{len(paths)} images -> {args.output}")
    print(f"fx={K[0, 0]:.2f}, fy={K[1, 1]:.2f}, cx={K[0, 2]:.2f}, cy={K[1, 2]:.2f}")
    print(f"dist_coeffs={dist.ravel().round(5).tolist()}")
    print(f"Mean reprojection error: {reproj_err:.4f} px")


if __name__ == "__main__":
    main()

import numpy as np
from analytics import calculate_robotics_data
from kalman import KalmanBoxTracker
from tracker import HungarianTracker


def test_kalman_constant_velocity_reduces_error():
    rng = np.random.default_rng(42)
    kf = KalmanBoxTracker((100, 100, 150, 200))

    meas_errors = []
    kf_errors = []
    for t in range(1, 31):
        true_cx = 125.0 + 4.0 * t
        true_cy = 150.0 + 2.0 * t
        noisy_cx = true_cx + rng.normal(0.0, 4.0)
        noisy_cy = true_cy + rng.normal(0.0, 4.0)
        noisy_box = (noisy_cx - 25, noisy_cy - 50, noisy_cx + 25, noisy_cy + 50)

        kf.predict()
        kf.update(noisy_box)
        est_cx, est_cy = kf.get_centroid()

        meas_errors.append(np.hypot(noisy_cx - true_cx, noisy_cy - true_cy))
        kf_errors.append(np.hypot(est_cx - true_cx, est_cy - true_cy))

    assert np.mean(kf_errors[5:]) < np.mean(meas_errors[5:])


def test_hungarian_assignment_optimal_matching():
    tracker = HungarianTracker(use_kalman=False, max_age=5, min_hits=1, iou_threshold=0.3)
    # Frame 1: two distinct boxes
    objs1, _ = tracker.update([(0, 0, 40, 80), (200, 200, 240, 280)])
    assert list(objs1.keys()) == [0, 1]

    # Frame 2: detections arrive in reversed order with slight shift
    objs2, rects2 = tracker.update([(202, 201, 242, 281), (2, 1, 42, 81)])
    assert set(objs2.keys()) == {0, 1}
    assert rects2[0] == (2, 1, 42, 81)
    assert rects2[1] == (202, 201, 242, 281)


def test_track_birth_and_death():
    tracker = HungarianTracker(use_kalman=True, max_age=2, min_hits=3, iou_threshold=0.3)
    # Run past initial min_hits grace window with empty frames
    for _ in range(4):
        tracker.update([])

    # Frame 5: first hit -> tentative, not yet confirmed
    objs, _ = tracker.update([(50, 50, 100, 150)])
    assert len(objs) == 0

    # Frame 6: second hit -> still tentative
    objs, _ = tracker.update([(52, 50, 102, 150)])
    assert len(objs) == 0

    # Frame 7: third hit -> confirmed!
    objs, _ = tracker.update([(54, 50, 104, 150)])
    assert len(objs) == 1

    # Miss 3 frames (> max_age=2) -> track should die
    for _ in range(3):
        objs, _ = tracker.update([])
    assert len(tracker.tracks) == 0


def test_calibration_to_distance_and_bearing():
    K = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]])
    dist = np.zeros(5)

    # Centered box of width 100 px, known_width=0.5m -> d = 0.5 * 600 / 100 = 3.0m, angle = 0.0 deg
    d, angle = calculate_robotics_data(640, (270, 100, 370, 300), known_width=0.5, calibration=(K, dist))
    assert d == 3.0
    assert angle == 0.0

    # Shifted right by 600 px? Let's shift center by +600 px? No, +300 px -> atan2(300, 600) = 26.6 deg
    d2, angle2 = calculate_robotics_data(640, (570, 100, 670, 300), known_width=0.5, calibration=(K, dist))
    assert d2 == 3.0
    assert abs(angle2 - 26.6) <= 0.1

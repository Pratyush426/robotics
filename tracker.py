from scipy.spatial import distance as dist
from scipy.optimize import linear_sum_assignment
from collections import OrderedDict, deque
import numpy as np
from config import (
    TRAJECTORY_HISTORY,
    TRACKER_TYPE,
    MAX_DISAPPEARED,
    MAX_DISTANCE,
    KF_MAX_AGE,
    KF_MIN_HITS,
    IOU_THRESHOLD,
)
from kalman import KalmanBoxTracker


def compute_iou_matrix(boxes_a, boxes_b):
    """Compute pairwise IoU matrix between two lists of [x1, y1, x2, y2] boxes."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)

    a = np.asarray(boxes_a, dtype=np.float64)[:, None, :]  # (N, 1, 4)
    b = np.asarray(boxes_b, dtype=np.float64)[None, :, :]  # (1, M, 4)

    x1 = np.maximum(a[..., 0], b[..., 0])
    y1 = np.maximum(a[..., 1], b[..., 1])
    x2 = np.minimum(a[..., 2], b[..., 2])
    y2 = np.minimum(a[..., 3], b[..., 3])

    inter_w = np.maximum(0.0, x2 - x1)
    inter_h = np.maximum(0.0, y2 - y1)
    inter_area = inter_w * inter_h

    area_a = np.maximum(0.0, a[..., 2] - a[..., 0]) * np.maximum(0.0, a[..., 3] - a[..., 1])
    area_b = np.maximum(0.0, b[..., 2] - b[..., 0]) * np.maximum(0.0, b[..., 3] - b[..., 1])
    union = area_a + area_b - inter_area

    return np.where(union > 0.0, inter_area / union, 0.0)


def _box_centroid(box):
    return (int((box[0] + box[2]) / 2.0), int((box[1] + box[3]) / 2.0))


class _StaticBoxTrack:
    """Minimal non-Kalman track state for Hungarian-only baseline."""

    def __init__(self, bbox):
        self.bbox = tuple(int(v) for v in bbox)
        self.time_since_update = 0
        self.hits = 1
        self.hit_streak = 1
        self.age = 0

    def predict(self):
        self.age += 1
        if self.time_since_update > 0:
            self.hit_streak = 0
        self.time_since_update += 1
        return self.bbox

    def update(self, bbox):
        self.bbox = tuple(int(v) for v in bbox)
        self.time_since_update = 0
        self.hits += 1
        self.hit_streak += 1

    def get_state(self):
        return self.bbox

    def get_centroid(self):
        return _box_centroid(self.bbox)


class HungarianTracker:
    """
    Multi-object tracker using scipy.optimize.linear_sum_assignment.

    Supports both Kalman-predicted boxes (use_kalman=True) and raw last-box
    matching (use_kalman=False) as an ablation baseline.
    """

    def __init__(
        self,
        use_kalman=True,
        max_age=KF_MAX_AGE,
        min_hits=KF_MIN_HITS,
        iou_threshold=IOU_THRESHOLD,
        max_distance=MAX_DISTANCE,
    ):
        self.use_kalman = use_kalman
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.max_distance = max_distance

        self.next_id = 0
        self.tracks = OrderedDict()
        self.history = OrderedDict()
        self.frame_count = 0

    def _spawn_track(self, bbox):
        track = KalmanBoxTracker(bbox) if self.use_kalman else _StaticBoxTrack(bbox)
        tid = self.next_id
        self.tracks[tid] = track
        self.history[tid] = deque(maxlen=TRAJECTORY_HISTORY)
        self.history[tid].append(_box_centroid(bbox))
        self.next_id += 1
        return tid

    def _deregister(self, tid):
        del self.tracks[tid]
        del self.history[tid]

    def predict_future(self, obj_id, frames_ahead=10):
        track = self.tracks.get(obj_id)
        if track is None or not hasattr(track, "predict_future"):
            return None
        return track.predict_future(frames_ahead=frames_ahead)

    def update(self, rects):
        self.frame_count += 1
        rects = [tuple(int(v) for v in r) for r in rects]

        # 1. Predict step for all existing tracks
        track_ids = list(self.tracks.keys())
        predicted_boxes = []
        for tid in track_ids:
            predicted_boxes.append(self.tracks[tid].predict())

        # 2. Build cost matrix: 1 - IoU, with centroid-distance fallback
        matched_indices = []
        unmatched_tracks = set(range(len(track_ids)))
        unmatched_dets = set(range(len(rects)))

        if len(track_ids) > 0 and len(rects) > 0:
            iou_mat = compute_iou_matrix(predicted_boxes, rects)
            pred_centroids = np.array([_box_centroid(b) for b in predicted_boxes], dtype=np.float64)
            det_centroids = np.array([_box_centroid(b) for b in rects], dtype=np.float64)
            dist_mat = dist.cdist(pred_centroids, det_centroids)

            large_cost = 1e6
            cost_mat = np.full((len(track_ids), len(rects)), large_cost, dtype=np.float64)
            for r in range(len(track_ids)):
                for c in range(len(rects)):
                    if iou_mat[r, c] >= self.iou_threshold:
                        cost_mat[r, c] = 1.0 - iou_mat[r, c]
                    elif dist_mat[r, c] <= self.max_distance:
                        # Fallback: prefer any IoU match over centroid-only match
                        cost_mat[r, c] = 1.0 + (dist_mat[r, c] / max(1.0, float(self.max_distance)))

            row_ind, col_ind = linear_sum_assignment(cost_mat)
            for r, c in zip(row_ind, col_ind):
                if cost_mat[r, c] < large_cost:
                    matched_indices.append((r, c))
                    unmatched_tracks.discard(r)
                    unmatched_dets.discard(c)

        # 3. Update matched tracks
        for r, c in matched_indices:
            tid = track_ids[r]
            self.tracks[tid].update(rects[c])
            self.history[tid].append(self.tracks[tid].get_centroid())

        # 4. Birth new tracks for unmatched detections
        for c in unmatched_dets:
            self._spawn_track(rects[c])

        # 5. Prune dead tracks
        for r in list(unmatched_tracks):
            tid = track_ids[r]
            if self.tracks[tid].time_since_update > self.max_age:
                self._deregister(tid)

        # 6. Return confirmed active tracks
        objects = OrderedDict()
        rect_dict = OrderedDict()
        for tid, track in self.tracks.items():
            if track.time_since_update == 0 and (
                track.hits >= self.min_hits or self.frame_count <= self.min_hits
            ):
                objects[tid] = track.get_centroid()
                rect_dict[tid] = track.get_state()

        return objects, rect_dict


def create_tracker(tracker_type=TRACKER_TYPE):
    """Factory to instantiate 'kalman_hungarian', 'hungarian', or 'centroid'."""
    t = tracker_type.lower()
    if t == "kalman_hungarian":
        return HungarianTracker(use_kalman=True)
    if t == "hungarian":
        return HungarianTracker(use_kalman=False)
    if t == "centroid":
        return CentroidTracker(maxDisappeared=MAX_DISAPPEARED, maxDistance=MAX_DISTANCE)
    raise ValueError(f"Unknown tracker_type: {tracker_type}")

class CentroidTracker:
    def __init__(self, maxDisappeared=50, maxDistance=50):
        self.nextObjectID = 0
        self.objects = OrderedDict()
        self.disappeared = OrderedDict()
        self.history = OrderedDict() # Stores deque of centroids
        self.maxDisappeared = maxDisappeared
        self.maxDistance = maxDistance

    def register(self, centroid):
        self.objects[self.nextObjectID] = centroid
        self.disappeared[self.nextObjectID] = 0
        self.history[self.nextObjectID] = deque(maxlen=TRAJECTORY_HISTORY)
        self.history[self.nextObjectID].append(centroid)
        self.nextObjectID += 1

    def deregister(self, objectID):
        del self.objects[objectID]
        del self.disappeared[objectID]
        del self.history[objectID]

    def update(self, rects):
        if len(rects) == 0:
            for objectID in list(self.disappeared.keys()):
                self.disappeared[objectID] += 1
                if self.disappeared[objectID] > self.maxDisappeared:
                    self.deregister(objectID)
            return self.objects, {}

        inputCentroids = np.zeros((len(rects), 2), dtype="int")
        for (i, (startX, startY, endX, endY)) in enumerate(rects):
            cX = int((startX + endX) / 2.0)
            cY = int((startY + endY) / 2.0)
            inputCentroids[i] = (cX, cY)

        if len(self.objects) == 0:
            for i in range(0, len(inputCentroids)):
                self.register(inputCentroids[i])
            return self.objects, {i: (rects[i][0], rects[i][1], rects[i][2], rects[i][3]) for i in range(len(rects))}

        objectIDs = list(self.objects.keys())
        objectCentroids = list(self.objects.values())

        D = dist.cdist(np.array(objectCentroids), inputCentroids)

        rows = D.min(axis=1).argsort()
        cols = D.argmin(axis=1)[rows]

        usedRows = set()
        usedCols = set()

        rect_dict = {}

        for (row, col) in zip(rows, cols):
            if row in usedRows or col in usedCols:
                continue

            if D[row, col] > self.maxDistance:
                continue

            objectID = objectIDs[row]
            self.objects[objectID] = inputCentroids[col]
            self.disappeared[objectID] = 0
            self.history[objectID].append(inputCentroids[col])
            rect_dict[objectID] = rects[col]

            usedRows.add(row)
            usedCols.add(col)

        unusedRows = set(range(0, D.shape[0])).difference(usedRows)
        unusedCols = set(range(0, D.shape[1])).difference(usedCols)

        for row in unusedRows:
            objectID = objectIDs[row]
            self.disappeared[objectID] += 1
            if self.disappeared[objectID] > self.maxDisappeared:
                self.deregister(objectID)

        for col in unusedCols:
            self.register(inputCentroids[col])
            rect_dict[self.nextObjectID - 1] = rects[col]

        return self.objects, rect_dict

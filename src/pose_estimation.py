"""
pose_estimation.py  –  Multi-view 3-D skeleton from CCTV videos
================================================================
Backend: rtmlib + onnxruntime-gpu  (no mmdet, lighter dependency)
Output : CSV  (frame_idx, j0_x…j132_z)  AND  TRC for OpenSim / OpenCap

Coordinate convention after alignment
--------------------------------------
  X  – lateral (right positive)
  Y  – height  (floor = 0, up positive)
  Z  – depth / walking direction

TRC is written in millimetres (OpenSim expects mm).
The 17 COCO body keypoints are mapped to biomechanically meaningful
marker names so opencap-processing / OpenSim IK can consume them directly.
"""

from __future__ import annotations

import cv2, os, csv, functools
import numpy as np
from matplotlib import pyplot as plt

# rtmlib – lightweight ONNX-runtime backend (replaces MMPoseInferencer)
from rtmlib import RTMO, RTMPose, draw_skeleton, Body, Wholebody

from src.utils_floor_align import (
    INFO, DEBUG, ERROR, SUCCESS, WARNING,
    VIDEO_PATHS, OUTPUT_CSV, OUTPUT_TRC, CALIBRATION_FILE,
    FPS_ANALYSIS, SKELETON_SMOOTHING, INTERPOLATE_MISSING, ALIGNMENT_METHOD,
    X_LIMITS, Y_LIMITS, Z_LIMITS,
    SkeletonSmoother, PersonSelector, MultiviewTriangulator,
    interpolate_skeleton,
)

# ─────────────────────────────────────────────
#  Model selection
# ─────────────────────────────────────────────
# 'wholebody'  → RTMW-x  133 keypoints  (full body + face + hands)
# 'body'       → RTMPose-l  17 keypoints (COCO body only, faster)
POSE_MODE      = "wholebody"     # change to 'body' if you want COCO-17 only
CONFIDENCE_THR = 0.6
ONNX_BACKEND   = "onnxruntime"   # or "openvino"

# rtmlib uses built-in download URLs; 'performance' mode cached files are
# already present in ~/.cache/rtmlib/hub/checkpoints/


# ─────────────────────────────────────────────
#  Keypoint index definitions (WholeBody / COCO)
# ─────────────────────────────────────────────
# COCO-17 body indices (same in both COCO and WholeBody first 17 slots)
COCO_BODY_INDICES = list(range(17))

# WholeBody foot indices (used for floor alignment)
FOOT_INDICES_WB  = [17, 19, 20, 22]  # L_BigToe, L_Heel, R_BigToe, R_Heel

# For COCO-17, use ankle indices for floor alignment
FOOT_INDICES_C17 = [15, 16]          # L_Ankle, R_Ankle


# ─────────────────────────────────────────────────────────────────────────────
#  COCO-17 → OpenSim marker name mapping
#  OpenCap uses these exact names in its LaiUhlrich2022 model
# ─────────────────────────────────────────────────────────────────────────────
COCO17_TO_OPENSIM = {
    0:  "Nose",
    1:  "L_Eye",
    2:  "R_Eye",
    3:  "L_Ear",
    4:  "R_Ear",
    5:  "L_Shoulder",
    6:  "R_Shoulder",
    7:  "L_Elbow",
    8:  "R_Elbow",
    9:  "L_Wrist",
    10: "R_Wrist",
    11: "L_Hip",
    12: "R_Hip",
    13: "L_Knee",
    14: "R_Knee",
    15: "L_Ankle",
    16: "R_Ankle",
}

# Additional WholeBody foot markers that OpenCap / biomechanics uses
WHOLEBODY_EXTRA_TO_OPENSIM = {
    17: "L_BigToe",
    18: "L_SmallToe",
    19: "L_Heel",
    20: "R_BigToe",
    21: "R_SmallToe",
    22: "R_Heel",
}


# ─────────────────────────────────────────────
#  Floor rotation  (unchanged from v3)
# ─────────────────────────────────────────────
def compute_floor_rotation(foot_pts_camera_space: np.ndarray):
    """Robust two-step floor alignment (Y-down camera space → Y-up world)."""
    if len(foot_pts_camera_space) < 6:
        print(WARNING + "compute_floor_rotation: too few points — returning identity.")
        return np.eye(3), 0.0

    R1 = np.diag([1., -1., -1.])

    y_cam = foot_pts_camera_space[:, 1]
    z_cam = foot_pts_camera_space[:, 2]

    z30 = np.percentile(z_cam, 30)
    z70 = np.percentile(z_cam, 70)
    near_y = y_cam[z_cam <= z30]
    far_y  = y_cam[z_cam >= z70]

    if len(near_y) < 3 or len(far_y) < 3:
        rot = foot_pts_camera_space @ R1.T
        return R1, float(np.percentile(rot[:, 1], 5))

    y_floor_near  = np.percentile(near_y, 90)
    y_floor_far   = np.percentile(far_y,  90)
    z_center_near = float(np.median(z_cam[z_cam <= z30]))
    z_center_far  = float(np.median(z_cam[z_cam >= z70]))

    dz        = z_center_far - z_center_near
    slope_cam = (y_floor_far - y_floor_near) / dz if abs(dz) > 0.1 else 0.0

    theta = float(np.arctan(slope_cam))
    ct, st = np.cos(theta), np.sin(theta)
    R2 = np.array([[1, 0, 0],
                   [0, ct, -st],
                   [0, st,  ct]])
    R_fix = R2 @ R1

    rotated      = foot_pts_camera_space @ R_fix.T
    floor_offset = float(np.percentile(rotated[:, 1], 5))

    print(INFO + f"Floor rotation: slope={slope_cam:.4f}  "
                 f"theta={np.degrees(theta):.2f}°  "
                 f"offset={floor_offset:.3f} m")
    return R_fix, floor_offset


# ─────────────────────────────────────────────
#  rtmlib inference wrapper
# ─────────────────────────────────────────────
def build_inferencer(mode: str):
    """Return a callable f(bgr_frame) → (keypoints, scores) for one person."""
    if mode == "wholebody":
        model = Wholebody(
            mode="performance",
            backend=ONNX_BACKEND,
            device="cuda",
        )
    else:
        model = Body(
            mode="balanced",
            backend=ONNX_BACKEND,
            device="cuda",
        )
    return model


def run_inference(model, frame):
    """
    Returns list of dicts:
        [{"keypoints": (N,2), "keypoint_scores": (N,), "bbox": [x1,y1,x2,y2]}, ...]
    Compatible with the existing PersonSelector / MultiviewTriangulator API.
    """
    keypoints_list, scores_list = model(frame)  # rtmlib returns arrays directly
    results = []
    for kpts, scores in zip(keypoints_list, scores_list):
        # estimate bbox from keypoints
        valid = kpts[scores > 0.1]
        if len(valid) == 0:
            bbox = [0, 0, frame.shape[1], frame.shape[0]]
        else:
            x1, y1 = valid.min(axis=0)
            x2, y2 = valid.max(axis=0)
            bbox = [float(x1), float(y1), float(x2), float(y2)]
        results.append({
            "keypoints":       kpts,
            "keypoint_scores": scores,
            "bbox":            [bbox],   # keep same shape as MMPose output
        })
    return results


# ─────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────
def main():
    print(INFO + f"Initializing rtmlib ({POSE_MODE}) with {ONNX_BACKEND}...")
    model = build_inferencer(POSE_MODE)

    foot_indices = FOOT_INDICES_WB if POSE_MODE == "wholebody" else FOOT_INDICES_C17

    caps = [cv2.VideoCapture(v) for v in VIDEO_PATHS]
    print(DEBUG + "Video paths:")
    for v in VIDEO_PATHS:
        print(DEBUG + "  " + v)

    if not all(c.isOpened() for c in caps):
        print(ERROR + "Could not open one or more video files.")
        return

    triangulator = MultiviewTriangulator(CALIBRATION_FILE, VIDEO_PATHS)

    # ── Initialisation frame ──
    frames_0 = []
    for c in caps:
        ret, f = c.read()
        frames_0.append(f)
        c.set(cv2.CAP_PROP_POS_FRAMES, 0)

    print(INFO + "Detecting persons for initialisation...")
    res_0 = [run_inference(model, f) for f in frames_0]

    selector    = PersonSelector()
    target_idx  = selector.select_person(frames_0[0], res_0[0])
    ref_kpts    = res_0[0][target_idx]["keypoints"]
    num_joints  = len(ref_kpts)
    print(INFO + f"Detected {num_joints} keypoints from model.")

    indices = {0: target_idx}
    prev_centroids = {}

    for i in range(1, len(caps)):
        idx = selector.match_person(ref_kpts, res_0[i], triangulator, 0, i)
        indices[i] = idx
        print(f"Cam {i+1}: matched person {idx}")

    for i in range(len(caps)):
        bbox = res_0[i][indices[i]]["bbox"][0]
        prev_centroids[i] = ((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2)

    # ── Processing loop ──
    print(INFO + "Starting processing loop...")
    raw_3d_history = []
    frame_idx = 0

    plt.ion()
    fig = plt.figure(figsize=(10, 8))
    ax  = fig.add_subplot(111, projection="3d")
    ax.view_init(elev=20, azim=45)

    while True:
        frames = [c.read()[1] for c in caps]
        if any(f is None for f in frames):
            break

        all_preds = [run_inference(model, f) for f in frames]
        pts_3d_frame = np.full((num_joints, 3), np.nan)

        current_indices = {}
        for i, preds in enumerate(all_preds):
            if not preds:
                continue
            last_cx, last_cy = prev_centroids[i]
            best_idx, min_dist = -1, float("inf")
            for p_idx, p in enumerate(preds):
                bbox = p["bbox"][0]
                cx  = (bbox[0] + bbox[2]) / 2
                cy  = (bbox[1] + bbox[3]) / 2
                d   = np.hypot(cx - last_cx, cy - last_cy)
                if d < min_dist:
                    min_dist, best_idx = d, p_idx
            if best_idx != -1 and min_dist < 200:
                current_indices[i] = best_idx
                bbox = preds[best_idx]["bbox"][0]
                prev_centroids[i] = ((bbox[0] + bbox[2]) / 2,
                                     (bbox[1] + bbox[3]) / 2)

        for j in range(num_joints):
            views = []
            for cam_idx in range(len(caps)):
                if cam_idx not in current_indices:
                    continue
                p_idx = current_indices[cam_idx]
                pred  = all_preds[cam_idx][p_idx]
                score = pred["keypoint_scores"][j]
                if score > CONFIDENCE_THR:
                    u, v = pred["keypoints"][j]
                    views.append((cam_idx, (float(u), float(v))))
            pts_3d_frame[j] = triangulator.triangulate_one_point(views)

        raw_3d_history.append(pts_3d_frame)

        if frame_idx % 10 == 0:
            print(f"  captured frame {frame_idx}...", end="\r")
        frame_idx += 1

    for c in caps:
        c.release()

    print(SUCCESS + f"\nCaptured {len(raw_3d_history)} frames.")
    print(INFO + "Post-processing...")

    # ── Interpolation ──
    if INTERPOLATE_MISSING:
        print(INFO + "Applying linear interpolation for missing points...")
        processed_data = interpolate_skeleton(np.array(raw_3d_history))
    else:
        processed_data = np.array(raw_3d_history)

    # ── Floor alignment ──
    R_fix        = np.eye(3)
    floor_offset = 0.0

    all_foot_pts = []
    for f in range(len(processed_data)):
        for j in foot_indices:
            pt = processed_data[f, j]
            if not np.isnan(pt[0]):
                all_foot_pts.append(pt)

    if len(all_foot_pts) >= 10:
        print(INFO + f"Floor alignment: {len(all_foot_pts)} foot points across "
                     f"{len(processed_data)} frames.")
        R_fix, floor_offset = compute_floor_rotation(np.array(all_foot_pts))
    else:
        print(WARNING + "Not enough valid foot points — floor alignment skipped.")

    if ALIGNMENT_METHOD.lower() == "charuco":
        try:
            npz = np.load(CALIBRATION_FILE)
            if "R_align" in npz:
                R_fix        = npz["R_align"].astype(float)
                floor_offset = float(npz["floor_offset"]) if "floor_offset" in npz else 0.0
                print(SUCCESS + f"ChArUco R_align loaded from NPZ (overrides PCA). "
                                f"offset={floor_offset:.3f} m")
            else:
                print(WARNING + "'R_align' not in NPZ — keeping PCA result.")
        except Exception as exc:
            print(WARNING + f"Could not load NPZ ({exc}) — keeping PCA result.")

    # ── Alignment diagnostic ──
    heel_idx = foot_indices[-1] if POSE_MODE != "wholebody" else 19
    nose_idx = 0
    print(INFO + "── Alignment check ──")
    check_frames = (list(range(min(4, len(processed_data)))) +
                    list(range(len(processed_data)-1,
                               max(-1, len(processed_data)-5), -1)))
    for f in check_frames:
        h = processed_data[f, heel_idx]
        n = processed_data[f, nose_idx]
        if np.isnan(h[0]) or np.isnan(n[0]):
            continue
        h_al = float((h @ R_fix.T)[1]) - floor_offset
        n_al = float((n @ R_fix.T)[1]) - floor_offset
        print(f"  frame {f:4d}   heel_Y={h_al:.3f} m  nose_Y={n_al:.3f} m")
    print(INFO + "─────────────────────")

    # ── Smooth + store final data ──
    smoother   = SkeletonSmoother(num_joints=num_joints, fps=FPS_ANALYSIS)
    final_data = []

    for i, frame in enumerate(processed_data):
        aligned        = frame @ R_fix.T
        aligned[:, 1] -= floor_offset
        aligned[:, 0]  = -aligned[:, 0]   # flip L/R

        smoothed = smoother.update(aligned) if SKELETON_SMOOTHING else aligned
        final_data.append(smoothed)

        # Live visualisation (every 2nd frame)
        if i % 2 == 0:
            ax.cla()
            valid = smoothed[~np.isnan(smoothed[:, 0])]
            if len(valid) > 0:
                ax.scatter(valid[:, 0], valid[:, 2], valid[:, 1], c="red", s=1)
                ax.set_xlim(X_LIMITS)
                ax.set_ylim(Y_LIMITS)
                ax.set_zlim(Z_LIMITS)
                ax.set_xlabel("X (Width)")
                ax.set_ylabel("Z (Depth)")
                ax.set_zlabel("Y (Height)")
                ax.set_title(f"Aligned Frame {i}")
            plt.pause(0.001)

    # ── Save CSV ──
    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
    with open(OUTPUT_CSV, "w", newline="") as f_csv:
        writer = csv.writer(f_csv)
        header = ["frame_idx"]
        for i in range(num_joints):
            header.extend([f"j{i}_x", f"j{i}_y", f"j{i}_z"])
        writer.writerow(header)
        for idx, frame in enumerate(final_data):
            row = [idx]
            for p in frame:
                if np.isnan(p[0]):
                    row.extend(["", "", ""])
                else:
                    row.extend([f"{p[0]:.4f}", f"{p[1]:.4f}", f"{p[2]:.4f}"])
            writer.writerow(row)

    print(SUCCESS + f"CSV saved: {OUTPUT_CSV}")

    # ── Save TRC (for OpenSim / opencap-processing) ──
    os.makedirs(os.path.dirname(OUTPUT_TRC), exist_ok=True)
    write_trc(final_data, OUTPUT_TRC, fps=FPS_ANALYSIS,
              num_joints=num_joints, pose_mode=POSE_MODE)
    print(SUCCESS + f"TRC saved: {OUTPUT_TRC}")

    print(INFO + "Closing visualisation in 3 s...")
    plt.pause(3)
    cv2.destroyAllWindows()
    plt.close()


# ─────────────────────────────────────────────────────────────────────────────
#  TRC writer
# ─────────────────────────────────────────────────────────────────────────────
def _get_marker_names(num_joints: int, pose_mode: str) -> list[str]:
    """
    Return a list of marker names matching the OpenSim LaiUhlrich2022 model
    as closely as possible.  Unknown joints get generic names.
    """
    names = []
    mapping = {**COCO17_TO_OPENSIM}
    if pose_mode == "wholebody":
        mapping.update(WHOLEBODY_EXTRA_TO_OPENSIM)

    for i in range(num_joints):
        names.append(mapping.get(i, f"j{i}"))
    return names


def write_trc(final_data: list, trc_path: str, fps: float,
              num_joints: int, pose_mode: str) -> None:
    """
    Write a standard OpenSim .trc file from the aligned 3-D skeleton.

    Units: millimetres  (OpenSim default; opencap-processing expects mm)
    Coordinate system: Y-up, same as final_data after alignment.

    TRC format:
        Line 1: PathFileType  4  (X/Y/Z)  <filename>
        Line 2: DataRate  CameraRate  NumFrames  NumMarkers  Units  OrigDataRate  OrigDataStartFrame  OrigNumFrames
        Line 3: Frame#  Time  <MarkerName1>  ...  (marker names, repeated for X/Y/Z)
        Line 4: blank  blank  X1  Y1  Z1  X2  Y2  Z2  ...
        Data rows
    """
    marker_names = _get_marker_names(num_joints, pose_mode)
    num_frames   = len(final_data)
    mm           = 1000.0          # metres → millimetres

    os.makedirs(os.path.dirname(trc_path), exist_ok=True)

    with open(trc_path, "w") as f:
        # Header line 1
        f.write(f"PathFileType\t4\t(X/Y/Z)\t{os.path.basename(trc_path)}\n")

        # Header line 2
        f.write(
            f"DataRate\tCameraRate\tNumFrames\tNumMarkers\tUnits\t"
            f"OrigDataRate\tOrigDataStartFrame\tOrigNumFrames\n"
        )
        f.write(
            f"{fps:.2f}\t{fps:.2f}\t{num_frames}\t{num_joints}\t"
            f"mm\t{fps:.2f}\t1\t{num_frames}\n"
        )

        # Header line 3 – Frame#, Time, then marker name repeated per group-of-3
        col3 = "\t".join(f"{n}\t\t" for n in marker_names)
        f.write(f"Frame#\tTime\t{col3}\n")

        # Header line 4 – empty, empty, then X1 Y1 Z1 X2 Y2 Z2 …
        xyz_cols = "\t".join(
            f"X{i+1}\tY{i+1}\tZ{i+1}" for i in range(num_joints)
        )
        f.write(f"\t\t{xyz_cols}\n")

        # Blank line
        f.write("\n")

        # Data rows
        for frame_no, frame in enumerate(final_data):
            t   = frame_no / fps
            row = [str(frame_no + 1), f"{t:.4f}"]
            for pt in frame:
                if np.isnan(pt[0]):
                    row.extend(["", "", ""])
                else:
                    # metres → millimetres
                    row.extend([
                        f"{pt[0]*mm:.4f}",
                        f"{pt[1]*mm:.4f}",
                        f"{pt[2]*mm:.4f}",
                    ])
            f.write("\t".join(row) + "\n")


if __name__ == "__main__":
    main()

"""
csv_to_trc.py  –  Convert existing skeleton CSV to OpenSim .trc
================================================================
Use this if you already have CSV output from an earlier pose_estimation run
and want to feed it into opencap-processing / OpenSim without re-running inference.

Usage:
    python csv_to_trc.py                         # uses paths from session.yaml
    python csv_to_trc.py --csv path/to/file.csv  # override CSV path

Output:
    Same directory as CSV, same name but .trc extension.

Coordinate mapping (CSV → TRC):
    CSV columns j*_x, j*_y, j*_z are already in metres, Y-up.
    TRC is written in millimetres (OpenSim default).
"""

import os, sys, csv, argparse
import numpy as np

from src.utils_floor_align import OUTPUT_CSV, FPS_ANALYSIS, INFO, SUCCESS, ERROR, OUTPUT_TRC

# ─── Marker name tables (same as pose_estimation.py) ─────────────────────────
COCO17_TO_OPENSIM = {
    0: "Nose",      1: "L_Eye",      2: "R_Eye",
    3: "L_Ear",     4: "R_Ear",      5: "L_Shoulder",
    6: "R_Shoulder",7: "L_Elbow",    8: "R_Elbow",
    9: "L_Wrist",  10: "R_Wrist",   11: "L_Hip",
    12: "R_Hip",   13: "L_Knee",    14: "R_Knee",
    15: "L_Ankle", 16: "R_Ankle",
}
WHOLEBODY_EXTRA_TO_OPENSIM = {
    17: "L_BigToe", 18: "L_SmallToe", 19: "L_Heel",
    20: "R_BigToe", 21: "R_SmallToe", 22: "R_Heel",
}


def get_marker_names(num_joints: int) -> list[str]:
    mapping = {**COCO17_TO_OPENSIM, **WHOLEBODY_EXTRA_TO_OPENSIM}
    return [mapping.get(i, f"j{i}") for i in range(num_joints)]


def load_csv(csv_path: str):
    """
    Load skeleton CSV.
    Returns (num_frames, num_joints, 3) ndarray in metres.
    Empty cells become NaN.
    """
    rows = []
    with open(csv_path, "r") as f:
        reader = csv.reader(f)
        header = next(reader)
        for row in reader:
            rows.append(row)

    # Determine number of joints from header
    # header = [frame_idx, j0_x, j0_y, j0_z, j1_x, ...]
    num_joints = (len(header) - 1) // 3
    num_frames = len(rows)

    data = np.full((num_frames, num_joints, 3), np.nan)
    for fi, row in enumerate(rows):
        for j in range(num_joints):
            col = 1 + j * 3
            try:
                x = row[col]
                y = row[col + 1]
                z = row[col + 2]
                if x and y and z:
                    data[fi, j, 0] = float(x)
                    data[fi, j, 1] = float(y)
                    data[fi, j, 2] = float(z)
            except (IndexError, ValueError):
                pass
    return data, num_joints, num_frames


def write_trc(data: np.ndarray, trc_path: str, fps: float,
              num_joints: int, num_frames: int) -> None:
    """
    Write OpenSim .trc from (num_frames, num_joints, 3) metres array.
    Units written: mm.
    """
    marker_names = get_marker_names(num_joints)
    mm = 1000.0

    os.makedirs(os.path.dirname(os.path.abspath(trc_path)), exist_ok=True)

    with open(trc_path, "w") as f:
        # Line 1
        f.write(f"PathFileType\t4\t(X/Y/Z)\t{os.path.basename(trc_path)}\n")
        # Line 2 – labels
        f.write(
            "DataRate\tCameraRate\tNumFrames\tNumMarkers\tUnits\t"
            "OrigDataRate\tOrigDataStartFrame\tOrigNumFrames\n"
        )
        # Line 3 – values
        f.write(
            f"{fps:.2f}\t{fps:.2f}\t{num_frames}\t{num_joints}\t"
            f"mm\t{fps:.2f}\t1\t{num_frames}\n"
        )
        # Line 4 – marker names (name repeated, two blanks follow each)
        col3 = "\t".join(f"{n}\t\t" for n in marker_names)
        f.write(f"Frame#\tTime\t{col3}\n")
        # Line 5 – X/Y/Z indices
        xyz = "\t".join(f"X{i+1}\tY{i+1}\tZ{i+1}" for i in range(num_joints))
        f.write(f"\t\t{xyz}\n")
        # Blank separator
        f.write("\n")

        # Data
        for fi in range(num_frames):
            t   = fi / fps
            row = [str(fi + 1), f"{t:.4f}"]
            for j in range(num_joints):
                pt = data[fi, j]
                if np.isnan(pt[0]):
                    row.extend(["", "", ""])
                else:
                    row.extend([
                        f"{pt[0]*mm:.4f}",
                        f"{pt[1]*mm:.4f}",
                        f"{pt[2]*mm:.4f}",
                    ])
            f.write("\t".join(row) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Convert skeleton CSV to OpenSim TRC")
    parser.add_argument("--csv", default=OUTPUT_CSV, help="Path to skeleton CSV")
    parser.add_argument("--fps", type=float, default=FPS_ANALYSIS, help="Frame rate (default from config)")
    parser.add_argument("--out", default=None, help="Output TRC path (default: same dir, same name, .trc)")
    args = parser.parse_args()

    csv_path = args.csv
    if not os.path.exists(csv_path):
        print(ERROR + f"CSV not found: {csv_path}")
        sys.exit(1)

    # trc_path = args.out if args.out else csv_path.replace(".csv", ".trc")
    # trc_path = OUTPUT_TRC

    print(INFO + f"Loading CSV:  {csv_path}")
    data, num_joints, num_frames = load_csv(csv_path)
    print(INFO + f"  {num_frames} frames × {num_joints} joints")

    print(INFO + f"Writing TRC: {OUTPUT_TRC}")
    write_trc(data, OUTPUT_TRC, fps=args.fps,
              num_joints=num_joints, num_frames=num_frames)

    print(SUCCESS + "Done.")
    print()
    print("Next steps (opencap-processing):")
    print("  1. Place the .trc file in your OpenCap session folder:")
    print("       MarkerData/<trial_name>.trc")
    print("  2. Run opencap-processing/example.py (or utilsKinematics.kinematics())")
    print("     pointing data_folder to that session folder.")
    print("  3. OpenSim IK will consume the marker names automatically if they match")
    print("     the LaiUhlrich2022 model markers (Nose, L_Shoulder, R_Hip, L_Ankle…).")


if __name__ == "__main__":
    main()

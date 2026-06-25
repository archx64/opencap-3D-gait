"""
opencap_run.py  –  Run opencap-processing IK on local TRC files
================================================================
Supports two paths, togglable via AUGMENTATION_MODE:

  "direct"  – Write RTMW-x keypoints straight to TRC and run IK.
              Fast, no extra dependencies, good for gait event/stride params.

  "lstm"    – Feed RTMW-x keypoints into the opencap-core LSTM augmenter first.
              Produces 35 dense anatomical markers → better pelvis/lumbar IK.
              Requires: opencap-core cloned + TensorFlow installed.
              Best for publication-quality joint angles (hip flexion, pelvic tilt).

Usage:
    python opencap_run.py                             # uses paths from session.yaml
    python opencap_run.py --mode direct               # override mode
    python opencap_run.py --mode lstm                 # override mode
    python opencap_run.py --trc path/to/file.trc      # override TRC path
    python opencap_run.py --model LaiUhlrich2022      # override OpenSim model

Requirements (both modes):
    conda install -c opensim-org opensim=4.4=py39np120
    pip install -r <opencap-processing>/requirements.txt

Additional requirements for lstm mode:
    pip install tensorflow  (or tensorflow-gpu)
    git clone https://github.com/opencap-org/opencap-core ~/Dev/opencap-core

Anthropometrics (needed for lstm mode) come from config/session.yaml.
Add these fields if not already present:
    subject_height_m: 1.70   # metres
    subject_mass_kg:  70.0   # kilograms
"""

from __future__ import annotations

import os, sys, shutil, argparse
import numpy as np

# ─────────────────────────────────────────────────────────────────────────────
#  Configuration — adjust these paths to match your local setup
# ─────────────────────────────────────────────────────────────────────────────
OPENCAP_CORE_DIR       = os.path.expanduser("~/Dev/opencap-core")
OPENCAP_PROCESSING_DIR = os.path.expanduser("~/Dev/opencap-processing")

# Default augmentation mode: "direct" or "lstm"
AUGMENTATION_MODE = "lstm"

# OpenSim model name (folder inside opencap-processing/Models/)
OPENSIM_MODEL = "LaiUhlrich2022"

# LSTM model version — must match what's in opencap-core/MarkerAugmenter/LSTM/
AUGMENTER_MODEL_VERSION = "v0.3"

# Butterworth low-pass cutoff for joint angle output (Hz)
LOWPASS_HZ = 6.0
# ─────────────────────────────────────────────────────────────────────────────

from src.utils_floor_align import (
    OUTPUT_CSV, 
    INFO, SUCCESS, ERROR, WARNING,
    # FPS_ANALYSIS,
)

# ── Load anthropometrics from session.yaml (needed for LSTM normalisation) ───
import yaml
_SESSION_YAML = os.environ.get('YAML_FILE', os.path.join("config", "session.yaml"))
with open(_SESSION_YAML) as _f:
    _cfg = yaml.safe_load(_f)

SUBJECT_HEIGHT_M = float(_cfg.get("subject_height_m", 1.70))
SUBJECT_MASS_KG  = float(_cfg.get("subject_mass_kg",  70.0))


# ─────────────────────────────────────────────────────────────────────────────
#  RTMW-x index → OpenCap / OpenPose marker name mapping
#  These are the names the LSTM augmenter reads from the TRC file.
#  Reference: opencap-core/utils.py  getOpenPoseMarkers_lowerExtremity2()
#                                    getMarkers_upperExtremity_noPelvis2()
# ─────────────────────────────────────────────────────────────────────────────
# COCO-17 body (indices 0–16)
COCO17_TO_OPENCAP = {
    0:  "Nose",
    1:  "LEye",
    2:  "REye",
    3:  "LEar",
    4:  "REar",
    5:  "LShoulder",
    6:  "RShoulder",
    7:  "LElbow",
    8:  "RElbow",
    9:  "LWrist",
    10: "RWrist",
    11: "LHip",
    12: "RHip",
    13: "LKnee",
    14: "RKnee",
    15: "LAnkle",
    16: "RAnkle",
}
# WholeBody foot extras (indices 17–22)
WHOLEBODY_FOOT_TO_OPENCAP = {
    17: "LBigToe",
    18: "LSmallToe",
    19: "LHeel",
    20: "RBigToe",
    21: "RSmallToe",
    22: "RHeel",
}
# Synthesised Neck = midpoint of shoulders — needed by LSTM (not in COCO)
# Handled separately in trc_with_neck().

# LSTM lower-body feature markers (v0.3) in order:
LSTM_LOWER_FEATURES = [
    "Neck", "RShoulder", "LShoulder", "RHip", "LHip",
    "RKnee", "LKnee", "RAnkle", "LAnkle",
    "RHeel", "LHeel", "RSmallToe", "LSmallToe", "RBigToe", "LBigToe",
]
# LSTM upper-body feature markers (v0.3) in order:
LSTM_UPPER_FEATURES = [
    "Neck", "RShoulder", "LShoulder", "RElbow", "LElbow", "RWrist", "LWrist",
]


# ─────────────────────────────────────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _add_paths():
    """Prepend both opencap repos to sys.path."""
    # Insert in reverse order so OPENCAP_CORE_DIR ends up at position 0,
    # preventing opencap-processing/utils.py (which imports opensim) from
    # shadowing opencap-core/utils.py during utilsAugmenter import.
    for p in [OPENCAP_PROCESSING_DIR, OPENCAP_CORE_DIR]:
        if p not in sys.path:
            sys.path.insert(0, p)


def _check_repos():
    missing = []
    if not os.path.isdir(OPENCAP_PROCESSING_DIR):
        missing.append(f"opencap-processing not found at: {OPENCAP_PROCESSING_DIR}")
    if not os.path.isdir(OPENCAP_CORE_DIR):
        missing.append(f"opencap-core not found at: {OPENCAP_CORE_DIR}")
    if missing:
        for m in missing:
            print(ERROR + m)
        sys.exit(1)


def setup_session_folder(trc_path: str) -> tuple[str, str]:
    """
    Create the MarkerData/ layout and return (session_dir, trial_name).
    The session dir sits next to the TRC file.
    """
    trial_name  = os.path.splitext(os.path.basename(trc_path))[0]
    session_dir = os.path.join(os.path.dirname(os.path.abspath(trc_path)),
                               "opencap_session")
    marker_dir  = os.path.join(session_dir, "MarkerData")
    os.makedirs(marker_dir, exist_ok=True)

    dest = os.path.join(marker_dir, f"{trial_name}.trc")
    if os.path.abspath(trc_path) != os.path.abspath(dest):
        shutil.copy2(trc_path, dest)
        print(INFO + f"Copied TRC → {dest}")
    return session_dir, trial_name


def _trc_marker_names(trc_path: str) -> list[str]:
    """Parse marker names from TRC header line 4 (Frame#  Time  Name  ...)."""
    with open(trc_path) as f:
        for i, line in enumerate(f):
            if i == 3:   # 0-indexed: line 4
                parts = line.strip().split("\t")
                # parts[0]='Frame#', parts[1]='Time', then name \t \t name \t \t ...
                names = [p for p in parts[2:] if p.strip() != ""]
                return names
    return []


def _trc_to_dict(trc_path: str) -> dict[str, np.ndarray]:
    """
    Parse a TRC file into {marker_name: (n_frames, 3) array, units=mm}.
    Handles blank cells (missing data → NaN).
    """
    names = _trc_marker_names(trc_path)
    n = len(names)

    rows = []
    with open(trc_path) as f:
        for i, line in enumerate(f):
            if i < 6:   # skip 5-line header + blank line
                continue
            parts = line.strip().split("\t")
            if len(parts) < 2 + n * 3:
                continue
            row = []
            for k in range(n):
                col = 2 + k * 3
                try:
                    x = float(parts[col])     if parts[col]     else np.nan
                    y = float(parts[col + 1]) if parts[col + 1] else np.nan
                    z = float(parts[col + 2]) if parts[col + 2] else np.nan
                except (ValueError, IndexError):
                    x = y = z = np.nan
                row.extend([x, y, z])
            rows.append(row)

    arr = np.array(rows)  # (n_frames, n*3)
    result = {}
    for k, name in enumerate(names):
        result[name] = arr[:, k * 3: k * 3 + 3]
    return result


def _write_trc_from_dict(marker_dict: dict[str, np.ndarray],
                          trc_path: str, fps: float) -> None:
    """
    Write a TRC file from {name: (n_frames, 3)} dict (units = mm).
    """
    names     = list(marker_dict.keys())
    n_markers = len(names)
    n_frames  = next(iter(marker_dict.values())).shape[0]

    os.makedirs(os.path.dirname(os.path.abspath(trc_path)), exist_ok=True)
    with open(trc_path, "w") as f:
        f.write(f"PathFileType\t4\t(X/Y/Z)\t{os.path.basename(trc_path)}\n")
        f.write("DataRate\tCameraRate\tNumFrames\tNumMarkers\tUnits\t"
                "OrigDataRate\tOrigDataStartFrame\tOrigNumFrames\n")
        f.write(f"{fps:.2f}\t{fps:.2f}\t{n_frames}\t{n_markers}\t"
                f"mm\t{fps:.2f}\t1\t{n_frames}\n")
        col3 = "\t".join(f"{n}\t\t" for n in names)
        f.write(f"Frame#\tTime\t{col3}\n")
        xyz  = "\t".join(f"X{i+1}\tY{i+1}\tZ{i+1}" for i in range(n_markers))
        f.write(f"\t\t{xyz}\n")
        f.write("\n")
        for fi in range(n_frames):
            t   = fi / fps
            row = [str(fi + 1), f"{t:.4f}"]
            for name in names:
                pt = marker_dict[name][fi]
                if np.isnan(pt[0]):
                    row.extend(["", "", ""])
                else:
                    row.extend([f"{pt[0]:.4f}", f"{pt[1]:.4f}", f"{pt[2]:.4f}"])
            f.write("\t".join(row) + "\n")


# ─────────────────────────────────────────────────────────────────────────────
#  Step A: Prepare a TRC that the LSTM can read
#  (adds synthesised "Neck" marker = midpoint of LShoulder / RShoulder)
# ─────────────────────────────────────────────────────────────────────────────

def build_lstm_input_trc(src_trc: str, dst_trc: str) -> None:
    """
    Read the raw RTMW-x TRC, add synthesised Neck and midHip markers, and write
    a new TRC containing the feature + reference markers expected by the LSTM.
    Missing markers are left as NaN (the LSTM handles them via interpolation).
    """
    data = _trc_to_dict(src_trc)
    n_frames = next(iter(data.values())).shape[0]

    # Synthesise Neck = midpoint of LShoulder and RShoulder
    ls = data.get("LShoulder", np.full((n_frames, 3), np.nan))
    rs = data.get("RShoulder", np.full((n_frames, 3), np.nan))
    data["Neck"] = np.where(np.isnan(ls) | np.isnan(rs), np.nan, (ls + rs) / 2.0)

    # Synthesise midHip = midpoint of LHip and RHip (required as reference marker)
    lh = data.get("LHip", np.full((n_frames, 3), np.nan))
    rh = data.get("RHip", np.full((n_frames, 3), np.nan))
    data["midHip"] = np.where(np.isnan(lh) | np.isnan(rh), np.nan, (lh + rh) / 2.0)

    # Collect all unique feature markers needed by the LSTM (+ reference marker)
    all_features = list(dict.fromkeys(["midHip"] + LSTM_LOWER_FEATURES + LSTM_UPPER_FEATURES))
    out = {}
    for name in all_features:
        if name in data:
            out[name] = data[name]
        else:
            print(WARNING + f"  LSTM input: marker '{name}' not found in TRC — filling NaN")
            out[name] = np.full((n_frames, 3), np.nan)

    fps = _read_fps(src_trc)
    _write_trc_from_dict(out, dst_trc, fps)
    print(INFO + f"LSTM input TRC written ({len(all_features)} markers): {dst_trc}")


def _read_fps(trc_path: str) -> float:
    with open(trc_path) as f:
        for i, line in enumerate(f):
            if i == 2:
                return float(line.strip().split("\t")[0])
    return 25.0


# ─────────────────────────────────────────────────────────────────────────────
#  Step B: Run the LSTM augmenter from opencap-core
# ─────────────────────────────────────────────────────────────────────────────

def run_lstm_augmenter(input_trc: str, output_trc: str) -> str:
    """
    Call opencap-core's augmentTRC() to produce 35 dense anatomical markers.
    Returns path to the augmented TRC.
    """
    _add_paths()
    # Patch getToken BEFORE importing utilsAugmenter: opencap-core/utils.py
    # calls getToken() at module level, so the patch must be in place first.
    # Setting os.environ["API_TOKEN"] here ensures opencap-processing's
    # utilsAuthentication.get_token() (also called at import time) skips login.
    import utilsAuth
    _project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    _orig_get_token = utilsAuth.getToken
    def _get_token_and_save(**_):
        token = _orig_get_token(saveEnvPath=_project_root)
        os.environ["API_TOKEN"] = token
        return token
    utilsAuth.getToken = _get_token_and_save

    try:
        from utilsAugmenter import augmentTRC   # type: ignore
    except ImportError as e:
        print(ERROR + f"Could not import utilsAugmenter from opencap-core: {e}")
        print(ERROR + f"  Expected at: {OPENCAP_CORE_DIR}")
        sys.exit(1)

    augmenter_dir = os.path.join(OPENCAP_CORE_DIR, "MarkerAugmenter")
    if not os.path.isdir(augmenter_dir):
        print(ERROR + f"MarkerAugmenter directory not found: {augmenter_dir}")
        sys.exit(1)

    print(INFO + f"Running LSTM augmenter (model {AUGMENTER_MODEL_VERSION})...")
    print(INFO + f"  Subject height: {SUBJECT_HEIGHT_M:.2f} m, "
                 f"mass: {SUBJECT_MASS_KG:.1f} kg")

    os.makedirs(os.path.dirname(os.path.abspath(output_trc)), exist_ok=True)

    augmentTRC(
        pathInputTRCFile  = input_trc,
        subject_mass      = SUBJECT_MASS_KG,
        subject_height    = SUBJECT_HEIGHT_M,
        pathOutputTRCFile = output_trc,
        augmenterDir      = augmenter_dir,
        augmenterModelName= "LSTM",
        augmenter_model   = AUGMENTER_MODEL_VERSION,
        offset            = True,
    )
    print(SUCCESS + f"Augmented TRC written: {output_trc}")
    return output_trc


# ─────────────────────────────────────────────────────────────────────────────
#  Step C: Run opencap-processing IK
# ─────────────────────────────────────────────────────────────────────────────

def _prepare_model_with_markers(model_src: str, markerset_xml: str, model_dst: str) -> None:
    """
    Copy base model to model_dst and inject the MarkerSet from markerset_xml.
    The base LaiUhlrich2022.osim has an empty MarkerSet; this fills it with
    the augmenter marker positions so IK has anatomical landmarks to track.
    """
    import xml.etree.ElementTree as ET

    ET.register_namespace('', '')
    model_tree = ET.parse(model_src)
    model_root = model_tree.getroot()

    marker_tree = ET.parse(markerset_xml)
    marker_root = marker_tree.getroot()

    # Pull the <objects> block out of the markerset XML
    new_objects = marker_root.find('.//MarkerSet/objects')
    if new_objects is None:
        raise RuntimeError(f"No <objects> found in {markerset_xml}")

    # Locate and populate the empty <MarkerSet> inside the model
    filled = False
    for ms in model_root.iter('MarkerSet'):
        ms.clear()
        ms.set('name', 'markerset')
        ms.append(new_objects)
        filled = True
        break

    if not filled:
        raise RuntimeError(f"No <MarkerSet> found in {model_src}")

    os.makedirs(os.path.dirname(model_dst), exist_ok=True)
    model_tree.write(model_dst, xml_declaration=True, encoding='UTF-8')
    print(INFO + f"Model with markers written → {model_dst}")


def run_kinematics(session_dir: str, trial_name: str,
                   model_name: str, trc_for_ik: str) -> None:
    """
    Run OpenSim IK on the augmented TRC, then read results with utilsKinematics.
    """
    _add_paths()

    # Step 1: import runIKTool while opencap-core's utils is at front.
    # utilsOpenSim.py does `from utils import storage2numpy` at module level;
    # opencap-processing/utils.py doesn't define storage2numpy, so core must win.
    if OPENCAP_CORE_DIR in sys.path:
        sys.path.remove(OPENCAP_CORE_DIR)
    sys.path.insert(0, OPENCAP_CORE_DIR)
    for _mod in ('utils', 'utilsAPI', 'utilsOpenSim'):
        sys.modules.pop(_mod, None)
    try:
        from utilsOpenSim import runIKTool  # type: ignore
    except ImportError as e:
        print(ERROR + f"Could not import runIKTool from opencap-core: {e}")
        print(ERROR + f"  Expected at: {OPENCAP_CORE_DIR}")
        sys.exit(1)

    # Step 2: swap to opencap-processing for utilsKinematics.
    # utilsOpenSim is already cached so clearing 'utils' is safe.
    if OPENCAP_PROCESSING_DIR in sys.path:
        sys.path.remove(OPENCAP_PROCESSING_DIR)
    sys.path.insert(0, OPENCAP_PROCESSING_DIR)
    for _mod in ('utils', 'utilsAPI'):
        sys.modules.pop(_mod, None)
    try:
        import utilsKinematics   # type: ignore
    except ImportError as e:
        print(ERROR + f"Could not import utilsKinematics from opencap-processing: {e}")
        print(ERROR + f"  Expected at: {OPENCAP_PROCESSING_DIR}")
        sys.exit(1)

    # ── Model with markers ────────────────────────────────────────────────────
    model_dir = os.path.join(session_dir, "OpenSimData", "Model")
    os.makedirs(model_dir, exist_ok=True)
    model_src = os.path.join(OPENCAP_CORE_DIR,
                             "opensimPipeline", "Models", f"{model_name}.osim")
    markerset_xml = os.path.join(OPENCAP_CORE_DIR,
                                 "opensimPipeline", "Models",
                                 f"{model_name}_markers_augmenter.xml")
    model_dst = os.path.join(model_dir, f"{model_name}.osim")
    # Always rebuild so marker injection is not skipped on re-runs
    _prepare_model_with_markers(model_src, markerset_xml, model_dst)

    # ── Run IK ────────────────────────────────────────────────────────────────
    ik_setup = os.path.join(OPENCAP_CORE_DIR,
                            "opensimPipeline", "IK", "Setup_IK.xml")
    kin_dir = os.path.join(session_dir, "OpenSimData", "Kinematics")
    os.makedirs(kin_dir, exist_ok=True)

    print(INFO + f"Running IK: trial='{trial_name}' model='{model_name}'")
    runIKTool(ik_setup, model_dst, trc_for_ik, kin_dir, IKFileName=trial_name)

    # ── Read results ──────────────────────────────────────────────────────────
    print(INFO + f"  Session folder: {session_dir}")

    kin = utilsKinematics.kinematics(
        session_dir,
        trial_name,
        modelName=model_name,
        lowpass_cutoff_frequency_for_coordinate_values=LOWPASS_HZ,
    )

    values = kin.get_coordinate_values(in_degrees=True)
    speeds = kin.get_coordinate_speeds(in_degrees=True,
                                       lowpass_cutoff_frequency=LOWPASS_HZ)
    accels = kin.get_coordinate_accelerations(in_degrees=True,
                                              lowpass_cutoff_frequency=LOWPASS_HZ)

    out_dir = os.path.join(session_dir, "OpenSimData", "Kinematics")
    os.makedirs(out_dir, exist_ok=True)
    values.to_csv(os.path.join(out_dir, f"{trial_name}_angles.csv"),  float_format="%.4f")
    speeds.to_csv(os.path.join(out_dir, f"{trial_name}_speeds.csv"),  float_format="%.4f")
    accels.to_csv(os.path.join(out_dir, f"{trial_name}_accels.csv"),  float_format="%.4f")

    print(SUCCESS + f"IK complete. Results in:\n  {out_dir}")

    # ── Summary of key gait joints ──
    gait_joints = [
        "pelvis_tilt", "pelvis_list", "pelvis_rotation",
        "hip_flexion_r",  "hip_flexion_l",
        "knee_angle_r",   "knee_angle_l",
        "ankle_angle_r",  "ankle_angle_l",
    ]
    print(INFO + "\n── Joint angle summary (degrees) ──")
    for jname in gait_joints:
        if jname in values.columns:
            col = values[jname]
            print(f"  {jname:25s}  mean={col.mean():+6.1f}°  "
                  f"min={col.min():+6.1f}°  max={col.max():+6.1f}°  "
                  f"ROM={col.max()-col.min():.1f}°")
    print(INFO + "──────────────────────────────────────")


# ─────────────────────────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    global SUBJECT_HEIGHT_M, SUBJECT_MASS_KG
    parser = argparse.ArgumentParser(
        description="Run opencap IK on local TRC — direct or LSTM-augmented"
    )
    parser.add_argument(
        "--trc", default=OUTPUT_CSV.replace(".csv", ".trc"),
        help="Path to the raw RTMW-x .trc file from pose_estimation.py",
    )
    parser.add_argument(
        "--mode", default=AUGMENTATION_MODE, choices=["direct", "lstm"],
        help="'direct' = raw keypoints → IK.  'lstm' = LSTM augment → IK.",
    )
    parser.add_argument(
        "--model", default=OPENSIM_MODEL,
        help=f"OpenSim model name (default: {OPENSIM_MODEL})",
    )
    parser.add_argument(
        "--height", type=float, default=SUBJECT_HEIGHT_M,
        help=f"Subject height in metres (default: {SUBJECT_HEIGHT_M}). Used by lstm mode.",
    )
    parser.add_argument(
        "--mass", type=float, default=SUBJECT_MASS_KG,
        help=f"Subject mass in kg (default: {SUBJECT_MASS_KG}). Used by lstm mode.",
    )
    args = parser.parse_args()

    # Allow CLI overrides of anthropometrics
    SUBJECT_HEIGHT_M = args.height
    SUBJECT_MASS_KG  = args.mass

    if not os.path.exists(args.trc):
        print(ERROR + f"TRC file not found: {args.trc}")
        print(ERROR + "Run pose_estimation.py first, or csv_to_trc.py on an existing CSV.")
        sys.exit(1)

    _check_repos()

    session_dir, trial_name = setup_session_folder(args.trc)

    print(INFO + f"\n{'='*55}")
    print(INFO + f"  Mode  : {args.mode.upper()}")
    print(INFO + f"  TRC   : {args.trc}")
    print(INFO + f"  Model : {args.model}")
    if args.mode == "lstm":
        print(INFO + f"  Height: {SUBJECT_HEIGHT_M:.2f} m  "
                     f"Mass: {SUBJECT_MASS_KG:.1f} kg")
    print(INFO + f"{'='*55}\n")

    if args.mode == "direct":
        # ── Path A: raw RTMW-x keypoints straight to IK ───────────────────
        print(INFO + "Path A: direct keypoints → OpenSim IK")
        run_kinematics(session_dir, trial_name, args.model, args.trc)

    else:
        # ── Path B: RTMW-x → LSTM augmenter → augmented TRC → IK ─────────
        print(INFO + "Path B: RTMW-x keypoints → LSTM augmenter → OpenSim IK")

        # 1. Build a TRC that only contains the LSTM feature markers
        lstm_input_trc = os.path.join(
            session_dir, "MarkerData", f"{trial_name}_lstm_input.trc"
        )
        build_lstm_input_trc(args.trc, lstm_input_trc)

        # 2. Run the LSTM — produces augmented TRC with 35+ anatomical markers
        augmented_trc = os.path.join(
            session_dir, "MarkerData", f"{trial_name}_augmented.trc"
        )
        run_lstm_augmenter(lstm_input_trc, augmented_trc)

        # 3. Run IK on the augmented markers
        #    Rename to trial_name.trc so utilsKinematics finds it
        run_kinematics(session_dir, trial_name, args.model, augmented_trc)

    print(SUCCESS + "\nDone.")
    print(INFO + f"Session folder: {session_dir}")


if __name__ == "__main__":
    main()

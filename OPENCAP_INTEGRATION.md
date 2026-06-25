# OpenCap Integration Guide
## Your multi-cam pipeline → opencap-processing → OpenSim joint angles

---

## Full pipeline architecture

```
CCTV Videos (3 cams)
       │
       ▼
[calibrate_multiview.py]
       │  multicam_calibration_3_A0.npz
       ▼
[pose_estimation.py]   ←  rtmlib RTMW-x (133 kpts, ONNX)
       │  skeleton.csv   (metres, Y-up, 133 joints)
       │  skeleton.trc   (mm, Y-up, 133 joints, named)
       │
       ├──── Path A: DIRECT ──────────────────────────────────┐
       │     opencap_run.py --mode direct                     │
       │     Raw RTMW-x keypoints → IK directly               │
       │     Fast. Good for stride/step/gait event params.    │
       │                                                      ▼
       │                                             joint_angles.csv
       │                                             joint_speeds.csv
       │                                             joint_accels.csv
       │
       └──── Path B: LSTM ─────────────────────────────────────┐
             opencap_run.py --mode lstm                        │
                                                               │
             1. build_lstm_input_trc()                         │
                Extract 15+7 feature keypoints                 │
                Add synthetic Neck marker (midpoint of         │
                LShoulder/RShoulder)                           │
                                                               │
             2. opencap-core augmentTRC()  [TensorFlow LSTM]   │
                Input:  22 sparse RTMW-x keypoints             │
                Output: 43 dense anatomical markers            │
                        (35 body + 8 arm)                      │
                                                               │
             3. utilsKinematics.kinematics()                   │
                LaiUhlrich2022 OpenSim model + IK              │
                                                               ▼
                                             joint_angles.csv  (better pelvis/lumbar)
                                             joint_speeds.csv
                                             joint_accels.csv
```

---

## What the LSTM does (and why it matters)

The LSTM in `opencap-core/MarkerAugmenter/LSTM/` is a bidirectional recurrent
network trained on a large motion capture dataset. It takes 15 sparse keypoints
(the ones common pose estimators produce) and outputs 43 dense anatomical
markers — including virtual markers on the pelvis, thighs, and shanks that have
no direct video observable.

**Why this matters for your research:** the biggest kinematic errors without the
LSTM are in pelvis tilt, hip flexion/adduction, and lumbar flexion — exactly
the joints that differ between dementia/MCI and healthy gait. The paper reports
improvements of **4.9–32.6°** for these joints when using the augmented markers
vs. raw keypoints.

**Your advantage over standard OpenCap:** RTMW-x gives you heel and toe markers
(j17–22) that OpenCap's default COCO pose estimators do not produce. These feed
directly into the LSTM as `LHeel`, `RHeel`, `LBigToe`, `RBigToe`, etc. and
give the LSTM more foot geometry to work with than it normally receives.

---

## LSTM feature marker mapping from your RTMW-x output

The LSTM reads these 22 named markers from the TRC:

| LSTM name    | RTMW-x index | How obtained                        |
|--------------|-------------|--------------------------------------|
| Neck         | synthetic   | midpoint of j5 (LShoulder) + j6 (RShoulder) |
| RShoulder    | j6          | direct                               |
| LShoulder    | j5          | direct                               |
| RHip         | j12         | direct                               |
| LHip         | j11         | direct                               |
| RKnee        | j14         | direct                               |
| LKnee        | j13         | direct                               |
| RAnkle       | j16         | direct                               |
| LAnkle       | j15         | direct                               |
| RHeel        | j22         | direct ← RTMW-x advantage            |
| LHeel        | j19         | direct ← RTMW-x advantage            |
| RSmallToe    | j21         | direct ← RTMW-x advantage            |
| LSmallToe    | j18         | direct ← RTMW-x advantage            |
| RBigToe      | j20         | direct ← RTMW-x advantage            | 
| LBigToe      | j17         | direct ← RTMW-x advantage            |
| RElbow       | j8          | direct                               |
| LElbow       | j7          | direct                               |
| RWrist       | j10         | direct                               |
| LWrist       | j9          | direct                               |

---

## Usage

### Quick start

```bash
# 1. Add height/mass to config/session.yaml (see session_yaml_addition.yaml)

# 2. Run inference (produces CSV + TRC automatically)
python pose_estimation.py

# 3a. Direct path — fast, good for stride parameters
python opencap_run.py --mode direct

# 3b. LSTM path — better joint angles, needs TensorFlow + opencap-core
python opencap_run.py --mode lstm --height 1.72 --mass 65.0
```

### Convert an existing CSV first

```bash
python csv_to_trc.py --csv output/skeleton/01-04_p1_r1.csv
python opencap_run.py --trc output/skeleton/01-04_p1_r1.trc --mode lstm
```

### Output structure

```
output/skeleton/
    opencap_session/
        MarkerData/
            <trial>.trc                ← copy of your raw TRC
            <trial>_lstm_input.trc     ← (lstm mode) 22 feature markers
            <trial>_augmented.trc      ← (lstm mode) 43 augmented markers
        OpenSimData/
            Kinematics/
                <trial>_angles.csv     ← joint angles (degrees)
                <trial>_speeds.csv     ← joint angular velocities
                <trial>_accels.csv     ← joint angular accelerations
            Model/
                <trial>_scaled.osim    ← subject-scaled OpenSim model
```

---

## Setup instructions

### opencap-processing (required for both paths)
```bash
git clone https://github.com/opencap-org/opencap-processing ~/Dev/opencap-processing
conda install -c opensim-org opensim=4.4=py39np120
cd ~/Dev/opencap-processing && pip install -r requirements.txt
```

### opencap-core (required for lstm path only)
```bash
git clone https://github.com/opencap-org/opencap-core ~/Dev/opencap-core
pip install tensorflow  # or tensorflow-gpu for GPU acceleration
cd ~/Dev/opencap-core && pip install -r requirements.txt
```

### rtmlib (replaces MMPoseInferencer in pose_estimation.py)
```bash
pip install rtmlib onnxruntime-gpu
# Download ONNX weights to /home/aicenter/Dev/lib/mmpose_weights/:
#   rtmdet_nano...onnx   (wholebody detector)
#   rtmw-x_simcc...onnx  (wholebody pose)
# from https://github.com/Tau-J/rtmlib#model-zoo
```

---

## Choosing between direct and lstm

| Criterion                     | direct              | lstm                        |
|-------------------------------|---------------------|-----------------------------|
| Speed                         | Fast                | +2-5 s per trial (TF)       |
| Pelvis tilt / lumbar flexion  | ±10–30° error       | ±3–6° error                 |
| Hip flexion                   | ±5–15° error        | ±2–5° error                 |
| Knee / ankle angles           | Good                | Slightly better             |
| Stride / step length          | Good                | Good                        |
| Gait velocity                 | Good                | Good                        |
| Extra dependencies            | None                | TensorFlow, opencap-core    |
| Best for                      | Rapid iteration     | Final / publication results |

For dementia/MCI detection research, the recommendation is to use **lstm** for
your final dataset and classifier training, since pelvic tilt and hip flexion
patterns are clinically meaningful features. Use **direct** during development
and debugging cycles to save time.

---

## Known limitations

1. **Model scaling requires a neutral pose trial.** For accurate IK, run one
   standing-still trial per subject and pass it to opencap-processing as the
   scaling trial. Without subject-specific scaling the model uses generic
   anthropometry, which adds a systematic bias to absolute joint angles (but
   less to relative/temporal gait metrics).

2. **LSTM was trained on walking/running/athletic movements.** Slow shuffling
   gait (common in MCI/dementia subjects) may be near the edge of its training
   distribution. Monitor LSTM output quality by comparing augmented marker
   positions against your raw keypoints visually.

3. **Patient data stays local.** Both paths run entirely offline — no data
   leaves your machine. The TensorFlow LSTM loads from local weights files.

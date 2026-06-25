#!/bin/zsh
set -e

export YAML_FILE="config/05-Fom.yaml"

export QT_LOGGING_RULES="*.debug=false;*.warning=false"
export TF_USE_LEGACY_KERAS=1
export LD_LIBRARY_PATH="/home/aicenter/miniconda3/envs/tensorflow/casadi/lib:$LD_LIBRARY_PATH"

# ── Read fields from session.yaml ────────────────────────────────────────────
read_yaml() {
  python -c "import yaml; cfg=yaml.safe_load(open('${YAML_FILE}')); print(cfg['$1'])"
}

DAY=$(read_yaml day)
MONTH=$(read_yaml month)
P_NO=$(read_yaml p_no)
ROUND=$(read_yaml round)
SUBJECT=$(read_yaml subject_name)
HEIGHT=$(read_yaml subject_height_m)
MASS=$(read_yaml subject_mass_kg)

# ── Derive TRC path (mirrors OUTPUT_CSV in utils_floor_align.py) ─────────────
TRC="output/skeleton_trc/${DAY}-${MONTH}_${SUBJECT}_p${P_NO}_r${ROUND}.trc"

echo ""
echo "===== run_opencap.sh ====="
echo "  Subject : $SUBJECT  (p$P_NO  r$ROUND  date $DAY-$MONTH)"
echo "  Height  : ${HEIGHT} m    Mass: ${MASS} kg"
echo "  TRC     : $TRC"
echo "=========================="
echo ""

if [ ! -f "$TRC" ]; then
  echo "ERROR: TRC file not found: $TRC"
  echo "Run pose_estimation.py first (or csv_to_trc.py to convert an existing CSV)."
  exit 1
fi

python -um src.opencap_run \
  --trc    "$TRC"    \
  --mode   lstm      \
  --height "$HEIGHT" \
  --mass   "$MASS"

echo ""
echo "Done. Results in: output/skeleton_trc/opencap_session/OpenSimData/Kinematics/"

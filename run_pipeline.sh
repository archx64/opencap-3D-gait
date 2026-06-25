#!/bin/zsh
set -e

export LD_LIBRARY_PATH="/home/aicenter/miniconda3/envs/mmpose/lib/python3.8/site-packages/torch/lib:$LD_LIBRARY_PATH"

export YAML_FILE="config/05-Fom.yaml"

export QT_LOGGING_RULES="*.debug=false;*.warning=false"


# Read fields from yaml file
read_yaml() {
  python -c "import yaml; cfg=yaml.safe_load(open('${YAML_FILE}')); print(cfg['$1'])"
}

TOTAL=$(read_yaml total_rounds)
DAY=$(read_yaml day)
MONTH=$(read_yaml month)
P_NO=$(read_yaml p_no)
SUBJECT=$(read_yaml subject_name)
HEIGHT=$(read_yaml subject_height_m)
MASS=$(read_yaml subject_mass_kg)

echo ""
echo "===== run_pipeline.sh ====="
echo "  Subject : $SUBJECT  (p$P_NO  date $DAY-$MONTH)"
echo "  Height  : ${HEIGHT} m    Mass: ${MASS} kg"
echo "  Rounds  : $TOTAL"
echo "==========================="

for r in $(seq 1 $TOTAL); do
  echo ""
  echo "===== ROUND $r / $TOTAL ====="

  # update round number in yaml file
  python -c "
import yaml
with open('${YAML_FILE}') as f:
    cfg = yaml.safe_load(f)
cfg['round'] = $r
with open('${YAML_FILE}', 'w') as f:
    yaml.dump(cfg, f)
"

  TRC="output_mahidol/trc/${DAY}-${MONTH}_${SUBJECT}_p${P_NO}_r${r}.trc"

  echo "--- [1/2] Pose estimation + triangulation ---"
  python -um src.pose_estimation

  echo "--- [2/2] OpenCap IK (lstm mode) ---"
  python -um src.opencap_run \
    --trc    "$TRC"    \
    --mode   lstm      \
    --height "$HEIGHT" \
    --mass   "$MASS"

  echo "===== ROUND $r complete ====="
done

echo ""
echo "All $TOTAL rounds done."
echo "Results in: output_mahidol/trc/opencap_session/OpenSimData/Kinematics/"

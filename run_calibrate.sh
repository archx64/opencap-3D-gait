#!/bin/zsh
set -e

export LD_LIBRARY_PATH="/home/aicenter/miniconda3/envs/mmpose/lib/python3.8/site-packages/torch/lib:$LD_LIBRARY_PATH"

export YAML_FILE="config/calibration.yaml"
export QT_LOGGING_RULES="*.debug=false;*.warning=false"

echo ""
echo "===== run_calibrate.sh ====="
echo "  Config : $YAML_FILE"
echo "==========================="
echo ""

python -um src.calibrate_multiview

echo ""
echo "Calibration done."

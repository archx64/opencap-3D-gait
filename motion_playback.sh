#!/bin/zsh
set -e

export YAML_FILE="config/05-Fom.yaml"


export QT_LOGGING_RULES="*.debug=false;*.warning=false"


# Read fields from yaml file
read_yaml() {
  python -c "import yaml; cfg=yaml.safe_load(open('${YAML_FILE}')); print(cfg['$1'])"
}
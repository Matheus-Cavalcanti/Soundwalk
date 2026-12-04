#!/usr/bin/env bash
set -euo pipefail

if [[ -z ${CONDA_PREFIX:-} ]]; then
    printf '%s\n' 'Ative o ambiente Conda do projeto antes de executar este script.' >&2
    exit 1
fi

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null && pwd -P)
python="$CONDA_PREFIX/bin/python"
conda_exe=${CONDA_EXE:-conda}

if [[ ! -x "$python" ]]; then
    printf '%s\n' 'Instalando Python 3.11 e pip no ambiente Conda ativo.'
    "$conda_exe" install --yes --prefix "$CONDA_PREFIX" 'python=3.11' pip
elif ! "$python" -m pip --version >/dev/null 2>&1; then
    printf '%s\n' 'Instalando pip no ambiente Conda ativo.'
    "$conda_exe" install --yes --prefix "$CONDA_PREFIX" pip
fi

exec "$python" -m pip install --requirement "$script_dir/requirements.txt"

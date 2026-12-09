#!/bin/sh
set -eu

case ${1-} in
    -h|--help)
        printf 'Usage: %s [path to venv]\nDefault: .venv in the repository root\n' "$0"
        exit 0
        ;;
esac
if [ "$#" -gt 1 ] || { [ "$#" -eq 1 ] && [ -z "$1" ]; }; then
    printf 'Usage: %s [path to venv]\n' "$0" >&2
    exit 2
fi
if ! command -v uv >/dev/null 2>&1; then
    printf 'Install uv and run this script again.\n' >&2
    exit 1
fi

project_dir=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
venv_dir=${1:-"$project_dir/.venv"}
case $venv_dir in
    /*) ;;
    *) venv_dir=$PWD/$venv_dir ;;
esac

if [ ! -f "$venv_dir/pyvenv.cfg" ]; then
    uv venv --python 3.12 "$venv_dir"
fi
uv pip install --python "$venv_dir/bin/python" --requirements "$project_dir/requirements.txt"
printf 'Environment ready at %s\n' "$venv_dir"

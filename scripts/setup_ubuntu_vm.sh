#!/usr/bin/env bash
# General Ubuntu (22.04 / 24.04) VM bootstrap for mr_bench.
#
# Installs system dependencies required by robotic (RAI), comotion-collision
# (C++17 / CMake / Eigen3 / FCL / libccd / Boost), and MuJoCo, creates a Python
# virtual environment, installs mr_bench editable with selected extras, and
# verifies backend imports.
#
# Usage (from repo root, or anywhere — repo root is auto-detected):
#   bash scripts/setup_ubuntu_vm.sh
#   bash scripts/setup_ubuntu_vm.sh --venv ~/venv-mrbench --extras comotion,mujoco,test
#   bash scripts/setup_ubuntu_vm.sh --no-apt        # skip apt-get / ldconfig
#   bash scripts/setup_ubuntu_vm.sh --run-tests     # also run pytest tests/test_serialization.py

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

VENV_DIR="${HOME}/venv-mrbench"
EXTRAS="comotion,mujoco,test"
SKIP_APT=0
RUN_TESTS=0
PYTHON_BIN=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --venv)
            VENV_DIR="$2"
            shift 2
            ;;
        --extras)
            EXTRAS="$2"
            shift 2
            ;;
        --python)
            PYTHON_BIN="$2"
            shift 2
            ;;
        --no-apt)
            SKIP_APT=1
            shift
            ;;
        --run-tests)
            RUN_TESTS=1
            shift
            ;;
        -h|--help)
            sed -n '2,13p' "$0"
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            exit 1
            ;;
    esac
done

echo "=== mr_bench Ubuntu VM setup ==="
echo "Repo root : ${REPO_ROOT}"
echo "Venv dir  : ${VENV_DIR}"
echo "Extras    : ${EXTRAS}"

if [[ "${SKIP_APT}" -eq 0 ]]; then
    echo ""
    echo "--- Installing system packages ---"
    sudo apt-get update
    sudo apt-get install -y \
        git tmux htop \
        build-essential cmake ninja-build pkg-config \
        libeigen3-dev libfcl-dev libccd-dev libboost-dev \
        python3-venv python3-dev \
        libgl1 libglu1-mesa liblapack3 libblas3

    # Ubuntu 24.04 ships libglut3.12 (libglut.so.3.12) while Ubuntu 22.04 ships
    # freeglut3 (libglut.so.3). robotic==0.2.2 links against libglut.so.3.
    if apt-cache show libglut3.12 >/dev/null 2>&1; then
        sudo apt-get install -y libglut3.12
    elif apt-cache show freeglut3 >/dev/null 2>&1; then
        sudo apt-get install -y freeglut3
    else
        echo "WARNING: Neither libglut3.12 nor freeglut3 found in apt cache; robotic may fail to import." >&2
    fi

    LIB_DIR="/usr/lib/x86_64-linux-gnu"
    if [[ ! -e "${LIB_DIR}/libglut.so.3" && -e "${LIB_DIR}/libglut.so.3.12" ]]; then
        echo "--- Creating Ubuntu 24.04 compatibility symlink: libglut.so.3 -> libglut.so.3.12 ---"
        sudo ln -sf "${LIB_DIR}/libglut.so.3.12" "${LIB_DIR}/libglut.so.3"
        sudo ldconfig
    fi
fi

# Pick Python >= 3.11 (pyproject.toml requires-python >= 3.11)
if [[ -z "${PYTHON_BIN}" ]]; then
    for cand in python3.12 python3.11 python3; do
        if command -v "${cand}" >/dev/null 2>&1; then
            if "${cand}" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)'; then
                PYTHON_BIN="${cand}"
                break
            fi
        fi
    done
fi

if [[ -z "${PYTHON_BIN}" ]]; then
    echo "ERROR: Python >= 3.11 is required (Ubuntu 24.04 ships 3.12; on 22.04 install python3.11/3.12 or pass --python)." >&2
    exit 1
fi

echo ""
echo "--- Creating / updating virtual environment (${PYTHON_BIN}) ---"
if [[ ! -d "${VENV_DIR}" ]]; then
    "${PYTHON_BIN}" -m venv "${VENV_DIR}"
fi

# shellcheck disable=SC1090
source "${VENV_DIR}/bin/activate"
python -m pip install --upgrade pip

echo ""
echo "--- Installing mr_bench (editable) ---"
cd "${REPO_ROOT}"
if [[ -n "${EXTRAS}" ]]; then
    pip install -e ".[${EXTRAS}]"
else
    pip install -e .
fi

echo ""
echo "--- Verifying installed backends ---"
python -c "
import robotic
print('  robotic :', robotic.__file__)
for mod in ('comotion', 'mujoco'):
    try:
        m = __import__(mod)
        ver = getattr(m, '__version__', getattr(m, '__file__', 'ok'))
        print(f'  {mod:8s}: {ver}')
    except ImportError as e:
        print(f'  {mod:8s}: not installed ({e})')
"

if [[ "${RUN_TESTS}" -eq 1 ]]; then
    echo ""
    echo "--- Running serialization smoke tests ---"
    pytest -q tests/test_serialization.py
fi

PHYS_CORES="$(lscpu 2>/dev/null | awk -F: '/Core\(s\) per socket/{c=$2} /Socket\(s\)/{s=$2} END{if (c && s) print int(c)*int(s)}')"
echo ""
echo "=== Setup complete ==="
echo "Activate with: source ${VENV_DIR}/bin/activate"
if [[ -n "${PHYS_CORES}" ]]; then
    echo "Detected physical cores: ${PHYS_CORES} (good starting point for --workers / --num_processes)"
fi
echo "Tip: calibrate concurrency on this VM with:"
echo "  python scripts/benchmark_parallel_workers.py --env rai.box_stacking --workers 1,2,4,6,8,10 --max-time 10"

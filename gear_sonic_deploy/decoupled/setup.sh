#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
runtime="$PWD"
# Keep every installer/build/cache write inside the user's deployment folder.
export XDG_CACHE_HOME="$runtime/.cache"
export PIP_CACHE_DIR="$XDG_CACHE_HOME/pip"
export TMPDIR="$runtime/.tmp"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$PIP_CACHE_DIR" "$TMPDIR"
base_python="${DECOUPLED_BASE_PYTHON:-python3}"
"$base_python" -c 'import sys; assert sys.version_info >= (3,10), "Python 3.10+ required; set DECOUPLED_BASE_PYTHON to that interpreter"'
if [[ ! -x .venv/bin/python ]]; then
    "$base_python" -m venv .venv
fi

# Follow the bundled Unitree Python SDK's CycloneDDS 0.10.x build instructions.
# Install under this runtime, leaving SONIC's native libraries untouched.
export CYCLONEDDS_HOME="$runtime/.cyclonedds"
if [[ ! -f "$CYCLONEDDS_HOME/lib/libddsc.so" ]]; then
    for program in git cmake cc; do command -v "$program" >/dev/null; done
    mkdir -p .build
    if [[ -f downloads/cyclonedds-src/CMakeLists.txt ]]; then
        cyclone_source=downloads/cyclonedds-src
    else
        cyclone_source=.build/cyclonedds
        if [[ ! -d "$cyclone_source/.git" ]]; then
            git clone --depth 1 --branch 0.10.2 https://github.com/eclipse-cyclonedds/cyclonedds.git "$cyclone_source"
        fi
    fi
    cmake -S "$cyclone_source" -B .build/cyclonedds-build \
        -DCMAKE_INSTALL_PREFIX="$CYCLONEDDS_HOME" -DCMAKE_INSTALL_LIBDIR=lib \
        -DBUILD_EXAMPLES=OFF -DBUILD_TESTING=OFF
    cmake --build .build/cyclonedds-build --parallel 2 --target install
fi
export LD_LIBRARY_PATH="$CYCLONEDDS_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
if [[ -d downloads/wheels ]]; then
    # Robot can stay on its existing network; all ARM packages come from the PC.
    .venv/bin/python -m pip install --no-index --find-links downloads/wheels pip setuptools wheel
    .venv/bin/python -m pip install --no-index --find-links downloads/wheels --no-build-isolation -r requirements.txt
else
    .venv/bin/python -m pip install -r requirements.txt
fi
PYTHONPATH="$runtime" .venv/bin/python -m gear_sonic.scripts.run_decoupled_wbc --check
printf 'DECOUPLED_INSTALL_OK: %s\n' "$runtime"

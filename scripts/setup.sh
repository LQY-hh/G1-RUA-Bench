#!/bin/sh
# Linux. Nothing is installed system-wide.
set -eu
cd "$(dirname "$0")/.."
profile=${1:-base}
case "$profile" in
    base|all|qwen|internvl|smolvlm) ;;
    *) echo 'Usage: scripts/setup.sh [base|qwen|internvl|smolvlm|all]' >&2; exit 2 ;;
esac
export DO_NOT_TRACK=1 HF_HUB_DISABLE_TELEMETRY=1 PIP_DISABLE_PIP_VERSION_CHECK=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
mkdir -p tmp .runtime/bin .runtime/fonts
if [ ! -x .runtime/bin/python3 ]; then
    # Use the same Python on every launch. No virtualenv activation required.
    if [ ! -x /usr/bin/python3 ]; then
        echo 'Provide a compatible Python at .runtime/bin/python3' >&2; exit 1
    fi
    ln -s /usr/bin/python3 .runtime/bin/python3
fi
py=.runtime/bin/python3
"$py" -BS -c 'import sys; assert (3,10)<=sys.version_info[:2]<=(3,12), "Use CPython 3.10 through 3.12"'
if [ ! -d .deps ]; then
    stage=$(mktemp -d tmp/wheels.XXXXXX)
    if [ -n "${WHEELHOUSE:-}" ]; then
        "$py" -m pip --isolated install --no-compile --no-cache-dir --only-binary=:all: \
            --no-index --find-links "$WHEELHOUSE" --target "$stage" -r requirements.lock
    else
        "$py" -m pip --isolated install --no-compile --no-cache-dir --only-binary=:all: \
            --index-url https://pypi.org/simple --target "$stage" -r requirements.txt
    fi
    mv "$stage" .deps
fi
if [ ! -f .runtime/fonts/NotoSansCJK-Regular.ttc ]; then
    font=/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc
    if [ -f "$font" ]; then
        cp "$font" .runtime/fonts/
    else
        echo 'Install fonts-noto-cjk before starting Studio. Headless tests still work.' >&2
    fi
fi
if [ -n "${ASSET_SOURCE:-}" ]; then
    "$py" -BS scripts/assets.py "$profile" --from-dir "$ASSET_SOURCE"
else
    "$py" -BS scripts/assets.py "$profile"
fi
if [ "$profile" != base ] && [ ! -x .runtime/bin/llama-mtmd-cli ]; then
    ./scripts/build-decoder.sh
fi
./run python -c 'import numpy, scipy, mujoco, onnxruntime, glfw, PIL; print("MuJoCo",mujoco.__version__,"ONNX Runtime",onnxruntime.__version__)'

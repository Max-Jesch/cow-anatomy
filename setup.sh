#!/bin/sh
# Gets everything git does not hold from the latest release.
#   ./setup.sh model    Blender file, GLB, browser viewer, images
#   ./setup.sh parts    finished parts, enough for pipeline/export_light.py
#   ./setup.sh build    aligned scans, enough for a full rebuild with build.sh
#   ./setup.sh python   only the Python environment (also done by parts and build)
set -e
cd "$(dirname "$0")"; mkdir -p tools release
URL=https://github.com/Max-Jesch/cow-anatomy/releases/latest/download
get() { for f in "$@"; do [ -f "release/$f" ] || { curl -fL --retry 3 -o "release/$f.part" "$URL/$f" && mv "release/$f.part" "release/$f"; }; done; }
python_env() {
  [ -x tools/venv/bin/python ] && return
  UV=$(command -v uv || echo tools/bin/uv); [ -x "$UV" ] || curl -LsSf https://astral.sh/uv/install.sh | UV_UNMANAGED_INSTALL="$PWD/tools/bin" sh
  UV_PYTHON_INSTALL_DIR="$PWD/tools/python" "$UV" venv --python 3.11 tools/venv; "$UV" pip install --python tools/venv/bin/python -r requirements.txt; }
case "$1" in
  model) get cow_anatomy.blend cow_anatomy.glb viewer.zip renders.zip; cp release/cow_anatomy.* model/; unzip -qo release/viewer.zip; unzip -qo release/renders.zip;;
  parts) get finished-parts.zip; unzip -qo release/finished-parts.zip; python_env;;
  build) get build-inputs.zip; unzip -qo release/build-inputs.zip; python_env;;
  python) python_env;;
  *) sed -n '2,6p' "$0"; exit 1;;
esac
echo "$1 ready"

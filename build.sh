#!/bin/sh
# Full rebuild from the registered scans. About 40 minutes on a 16-thread Intel MacBook Pro.
set -e
cd "$(dirname "$0")"; P=tools/venv/bin/python; mkdir -p out/log refs
[ "$1" = "soft" ] || {
[ "$1" = "skip-bones" ] || { $P pipeline/skeleton.py; $P pipeline/bones.py; $P pipeline/warp.py; $P pipeline/trunk.py; }
$P pipeline/muscles.py 4 14 18 --fresh > out/log/m4.txt
$P pipeline/muscles.py 2 9 1 --mesh out/m20 > out/log/m2.txt
$P pipeline/drape.py out/labels_20.npz out/m20 > out/log/drape.txt; }
rm -rf out/org; $P pipeline/organs.py 2.6 out/labels_20.npz out/org > out/log/organs.txt
$P pipeline/jejunum.py out/org 23 15.2 > out/log/jejunum.txt
$P pipeline/soft.py > out/log/soft.txt
$P pipeline/skin.py out/labels_20.npz out/m20 > out/log/skin.txt
$P pipeline/finalize.py out/m20 out/org > out/log/finalize.txt
$P pipeline/qa.py out/labels_20.npz > out/log/qa.txt 2>&1
echo done

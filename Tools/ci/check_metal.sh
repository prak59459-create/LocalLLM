#!/bin/bash
# アプリが実行中にコンパイルする GPU のシェーダ（GGUFMetalSource.swift の中の Metal のコード）を、
# iOS 用の Metal コンパイラでコンパイルして確かめる。iPad でシェーダのコンパイルが失敗すると、GPU が使えず
# CPU で計算することになる（遅い）ので、ここで先に見つける。
#
# usage: Tools/ci/check_metal.sh STD...   (例: metal3.2 metal4.0)
set -u
source=LocalLLM.swiftpm/Sources/AppModule/Core/GGUF/GGUFMetalSource.swift
work="${RUNNER_TEMP:-/tmp}/metal-check"
mkdir -p "$work"
python3 Tools/ci/metal_source.py "$source" "$work/shaders.metal" || exit 1
python3 Tools/ci/metal_source.py "$source" "$work/shaders-basic.metal" --no-matrix || exit 1

# Xcode 26 からは Metal のコンパイラが別のダウンロードになった
if ! xcrun -sdk iphoneos metal --version > /dev/null 2>&1; then
  echo "No Metal compiler in this Xcode; downloading the Metal toolchain"
  xcodebuild -downloadComponent MetalToolchain || true
fi
if ! xcrun -sdk iphoneos metal --version; then
  echo "::error::No Metal compiler"
  exit 1
fi

failed=0
for std in "$@"; do
  # shaders.metal: simdgroup の行列を使える GPU（A14 以降）の分。shaders-basic.metal: それ以外の GPU の分
  for file in shaders.metal shaders-basic.metal; do
    echo "----- $file, -std=$std -----"
    if xcrun -sdk iphoneos metal -std="$std" -c "$work/$file" -o "$work/out.air" 2> "$work/log.txt"; then
      echo "compiled"
    else
      failed=1
      echo "::error::The GPU shaders do not compile for iOS with -std=$std ($file)"
    fi
    grep -E "(error|warning):" "$work/log.txt" | sed -E "s|^$work/||" | head -80 || true
  done
done
exit $failed

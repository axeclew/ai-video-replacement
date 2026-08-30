#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
JAVA_HOME="${JAVA_HOME:-/Library/Java/JavaVirtualMachines/temurin-25.jdk/Contents/Home}"
export JAVA_HOME
export PATH="$JAVA_HOME/bin:$PATH"

OUT="$ROOT/out"
SRC="$ROOT/src/main/java"

mkdir -p "$OUT"
find "$SRC" -name "*.java" -print0 | xargs -0 javac -d "$OUT"

java -cp "$OUT" com.rishi.cursordemo.App

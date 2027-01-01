#!/bin/sh
# Builds the engine for this machine. Needs a C++17 compiler and: pip install numpy pybind11
set -e
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
EXT=$($PY -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))")
FLAGS="-O3 -std=c++17 -shared -fPIC -fvisibility=hidden -ffast-math -fno-finite-math-only ${ARCH:--march=native}"
[ "$(uname)" = Darwin ] && FLAGS="$FLAGS -undefined dynamic_lookup" || FLAGS="$FLAGS -pthread"
${CXX:-c++} $FLAGS $($PY -m pybind11 --includes) sketchwalk/bind.cpp -o "sketchwalk/_core$EXT"
echo "built, using the $($PY -c 'import sketchwalk; print(sketchwalk.kernel)') inner loops"

#!/bin/sh
# Port lmbspecialops (eccv18 branch, 2018) to TF 1.15 + CUDA 12 + Ampere (sm_86).
# Usage: patch_lmbspecialops.sh <lmbspecialops source dir> [cuda arch, default 86]
set -e
SRC=$1
ARCH=${2:-86}
# CUDA >= 11 removed cudaPointerAttributes::memoryType / isManaged (debug printer only)
sed -i 's/attr\.memoryType==cudaMemoryTypeHost/attr.type==cudaMemoryTypeHost/; s/attr\.isManaged/(attr.type==cudaMemoryTypeManaged)/' "$SRC/src/cuda_helper.h"
# TF 1.15 headers need C++14; Kepler/Pascal targets are rejected or useless on CUDA 12
sed -i 's/"-std=c++11"/"-std=c++14"/; s/CXX_STANDARD 11/CXX_STANDARD 14/' "$SRC/src/CMakeLists.txt"
sed -i 's/" ON )/" OFF )/' "$SRC/cmake/cuda_gencode_options.cmake"
echo "list( APPEND CUDA_GENCODE_STRING \"-gencode=arch=compute_${ARCH},code=sm_${ARCH}\" \"-gencode=arch=compute_${ARCH},code=compute_${ARCH}\" )" >> "$SRC/cmake/cuda_gencode_options.cmake"
# TF 1.15 StringPiece is absl::string_view (no starts_with member)
sed -i 's/data\.starts_with(\("[A-Za-z0-9]*"\))/absl::StartsWith(data, \1)/' "$SRC/src/decode_flo_op.cc" "$SRC/src/decode_pfm_op.cc" "$SRC/src/decode_ppm_op.cc"
sed -i '0,/#include "tensorflow/s//#include "absl\/strings\/match.h"\n#include "tensorflow/' "$SRC/src/decode_flo_op.cc" "$SRC/src/decode_pfm_op.cc" "$SRC/src/decode_ppm_op.cc"
# TF >= 1.8 has a built-in LeakyRelu op and gradient; lmbspecialops' own LeakyRelu (default leak 0.1)
# is shadowed and its kernels collide with the built-in ones: drop them and the duplicate gradient
# registration, and map leaky_relu to tf.nn.leaky_relu with the same leak.
sed -i 's/^leaky_relu = lmbspecialopslib.leaky_relu$/def leaky_relu(x, leak=0.1, name=None):\n    return tf.nn.leaky_relu(x, alpha=leak, name=name)/' "$SRC/python/lmbspecialops.py"
sed -i 's/^@ops.RegisterGradient("LeakyRelu")$//' "$SRC/python/lmbspecialops.py"
rm -f "$SRC/src/leakyrelu.cc" "$SRC/src/leakyrelu_cuda.cu"

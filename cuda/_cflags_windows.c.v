// Copyright (c) 2024-2026 VSL Contributors
// SPDX-License-Identifier: MIT
module cuda

// Windows build flags for the CUDA driver, runtime, cuBLAS and cuDNN.
// The folders come from environment variables read at compile time:
//   CUDA_PATH          CUDA Toolkit root, with include and lib\x64
//   CUDNN_INCLUDE_DIR  folder that holds cudnn.h
//   CUDNN_LIB_DIR      folder that holds cudnn.lib
// A line whose variable is not set is left out of the build.
#flag windows -I$env('CUDA_PATH')/include
#flag windows -L$env('CUDA_PATH')/lib/x64
#flag windows -I$env('CUDNN_INCLUDE_DIR')
#flag windows -L$env('CUDNN_LIB_DIR')
#flag windows -lcuda -lcudart -lcublas -lcudnn

// Same CUDA memcpy kind constants as the linux and darwin lines in _cfun.c.v.
#flag windows -Dcuda_memcpy_host_to_host=0 -Dcuda_memcpy_host_to_device=1 -Dcuda_memcpy_device_to_host=2 -Dcuda_memcpy_device_to_device=3 -Dcuda_memcpy_default=4

// gcc 14 and later reject a call to a function that has no prototype, so the
// `fn C.` declarations of this module need the headers.
#include <cuda.h>
#include <cublas_v2.h>
#include <cudnn.h>

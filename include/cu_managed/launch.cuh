// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#pragma once

#include <cu_managed/detail/heaputils.cuh>

#include <cuda_runtime.h>

#include <utility>

// Concise kernel launches for clang's CUDA device-linking mode.
//
// With clang, a <<<>>> launch issued from a translation unit other than the one
// that defines the kernel fails in nvlink with
//   Function '...' not declared __global__ in all source files.
// Launching through cudaLaunchKernel with the kernel's function pointer from
// the defining translation unit works, but the raw form is boilerplate:
//
//   void* args[] = {&out};
//   cudaLaunchKernel(reinterpret_cast<void*>(kernel), dim3(1), dim3(1),
//                    args, 0, nullptr);
//
// With this header the same launcher is one line:
//
//   __global__ void addKernel(int* out);
//   void launchAdd(int* out)  // must live next to the kernel definition
//   {
//     cu_managed::launchKernel(addKernel, dim3(1), dim3(1), out);
//   }
//
// The launcher has to be defined in the translation unit that defines the
// kernel: a kernel function pointer handed to another translation unit runs
// into the same nvlink limitation. nvcc does not need this workaround, but the
// helper is harmless there.
namespace cu_managed
{
  namespace detail
  {
    template <typename Kernel, typename... Args>
    __host__ inline void launch(Kernel kernel, cudaStream_t stream, dim3 grid,
                                dim3 block, Args&&... args)
    {
      if constexpr (sizeof...(Args) == 0)
      {
        CUDA_CHECKED_CALL(cudaLaunchKernel(
            reinterpret_cast<const void*>(kernel), grid, block, nullptr, 0,
            stream));
      }
      else
      {
        void* arguments[] = {static_cast<void*>(&args)...};
        CUDA_CHECKED_CALL(cudaLaunchKernel(
            reinterpret_cast<const void*>(kernel), grid, block, arguments, 0,
            stream));
      }
    }
  } // namespace detail

  /** Launch a kernel on the default CUDA stream. */
  template <typename Kernel, typename... Args>
  __host__ inline void launchKernel(Kernel kernel, dim3 grid, dim3 block,
                                    Args&&... args)
  {
    detail::launch(kernel, nullptr, grid, block, std::forward<Args>(args)...);
  }

  /** Launch a kernel on an explicit CUDA stream. */
  template <typename Kernel, typename... Args>
  __host__ inline void launchKernelOn(Kernel kernel, cudaStream_t stream,
                                      dim3 grid, dim3 block, Args&&... args)
  {
    detail::launch(kernel, stream, grid, block, std::forward<Args>(args)...);
  }
} // namespace cu_managed

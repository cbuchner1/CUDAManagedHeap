// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#pragma once

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <cuda_runtime.h>

#include <pthread.h>
#include <unistd.h>

#include <cstddef>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <system_error>

namespace cu_managed
{
  namespace detail
  {
    struct pinned_stack_context
    {
      void* host_base = nullptr;
      void* device_base = nullptr;
      std::size_t size = 0;
    };

    inline thread_local pinned_stack_context current_pinned_stack;

    struct pinned_thread_args
    {
      int (*entry)(int, char**) = nullptr;
      int argc = 0;
      char** argv = nullptr;
      void* host_stack = nullptr;
      void* device_stack = nullptr;
      std::size_t stack_size = 0;
      int device = 0;
      int result = 1;
    };

    inline std::runtime_error cuda_failure(const char* operation)
    {
      return std::runtime_error(std::string(operation) + ": " +
                                cudaGetErrorString(cudaGetLastError()));
    }

    inline void* pinned_thread_entry(void* opaque)
    {
      auto* args = static_cast<pinned_thread_args*>(opaque);
      if(cudaSetDevice(args->device) != cudaSuccess)
        return nullptr;
      current_pinned_stack = {args->host_stack, args->device_stack, args->stack_size};
      args->result = args->entry(args->argc, args->argv);
      current_pinned_stack = {};
      return nullptr;
    }

    inline std::size_t page_size()
    {
      const long value = sysconf(_SC_PAGESIZE);
      return value > 0 ? static_cast<std::size_t>(value) : 4096U;
    }

    inline std::size_t align_up(std::size_t value, std::size_t alignment)
    {
      return (value + alignment - 1) & ~(alignment - 1);
    }
  }

  /**
   * Size of the calling thread's stack. Linux/pthreads only.
   */
  inline std::size_t parent_stack_size()
  {
#if defined(__linux__)
    pthread_attr_t attribute;
    int error = pthread_getattr_np(pthread_self(), &attribute);
    if(error != 0)
      throw std::system_error(error, std::generic_category(),
                              "pthread_getattr_np");

    void* base = nullptr;
    std::size_t size = 0;
    error = pthread_attr_getstack(&attribute, &base, &size);
    pthread_attr_destroy(&attribute);
    if(error != 0)
      throw std::system_error(error, std::generic_category(),
                              "pthread_attr_getstack");
    return size;
#else
    return 8U * 1024U * 1024U;
#endif
  }

  /**
   * Translate a pointer into the current worker's pinned stack to its device
   * alias. Outside run_on_pinned_stack() the pointer is returned unchanged.
   */
  template<class T>
  T* pinned_device_pointer(T* host_pointer)
  {
    const auto& context = detail::current_pinned_stack;
    if(context.host_base == nullptr)
      return host_pointer;

    const auto* bytes = reinterpret_cast<const char*>(host_pointer);
    const auto* base = static_cast<const char*>(context.host_base);
    const auto offset = bytes - base;
    if(offset < 0 || static_cast<std::size_t>(offset) + sizeof(T) > context.size)
      throw std::out_of_range("pinned_device_pointer: pointer is outside the pinned stack");

    return reinterpret_cast<T*>(
        static_cast<char*>(context.device_base) + offset);
  }

  template<class T>
  const T* pinned_device_pointer(const T* host_pointer)
  {
    return pinned_device_pointer(const_cast<T*>(host_pointer));
  }

  /**
   * Run entry(argc, argv) on a pthread whose stack is a page-locked, CUDA-
   * mapped host allocation. The default stack size is the parent thread's.
   *
   * The worker stack is host memory mapped into the device address space. It
   * is not Unified Memory; GPU accesses use zero-copy and can be slow.
   */
  inline int run_on_pinned_stack(int (*entry)(int, char**),
                                 int argc,
                                 char** argv,
                                 std::size_t stack_size = 0)
  {
    if(stack_size == 0)
      stack_size = parent_stack_size();
    stack_size = detail::align_up(stack_size, detail::page_size());

    int device = 0;
    if(cudaGetDevice(&device) != cudaSuccess)
      throw detail::cuda_failure("cudaGetDevice");
    cudaDeviceProp properties{};
    if(cudaGetDeviceProperties(&properties, device) != cudaSuccess)
      throw detail::cuda_failure("cudaGetDeviceProperties");
    if(!properties.canMapHostMemory)
      throw std::runtime_error(
          "run_on_pinned_stack: the selected device cannot map host memory");

    void* host_stack = nullptr;
    if(cudaHostAlloc(&host_stack, stack_size, cudaHostAllocMapped) != cudaSuccess)
      throw detail::cuda_failure("cudaHostAlloc");

    void* device_stack = nullptr;
    if(cudaHostGetDevicePointer(&device_stack, host_stack, 0) != cudaSuccess)
    {
      cudaFreeHost(host_stack);
      throw detail::cuda_failure("cudaHostGetDevicePointer");
    }

    pthread_attr_t attribute;
    int error = pthread_attr_init(&attribute);
    if(error != 0)
    {
      cudaFreeHost(host_stack);
      throw std::system_error(error, std::generic_category(),
                              "pthread_attr_init");
    }
    pthread_attr_setguardsize(&attribute, 0);
    error = pthread_attr_setstack(&attribute, host_stack, stack_size);
    if(error != 0)
    {
      pthread_attr_destroy(&attribute);
      cudaFreeHost(host_stack);
      throw std::system_error(error, std::generic_category(),
                              "pthread_attr_setstack");
    }

    detail::pinned_thread_args args;
    args.entry = entry;
    args.argc = argc;
    args.argv = argv;
    args.host_stack = host_stack;
    args.device_stack = device_stack;
    args.stack_size = stack_size;
    args.device = device;

    pthread_t thread;
    error = pthread_create(&thread, &attribute, detail::pinned_thread_entry, &args);
    pthread_attr_destroy(&attribute);
    if(error != 0)
    {
      cudaFreeHost(host_stack);
      throw std::system_error(error, std::generic_category(),
                              "pthread_create");
    }

    error = pthread_join(thread, nullptr);
    if(error != 0)
    {
      cudaFreeHost(host_stack);
      throw std::system_error(error, std::generic_category(),
                              "pthread_join");
    }

    // Do not release the mapped stack while a kernel might still reference it.
    const cudaError_t sync_error = cudaDeviceSynchronize();
    cudaFreeHost(host_stack);
    if(sync_error != cudaSuccess)
      throw std::runtime_error(std::string("cudaDeviceSynchronize: ") +
                               cudaGetErrorString(sync_error));

    return args.result;
  }
}

// SPDX-License-Identifier: MIT
//
// Copyright (C) 2012 Institute for Computer Graphics and Vision,
//                    Graz University of Technology
// Copyright (C) 2014 Institute of Radiation Physics,
//                    Helmholtz-Zentrum Dresden - Rossendorf
//
// CUDAManagedHeap modifications:
// SPDX-FileContributor: 2026 Christian Buchner

/*
  ScatterAlloc: Massively Parallel Dynamic Memory Allocation for the GPU.
  http://www.icg.tugraz.at/project/mvp

  Copyright (C) 2012 Institute for Computer Graphics and Vision,
                     Graz University of Technology

  Author(s):  Markus Steinberger - steinberger ( at ) icg.tugraz.at
              Michael Kenzel - kenzel ( at ) icg.tugraz.at

  Permission is hereby granted, free of charge, to any person obtaining a copy
  of this software and associated documentation files (the "Software"), to deal
  in the Software without restriction, including without limitation the rights
  to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
  copies of the Software, and to permit persons to whom the Software is
  furnished to do so, subject to the following conditions:

  The above copyright notice and this permission notice shall be included in
  all copies or substantial portions of the Software.

  THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
  IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
  FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
  AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
  LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
  OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
  THE SOFTWARE.
*/

#pragma once

#include <cuda_runtime.h>

#include <sstream>
#include <stdexcept>
#include <string>

namespace CUDA
{
  class error : public std::runtime_error
  {
  private:
    static std::string genErrorString(cudaError error, const char* file, int line)
    {
      std::ostringstream msg;
      msg << file << '(' << line << "): error: " << cudaGetErrorString(error);
      return msg.str();
    }
  public:
    error(cudaError error, const char* file, int line)
      : runtime_error(genErrorString(error, file, line))
    {
    }

    error(cudaError error)
      : runtime_error(cudaGetErrorString(error))
    {
    }

    error(const std::string& msg)
      : runtime_error(msg)
    {
    }
  };

  inline void checkError(cudaError error, const char* file, int line)
  {
    if (error != cudaSuccess)
      throw CUDA::error(error, file, line);
  }

  inline void checkError(const char* file, int line)
  {
    checkError(cudaGetLastError(), file, line);
  }

  inline void checkError()
  {
    checkError(cudaGetLastError(), nullptr, 0);
  }

#define CUDA_CHECKED_CALL(call) CUDA::checkError(call, __FILE__, __LINE__)
#define CUDA_CHECK_ERROR() CUDA::checkError(__FILE__, __LINE__)
}

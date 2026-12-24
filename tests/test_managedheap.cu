// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <sched.h>
#include <thread>
#include <unordered_set>
#include <vector>

#include <cu_managed/config.hpp>
#include <gtest/gtest.h>

#include <cu_managed/heap_config.hpp>

#ifndef CMH_TEST_HEAP_SIZE
#define CMH_TEST_HEAP_SIZE (8U*1024U*1024U)
#endif

#define _DEBUG 1 // exposes private fields for invariant checks
#include "local_heap.cuh"

constexpr size_t HEAP_SIZE = CMH_TEST_HEAP_SIZE;

namespace {
int g_cuda_device = 0;
bool g_device_exists = true;
bool g_device_supported = true;
}

class ManagedHeapTest : public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        if (cudaSetDevice(::g_cuda_device) != 0) {
            ::g_device_exists = false;
        } else {
            cudaDeviceProp deviceProp;
            if (cudaGetDeviceProperties(&deviceProp, ::g_cuda_device) != 0) {
                ::g_device_exists = false;
            } else {
                std::cout << "Using device: " << deviceProp.name << std::endl;
                if (deviceProp.major < 2) {
                    std::cerr << "This GPU with Compute Capability " << deviceProp.major
                            << '.' << deviceProp.minor
                            << " does not meet minimum requirements." << std::endl;
                    std::cerr << "A GPU with Compute Capability >= 2.0 is required." << std::endl;
                    ::g_device_supported = false;
                }
                if( !deviceProp.concurrentManagedAccess )
                {
                    std::cerr << "A GPU with concurrent managed access is required." << std::endl;
                    ::g_device_supported = false;
                }
            }
        }
    }

    void SetUp() override {
        if (!::g_device_exists) {
            GTEST_SKIP() << "CUDA device #" << ::g_cuda_device << " does not exist or does not return device properties";
        }
        if (!::g_device_supported) {
            GTEST_SKIP() << "CUDA device #" << ::g_cuda_device << " has insufficient compute capability.";
        }
        initHeap(HEAP_SIZE);
    }

    void TearDown() override {
        destroyHeap();
    }

    static void TearDownTestSuite() {
        cudaDeviceReset();
    }
};

#ifndef CMH_TEST_ITERATIONS
#define CMH_TEST_ITERATIONS 200
#endif

namespace {

__host__ __device__ inline uint8_t testPattern(uint32_t id, uint32_t i, uint32_t tag)
{
    return static_cast<uint8_t>((id * 131u + i * 17u + tag * 29u) ^ 0xA5u);
}

// Number of CPUs available to this process. sched_getaffinity honors cpusets
// and taskset, unlike std::thread::hardware_concurrency().
int available_cpu_count()
{
#if defined(__linux__)
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof(set), &set) == 0)
    {
        int count = 0;
        for (int i = 0; i < CPU_SETSIZE; ++i)
            if (CPU_ISSET(i, &set))
                ++count;
        if (count > 0)
            return count;
    }
#endif
    const unsigned hw = std::thread::hardware_concurrency();
    return hw == 0 ? 1 : static_cast<int>(hw);
}

// Total CPU threads a test may use, including its main thread. The default is
// the active affinity mask; CMH_TEST_CPU_THREADS can request a smaller number.
int test_cpu_threads()
{
    const int available = available_cpu_count();
    int requested = available;
    if (const char* env = std::getenv("CMH_TEST_CPU_THREADS"))
    {
        char* end = nullptr;
        const long value = std::strtol(env, &end, 10);
        if (end != env && end != nullptr && *end == '\0' && value >= 1)
            requested = static_cast<int>(std::min<long>(value, available));
    }
    return std::max(1, requested);
}

template <typename Fn>
void run_on_cpu_threads(int threads, Fn&& fn)
{
    threads = std::max(1, threads);
    std::vector<std::thread> helpers;
    helpers.reserve(static_cast<size_t>(threads - 1));
    for (int i = 0; i < threads - 1; ++i)
        helpers.emplace_back([&fn, i]() { fn(i); });
    fn(threads - 1);
    for (auto& helper : helpers)
        helper.join();
}

__global__ void TestAllocFillKernel(char** ptrs, const uint32_t* sizes, uint32_t n, uint32_t tag)
{
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t idx = threadIdx.x + blockIdx.x * blockDim.x; idx < n; idx += stride)
    {
        uint32_t sz = sizes[idx];
        char* p = static_cast<char*>(malloc(sz));
        ptrs[idx] = p;
        if (p)
        {
            for (uint32_t i = 0; i < sz; ++i)
                p[i] = static_cast<char>(testPattern(idx, i, tag));
        }
    }
}

__global__ void TestFreeKernel(char** ptrs, uint32_t n)
{
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t idx = threadIdx.x + blockIdx.x * blockDim.x; idx < n; idx += stride)
    {
        free(ptrs[idx]);
        ptrs[idx] = nullptr;
    }
}

__global__ void TestAllocZeroKernel(void** out)
{
    *out = malloc(0);
    free(nullptr);
}

__global__ void TestConcurrentKernel(const uint32_t* sizes, uint32_t n, uint32_t iterations, int* error)
{
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t idx = threadIdx.x + blockIdx.x * blockDim.x; idx < n; idx += stride)
    {
        for (uint32_t it = 0; it < iterations; ++it)
        {
            uint32_t sz = sizes[(idx + it) % n];
            char* p = static_cast<char*>(malloc(sz));
            if (!p)
            {
                atomicExch(error, 1);
                return;
            }
            p[0] = static_cast<char>(testPattern(idx, it, 3));
            free(p);
        }
    }
}

std::vector<char*> hostAllocFill(const std::vector<uint32_t>& sizes, uint32_t tag)
{
    std::vector<char*> ptrs;
    ptrs.reserve(sizes.size());
    for (uint32_t idx = 0; idx < sizes.size(); ++idx)
    {
        char* p = static_cast<char*>(theHeap_ph->alloc(sizes[idx]));
        ptrs.push_back(p);
        if (p)
        {
            for (uint32_t i = 0; i < sizes[idx]; ++i)
                p[i] = static_cast<char>(testPattern(idx, i, tag));
        }
    }
    return ptrs;
}

void hostFree(const std::vector<char*>& ptrs)
{
    for (char* p : ptrs)
        theHeap_ph->dealloc(p);
}

void expectPoolRestored(size_t initial)
{
    if (heap_t::_resetfreedpages)
    {
        const size_t available = theHeap_ph->getAvailableBytes();
        if (available != initial)
        {
            size_t formatted = 0, countsum = 0, zero_count = 0;
            for (uint32_t p = 0; p < theHeap_ph->_numpages; ++p)
            {
                countsum += theHeap_ph->_ptes[p].count;
                if (theHeap_ph->_ptes[p].count == 0)
                    ++zero_count;
                if (theHeap_ph->_ptes[p].chunksize != 0)
                {
                    ++formatted;
                    if (formatted <= 8)
                        std::cerr << "leftover page " << p
                                  << " chunksize=" << theHeap_ph->_ptes[p].chunksize
                                  << " count=" << theHeap_ph->_ptes[p].count
                                  << " bitmask=" << theHeap_ph->_ptes[p].bitmask << std::endl;
                }
            }
            std::cerr << "pool mismatch available=" << available
                      << " initial=" << initial
                      << " formatted=" << formatted
                      << " countsum=" << countsum
                      << " zero_count=" << zero_count << std::endl;
        }
        EXPECT_EQ(initial, available);
    }
    else
        EXPECT_LE(theHeap_ph->getAvailableBytes(), initial);
}

bool verifyPatterns(const std::vector<char*>& ptrs, const std::vector<uint32_t>& sizes, uint32_t tag)
{
    std::unordered_set<char*> seen;
    for (uint32_t idx = 0; idx < ptrs.size(); ++idx)
    {
        char* p = ptrs[idx];
        if (!p)
        {
            std::cerr << "allocation " << idx << " (size " << sizes[idx] << ") is null" << std::endl;
            return false;
        }
        if (reinterpret_cast<uintptr_t>(p) % heap_t::dataAlignment != 0)
        {
            std::cerr << "allocation " << idx << " is not aligned: " << static_cast<void*>(p) << std::endl;
            return false;
        }
        if (!seen.insert(p).second)
        {
            std::cerr << "duplicate allocation pointer at index " << idx << std::endl;
            return false;
        }
        for (uint32_t i = 0; i < sizes[idx]; ++i)
        {
            if (static_cast<uint8_t>(p[i]) != testPattern(idx, i, tag))
            {
                std::cerr << "pattern mismatch at allocation " << idx << " byte " << i << std::endl;
                return false;
            }
        }
    }
    return true;
}

std::vector<uint32_t> edgeSizes()
{
    const uint32_t mc = heap_t::minChunkSize1;
    const uint32_t ps = heap_t::_pagesize;
    return {
        1, mc - 1, mc, mc + 1, 2 * mc, 3 * mc, 7 * mc,
        255, 256, 257, 511, 512, 513,
        ps / 4, ps / 2, ps - 1, ps, ps + 1, 2 * ps, 3 * ps + 7
    };
}

} // namespace

TEST_F(ManagedHeapTest, EdgeSizesAlignmentAndPatterns)
{
    const size_t initial = theHeap_ph->getAvailableBytes();
    const std::vector<uint32_t> sizes = edgeSizes();
    const uint32_t n = static_cast<uint32_t>(sizes.size());

    char** d_ptrs = nullptr;
    uint32_t* d_sizes = nullptr;
    ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&d_ptrs), n * sizeof(char*)), cudaSuccess);
    ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&d_sizes), n * sizeof(uint32_t)), cudaSuccess);
    std::copy(sizes.begin(), sizes.end(), d_sizes);
    ASSERT_EQ(cudaMemset(d_ptrs, 0, n * sizeof(char*)), cudaSuccess);

    TestAllocFillKernel<<<8, 128>>>(d_ptrs, d_sizes, n, 7);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<char*> ptrs(n);
    std::copy(d_ptrs, d_ptrs + n, ptrs.begin());
    EXPECT_TRUE(verifyPatterns(ptrs, sizes, 7));

    TestFreeKernel<<<8, 128>>>(d_ptrs, n);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    for (uint32_t i = 0; i < n; ++i)
        EXPECT_EQ(d_ptrs[i], nullptr);

    cudaFree(d_ptrs);
    cudaFree(d_sizes);
    expectPoolRestored(initial);

    EXPECT_EQ(theHeap_ph->alloc(0), nullptr);
    theHeap_ph->dealloc(nullptr);

    void** d_zero = nullptr;
    ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&d_zero), sizeof(void*)), cudaSuccess);
    TestAllocZeroKernel<<<1, 1>>>(d_zero);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    EXPECT_EQ(*d_zero, nullptr);
    cudaFree(d_zero);
}

TEST_F(ManagedHeapTest, HostDeviceCrossFree)
{
    const size_t initial = theHeap_ph->getAvailableBytes();
    const std::vector<uint32_t> sizes = {
        1, heap_t::minChunkSize1, 2 * heap_t::minChunkSize1,
        100, 512, heap_t::_pagesize / 4, heap_t::_pagesize - 1, 4096
    };
    const uint32_t n = static_cast<uint32_t>(sizes.size());

    char** d_ptrs = nullptr;
    uint32_t* d_sizes = nullptr;
    ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&d_ptrs), n * sizeof(char*)), cudaSuccess);
    ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&d_sizes), n * sizeof(uint32_t)), cudaSuccess);
    std::copy(sizes.begin(), sizes.end(), d_sizes);
    ASSERT_EQ(cudaMemset(d_ptrs, 0, n * sizeof(char*)), cudaSuccess);

    // Device allocation, host free.
    TestAllocFillKernel<<<4, 128>>>(d_ptrs, d_sizes, n, 11);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    for (uint32_t i = 0; i < n; ++i)
    {
        ASSERT_NE(d_ptrs[i], nullptr);
        theHeap_ph->dealloc(d_ptrs[i]);
        d_ptrs[i] = nullptr;
    }
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    expectPoolRestored(initial);

    // Host allocation, device free.
    std::vector<char*> host_ptrs = hostAllocFill(sizes, 12);
    ASSERT_EQ(host_ptrs.size(), sizes.size());
    for (uint32_t i = 0; i < n; ++i)
        d_ptrs[i] = host_ptrs[i];
    TestFreeKernel<<<4, 128>>>(d_ptrs, n);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    expectPoolRestored(initial);

    cudaFree(d_ptrs);
    cudaFree(d_sizes);
}

TEST_F(ManagedHeapTest, ExhaustionAndReuse)
{
    const size_t initial = theHeap_ph->getAvailableBytes();
    std::vector<char*> ptrs;
    const uint32_t sz = 1024;
    for (size_t i = 0; i < HEAP_SIZE / sz + 100; ++i)
    {
        char* p = static_cast<char*>(theHeap_ph->alloc(sz));
        if (!p)
            break;
        ptrs.push_back(p);
    }
    EXPECT_GT(ptrs.size(), 100u);
    const size_t count = ptrs.size();
    hostFree(ptrs);
    const size_t afterFirstFree = theHeap_ph->getAvailableBytes();
    if (heap_t::_resetfreedpages)
        EXPECT_EQ(initial, afterFirstFree);
    else
        EXPECT_LE(afterFirstFree, initial);

    ptrs.clear();
    for (size_t i = 0; i < count; ++i)
    {
        char* p = static_cast<char*>(theHeap_ph->alloc(sz));
        ASSERT_NE(p, nullptr);
        ptrs.push_back(p);
    }
    hostFree(ptrs);
    EXPECT_EQ(afterFirstFree, theHeap_ph->getAvailableBytes());
}

TEST_F(ManagedHeapTest, LargeAndZeroAllocations)
{
    const size_t initial = theHeap_ph->getAvailableBytes();
    const uint32_t ps = heap_t::_pagesize;

    EXPECT_EQ(theHeap_ph->alloc(0), nullptr);
    theHeap_ph->dealloc(nullptr);

    const uint32_t big = static_cast<uint32_t>(HEAP_SIZE / 2);
    char* half = static_cast<char*>(theHeap_ph->alloc(big));
    ASSERT_NE(half, nullptr);
    half[0] = 0x12;
    half[big - 1] = 0x34;
    EXPECT_EQ(static_cast<uint8_t>(half[0]), 0x12);
    EXPECT_EQ(static_cast<uint8_t>(half[big - 1]), 0x34);
    theHeap_ph->dealloc(half);
    expectPoolRestored(initial);

    EXPECT_EQ(theHeap_ph->alloc(static_cast<uint32_t>(HEAP_SIZE * 2)), nullptr);

    const uint32_t large_size = 2 * ps + 17;
    std::vector<uint32_t> sizes = {large_size};
    char** d_ptrs = nullptr;
    uint32_t* d_sizes = nullptr;
    ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&d_ptrs), sizeof(char*)), cudaSuccess);
    ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&d_sizes), sizeof(uint32_t)), cudaSuccess);
    d_sizes[0] = large_size;
    d_ptrs[0] = nullptr;
    TestAllocFillKernel<<<1, 1>>>(d_ptrs, d_sizes, 1, 19);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    ASSERT_NE(d_ptrs[0], nullptr);
    theHeap_ph->dealloc(d_ptrs[0]);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    expectPoolRestored(initial);
    cudaFree(d_ptrs);
    cudaFree(d_sizes);
}

TEST_F(ManagedHeapTest, PageResetAndChunkState)
{
    const size_t initial = theHeap_ph->getAvailableBytes();
    const uint32_t ps = heap_t::_pagesize;
    const uint32_t mc = heap_t::minChunkSize1;
    const std::vector<uint32_t> sizes = {mc, 2 * mc, ps / 4, ps / 2, ps - 1, ps, ps + 1};

    for (uint32_t sz : sizes)
    {
        SCOPED_TRACE(::testing::Message() << "allocation size " << sz);
        char* p = static_cast<char*>(theHeap_ph->alloc(sz));
        ASSERT_NE(p, nullptr);
        const uint32_t page =
            static_cast<uint32_t>((p - reinterpret_cast<char*>(theHeap_ph->_page)) / ps);
        ASSERT_LT(page, theHeap_ph->_numpages);
        theHeap_ph->dealloc(p);
        EXPECT_EQ(theHeap_ph->_ptes[page].count, 0u);
        EXPECT_EQ(theHeap_ph->_ptes[page].bitmask, 0u);
        const uint32_t aligned =
            (sz + heap_t::dataAlignment - 1) & ~(heap_t::dataAlignment - 1);
        if (heap_t::_resetfreedpages || aligned >= ps)
            EXPECT_EQ(theHeap_ph->_ptes[page].chunksize, 0u);
        else
            EXPECT_NE(theHeap_ph->_ptes[page].chunksize, 0u);
    }
    expectPoolRestored(initial);
}

TEST_F(ManagedHeapTest, AvailableBytesAndSlots)
{
    const uint32_t ps = heap_t::_pagesize;
    const uint32_t mc = heap_t::minChunkSize1;
    const size_t initial = theHeap_ph->getAvailableBytes();
    if (heap_t::_resetfreedpages)
        EXPECT_EQ(initial, static_cast<size_t>(theHeap_ph->_numpages) * ps);
    else
        EXPECT_LE(initial, static_cast<size_t>(theHeap_ph->_numpages) * ps);

    unsigned slots_before = theHeap_ph->getAvailableSlots(mc);
    char* p = static_cast<char*>(theHeap_ph->alloc(mc));
    ASSERT_NE(p, nullptr);
    unsigned slots_after = theHeap_ph->getAvailableSlots(mc);
    EXPECT_EQ(slots_before, slots_after + 1);
    EXPECT_LE(theHeap_ph->getAvailableBytes(), initial - mc);
    theHeap_ph->dealloc(p);
    expectPoolRestored(initial);

    unsigned page_slots_before = theHeap_ph->getAvailableSlots(ps);
    if (heap_t::_resetfreedpages)
        EXPECT_EQ(page_slots_before, theHeap_ph->_numpages);
    else
        EXPECT_LE(page_slots_before, theHeap_ph->_numpages);
    p = static_cast<char*>(theHeap_ph->alloc(ps));
    ASSERT_NE(p, nullptr);
    unsigned page_slots_after = theHeap_ph->getAvailableSlots(ps);
    EXPECT_EQ(page_slots_before, page_slots_after + 1);
    theHeap_ph->dealloc(p);
    expectPoolRestored(initial);

    const uint32_t two_pages = 2 * ps;
    unsigned two_page_slots = theHeap_ph->getAvailableSlots(two_pages);
    if (heap_t::_resetfreedpages)
        EXPECT_EQ(two_page_slots, theHeap_ph->_numpages / 2);
    else
        EXPECT_LE(two_page_slots, theHeap_ph->_numpages / 2);
    p = static_cast<char*>(theHeap_ph->alloc(two_pages));
    ASSERT_NE(p, nullptr);
    EXPECT_EQ(theHeap_ph->getAvailableSlots(two_pages), two_page_slots - 1);
    theHeap_ph->dealloc(p);
    expectPoolRestored(initial);
}

TEST_F(ManagedHeapTest, InternalInvariantsAfterFree)
{
    const uint32_t accessblocks = heap_t::_accessblocks;
    const uint32_t regionsize = heap_t::_regionsize;
    const uint32_t pagesize = heap_t::_pagesize;
    EXPECT_EQ(theHeap_ph->_numpages > 0, true);
    EXPECT_LT(theHeap_ph->_firstfreeblock, accessblocks);
    EXPECT_LT(theHeap_ph->_firstFreePageBased, theHeap_ph->_numpages);
    for (uint32_t i = 0; i < theHeap_ph->_numpages; ++i)
    {
        EXPECT_EQ(theHeap_ph->_ptes[i].count, 0u) << "page " << i;
        EXPECT_EQ(theHeap_ph->_ptes[i].bitmask, 0u) << "page " << i;
        if (heap_t::_resetfreedpages)
            EXPECT_EQ(theHeap_ph->_ptes[i].chunksize, 0u) << "page " << i;
    }
    for (uint32_t i = 0; i < theHeap_ph->_numpages; ++i)
    {
        const uint32_t chunksize = theHeap_ph->_ptes[i].chunksize;
        if (chunksize == 0)
            EXPECT_EQ(theHeap_ph->_ptes[i].count, 0u) << "page " << i;
        else
            EXPECT_LE(theHeap_ph->_ptes[i].count, pagesize / chunksize) << "page " << i;
        EXPECT_LE(theHeap_ph->_regions[i / regionsize], regionsize) << "region " << i;
    }
}

TEST_F(ManagedHeapTest, PoolValidation)
{
    EXPECT_THROW({ heap_t::create(1024); }, CUDA::error);

    using TooManyBlocks = cu_managed::Allocator<
        cu_managed::heap_config::pagesize, 4096,
        cu_managed::heap_config::regionsize,
        cu_managed::heap_config::wastefactor,
        cu_managed::heap_config::use_coalescing,
        cu_managed::heap_config::resetfreedpages,
        cu_managed::heap_config>;
    EXPECT_THROW({ TooManyBlocks::create(HEAP_SIZE); }, CUDA::error);
}

__global__ void Malloc_kernel(uint** parray)
{
    parray[threadIdx.x + blockIdx.x*blockDim.x] = static_cast<uint*>(malloc(sizeof(uint)));
}

__global__ void Free_kernel(uint** parray)
{
    free(parray[threadIdx.x + blockIdx.x*blockDim.x]);
}

TEST_F(ManagedHeapTest, getAvailableBytes)
{
    size_t block = 128;
    size_t grid = 64;

    uint** data;
    CUDA_CHECKED_CALL(cudaMallocManaged(&data, grid * block * sizeof(uint*)));

    size_t bytes_initialAmount = theHeap_ph->getAvailableBytes();
    EXPECT_LT(bytes_initialAmount, HEAP_SIZE);

    Malloc_kernel<<<grid, block>>>(data);
    CUDA_CHECKED_CALL(cudaDeviceSynchronize());

    size_t bytes_afterAllocation = theHeap_ph->getAvailableBytes();
    //std::cout << "Minimum difference expected: " << grid * block * sizeof(uint) << " vs difference seen: " << bytes_initialAmount-bytes_afterAllocation << std::endl;
    EXPECT_LT(bytes_afterAllocation, bytes_initialAmount - grid * block * sizeof(uint));

    Free_kernel<<<grid, block>>>(data);
    CUDA_CHECKED_CALL(cudaDeviceSynchronize());

    size_t bytes_afterFree = theHeap_ph->getAvailableBytes();
    //std::cout << "Minimum difference expected: " << grid * block * sizeof(uint) << " vs difference seen: " << bytes_afterFree-bytes_afterAllocation << std::endl;
    EXPECT_GE(bytes_afterFree, bytes_afterAllocation + grid * block * sizeof(uint));
    if (heap_t::_resetfreedpages)
        EXPECT_EQ(bytes_initialAmount, bytes_afterFree);
    else
        EXPECT_LE(bytes_afterFree, bytes_initialAmount);

    cudaFree(data);
}

TEST_F(ManagedHeapTest, MallocFreeOnDevice)
{
    size_t block = 128;
    size_t grid = 64;

    uint** data;
    CUDA_CHECKED_CALL(cudaMallocManaged(&data, grid * block * sizeof(uint*)));

    Malloc_kernel<<<grid, block>>>(data);
    CUDA_CHECKED_CALL(cudaDeviceSynchronize());

    Free_kernel<<<grid, block>>>(data);
    CUDA_CHECKED_CALL(cudaDeviceSynchronize());

    cudaFree(data);
}


__global__ void New_kernel(uint** parray)
{
    parray[threadIdx.x + blockIdx.x*blockDim.x] = new uint;
}

__global__ void Delete_kernel(uint** parray)
{
    delete parray[threadIdx.x + blockIdx.x*blockDim.x];
}

TEST_F(ManagedHeapTest, NewDeleteOnDevice)
{
    size_t block = 128;
    size_t grid = 64;

    uint** data;
    CUDA_CHECKED_CALL(cudaMallocManaged(&data, grid * block * sizeof(uint*)));

    New_kernel<<<grid, block>>>(data);
    CUDA_CHECKED_CALL(cudaDeviceSynchronize());

    Delete_kernel<<<grid, block>>>(data);
    CUDA_CHECKED_CALL(cudaDeviceSynchronize());

    cudaFree(data);
}


__global__ void ArrayNew_kernel(uint** parray)
{
    parray[threadIdx.x + blockIdx.x*blockDim.x] = new uint[threadIdx.x % 4];
}

__global__ void ArrayDelete_kernel(uint** parray)
{
    delete[] parray[threadIdx.x + blockIdx.x*blockDim.x];
}

TEST_F(ManagedHeapTest, ArrayNewDeleteOnDevice)
{
    size_t block = 128;
    size_t grid = 64;

    uint** data;
    CUDA_CHECKED_CALL(cudaMallocManaged(&data, grid * block * sizeof(uint*)));

    ArrayNew_kernel<<<grid, block>>>(data);
    CUDA_CHECKED_CALL(cudaDeviceSynchronize());

    ArrayDelete_kernel<<<grid, block>>>(data);
    CUDA_CHECKED_CALL(cudaDeviceSynchronize());

    cudaFree(data);
}

__global__ void TestHeapAllocFillKernel(heap_t* heap, char** ptrs, uint32_t n, uint32_t sz, uint32_t tag)
{
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t idx = threadIdx.x + blockIdx.x * blockDim.x; idx < n; idx += stride)
    {
        char* p = static_cast<char*>(heap->alloc(sz));
        ptrs[idx] = p;
        if (p)
        {
            for (uint32_t i = 0; i < sz; ++i)
                p[i] = static_cast<char>(testPattern(idx, i, tag));
        }
    }
}

__global__ void TestHeapFreeKernel(heap_t* heap, char** ptrs, uint32_t n)
{
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t idx = threadIdx.x + blockIdx.x * blockDim.x; idx < n; idx += stride)
    {
        heap->dealloc(ptrs[idx]);
        ptrs[idx] = nullptr;
    }
}

__global__ void TestPartialWarpAllocKernel(char** ptrs, uint32_t n, uint32_t tag)
{
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t idx = threadIdx.x + blockIdx.x * blockDim.x; idx < n; idx += stride)
    {
        if ((threadIdx.x % 3) != 0)
            continue;
        const uint32_t sz = 64;
        char* p = static_cast<char*>(malloc(sz));
        ptrs[idx] = p;
        if (p)
        {
            for (uint32_t i = 0; i < sz; ++i)
                p[i] = static_cast<char>(testPattern(idx, i, tag));
        }
    }
}

TEST_F(ManagedHeapTest, ConcurrentHostDeviceAllocFree)
{
    const size_t initial = theHeap_ph->getAvailableBytes();
    std::vector<uint32_t> sizes = {
        heap_t::minChunkSize1, 2 * heap_t::minChunkSize1,
        64, 128, 256, 512, 1024
    };
    const uint32_t n = static_cast<uint32_t>(sizes.size());

    uint32_t* d_sizes = nullptr;
    int* d_error = nullptr;
    ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&d_sizes), n * sizeof(uint32_t)), cudaSuccess);
    ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&d_error), sizeof(int)), cudaSuccess);
    std::copy(sizes.begin(), sizes.end(), d_sizes);
    ASSERT_EQ(cudaMemset(d_error, 0, sizeof(int)), cudaSuccess);

    TestConcurrentKernel<<<32, 128>>>(d_sizes, n, CMH_TEST_ITERATIONS, d_error);

    std::atomic<int> host_error{0};
    const int cpu_threads = test_cpu_threads();
    const uint32_t host_iterations = CMH_TEST_ITERATIONS * 50;
    auto host_worker = [&](int tid) {
        for (uint32_t i = static_cast<uint32_t>(tid); i < host_iterations;
             i += static_cast<uint32_t>(cpu_threads))
        {
            const uint32_t sz = sizes[i % n];
            char* p = static_cast<char*>(theHeap_ph->alloc(sz));
            if (!p)
            {
                host_error.store(1);
                return;
            }
            std::memset(p, 0x5A, sz);
            theHeap_ph->dealloc(p);
        }
    };
    std::vector<std::thread> host_helpers;
    for (int i = 0; i < cpu_threads - 1; ++i)
        host_helpers.emplace_back(host_worker, i);
    host_worker(cpu_threads - 1);
    for (auto& helper : host_helpers)
        helper.join();

    const cudaError_t sync_error = cudaDeviceSynchronize();
    ASSERT_EQ(sync_error, cudaSuccess);
    EXPECT_EQ(host_error.load(), 0);
    EXPECT_EQ(*d_error, 0);
    expectPoolRestored(initial);

    cudaFree(d_sizes);
    cudaFree(d_error);
}

TEST_F(ManagedHeapTest, ConcurrentDeviceStreams)
{
    const size_t initial = theHeap_ph->getAvailableBytes();
    std::vector<uint32_t> sizes = {heap_t::minChunkSize1, 64, 128, 256, 512, 1024};
    const uint32_t n = static_cast<uint32_t>(sizes.size());

    uint32_t* d_sizes = nullptr;
    int* d_errors = nullptr;
    ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&d_sizes), n * sizeof(uint32_t)), cudaSuccess);
    ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&d_errors), 2 * sizeof(int)), cudaSuccess);
    std::copy(sizes.begin(), sizes.end(), d_sizes);
    ASSERT_EQ(cudaMemset(d_errors, 0, 2 * sizeof(int)), cudaSuccess);

    cudaStream_t streams[2];
    ASSERT_EQ(cudaStreamCreate(&streams[0]), cudaSuccess);
    ASSERT_EQ(cudaStreamCreate(&streams[1]), cudaSuccess);
    TestConcurrentKernel<<<16, 128, 0, streams[0]>>>(d_sizes, n, CMH_TEST_ITERATIONS / 2, &d_errors[0]);
    TestConcurrentKernel<<<16, 128, 0, streams[1]>>>(d_sizes, n, CMH_TEST_ITERATIONS / 2, &d_errors[1]);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    EXPECT_EQ(d_errors[0], 0);
    EXPECT_EQ(d_errors[1], 0);
    expectPoolRestored(initial);

    cudaStreamDestroy(streams[0]);
    cudaStreamDestroy(streams[1]);
    cudaFree(d_sizes);
    cudaFree(d_errors);
}

TEST_F(ManagedHeapTest, CoalescingPartialWarp)
{
    const size_t initial = theHeap_ph->getAvailableBytes();
    const uint32_t n = 256;
    char** d_ptrs = nullptr;
    ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&d_ptrs), n * sizeof(char*)), cudaSuccess);
    ASSERT_EQ(cudaMemset(d_ptrs, 0, n * sizeof(char*)), cudaSuccess);

    TestPartialWarpAllocKernel<<<2, 128>>>(d_ptrs, n, 23);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    for (uint32_t idx = 0; idx < n; ++idx)
    {
        const bool selected = ((idx % 128) % 3) == 0;
        if (selected)
        {
            ASSERT_NE(d_ptrs[idx], nullptr) << "index " << idx;
            for (uint32_t i = 0; i < 64; ++i)
                EXPECT_EQ(static_cast<uint8_t>(d_ptrs[idx][i]), testPattern(idx, i, 23)) << "index " << idx;
        }
        else
        {
            EXPECT_EQ(d_ptrs[idx], nullptr) << "index " << idx;
        }
    }

    TestFreeKernel<<<2, 128>>>(d_ptrs, n);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    expectPoolRestored(initial);
    cudaFree(d_ptrs);
}

TEST_F(ManagedHeapTest, StressRandomAllocFree)
{
    const size_t initial = theHeap_ph->getAvailableBytes();
    const uint32_t ps = heap_t::_pagesize;
    const uint32_t max_size = std::max<uint32_t>(heap_t::minChunkSize1 * 4,
                                                 std::min<uint32_t>(2048, ps / 2));
    const uint32_t n = std::min<uint32_t>(1024,
        std::max<uint32_t>(32, theHeap_ph->_numpages / 2));

    for (uint32_t round = 0; round < 2; ++round)
    {
        std::mt19937 rng(0xC0FFEEu + round);
        std::uniform_int_distribution<uint32_t> dist(1, max_size);
        std::vector<uint32_t> sizes(n);
        for (uint32_t& sz : sizes)
            sz = dist(rng);

        char** d_ptrs = nullptr;
        uint32_t* d_sizes = nullptr;
        ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&d_ptrs), n * sizeof(char*)), cudaSuccess);
        ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&d_sizes), n * sizeof(uint32_t)), cudaSuccess);
        std::copy(sizes.begin(), sizes.end(), d_sizes);
        ASSERT_EQ(cudaMemset(d_ptrs, 0, n * sizeof(char*)), cudaSuccess);

        TestAllocFillKernel<<<32, 128>>>(d_ptrs, d_sizes, n, 31 + round);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        std::vector<char*> ptrs(n);
        std::copy(d_ptrs, d_ptrs + n, ptrs.begin());
        EXPECT_TRUE(verifyPatterns(ptrs, sizes, 31 + round));

        TestFreeKernel<<<32, 128>>>(d_ptrs, n);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        expectPoolRestored(initial);
        cudaFree(d_ptrs);
        cudaFree(d_sizes);
    }
}

__global__ void TestChurnKernel(char** ptrs, uint32_t* sizes, uint32_t* tags,
                                uint32_t nslots, uint32_t iterations,
                                const uint32_t* choices, uint32_t nchoices, int* error)
{
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t slot = threadIdx.x + blockIdx.x * blockDim.x; slot < nslots; slot += stride)
    {
        for (uint32_t it = 0; it < iterations; ++it)
        {
            if (ptrs[slot] != nullptr)
            {
                char* p = ptrs[slot];
                const uint32_t sz = sizes[slot];
                const uint32_t tag = tags[slot];
                for (uint32_t i = 0; i < sz; ++i)
                {
                    if (static_cast<uint8_t>(p[i]) != testPattern(slot, i, tag))
                    {
                        atomicExch(error, 1);
                        break;
                    }
                }
                free(p);
                ptrs[slot] = nullptr;
            }
            else
            {
                const uint32_t h = slot * 2654435761u + it * 2246822519u;
                const uint32_t sz = choices[h % nchoices];
                char* p = static_cast<char*>(malloc(sz));
                ptrs[slot] = p;
                if (!p)
                {
                    atomicExch(error, 1);
                    continue;
                }
                sizes[slot] = sz;
                tags[slot] = slot * 17u + it * 29u;
                for (uint32_t i = 0; i < sz; ++i)
                    p[i] = static_cast<char>(testPattern(slot, i, tags[slot]));
            }
        }
    }
}

TEST_F(ManagedHeapTest, HostMultiThreadStress)
{
    const size_t initial = theHeap_ph->getAvailableBytes();
    const std::vector<uint32_t> sizes = {
        heap_t::minChunkSize1, 2 * heap_t::minChunkSize1,
        64, 128, 256, 512, 1024
    };
    // CPU threads are bounded by the active affinity mask or by
    // CMH_TEST_CPU_THREADS; the test thread participates as one worker.
    constexpr int kLive = 8;
    constexpr int kIterations = 2000;
    std::atomic<int> error{0};
    std::atomic<uint32_t> next_tag{1};

    auto worker = [&](uint32_t seed) {
        std::mt19937 rng(seed);
        std::uniform_int_distribution<int> slot_dist(0, kLive - 1);
        std::uniform_int_distribution<size_t> size_dist(0, sizes.size() - 1);
        struct Live { char* p = nullptr; uint32_t size = 0; uint32_t tag = 0; };
        std::array<Live, kLive> live{};
        for (int it = 0; it < kIterations; ++it)
        {
            Live& slot = live[slot_dist(rng)];
            if (slot.p)
            {
                for (uint32_t i = 0; i < slot.size; ++i)
                {
                    if (static_cast<uint8_t>(slot.p[i]) != testPattern(slot.tag, i, 41))
                    {
                        error.store(1);
                        break;
                    }
                }
                theHeap_ph->dealloc(slot.p);
                slot = Live{};
            }
            else
            {
                const uint32_t sz = sizes[size_dist(rng)];
                char* p = static_cast<char*>(theHeap_ph->alloc(sz));
                if (!p)
                {
                    error.store(1);
                    continue;
                }
                slot.p = p;
                slot.size = sz;
                slot.tag = next_tag.fetch_add(1);
                for (uint32_t i = 0; i < sz; ++i)
                    p[i] = static_cast<char>(testPattern(slot.tag, i, 41));
            }
        }
        for (Live& slot : live)
        {
            if (slot.p)
            {
                for (uint32_t i = 0; i < slot.size; ++i)
                    if (static_cast<uint8_t>(slot.p[i]) != testPattern(slot.tag, i, 41))
                        error.store(1);
                theHeap_ph->dealloc(slot.p);
            }
        }
    };

    run_on_cpu_threads(test_cpu_threads(), [&](int tid) { worker(100 + tid); });

    EXPECT_EQ(error.load(), 0);
    expectPoolRestored(initial);
}

TEST_F(ManagedHeapTest, RandomChurnOnDevice)
{
    const size_t initial = theHeap_ph->getAvailableBytes();
    const uint32_t nslots = 256;
    const uint32_t iterations = 100;
    std::vector<uint32_t> choices = {
        heap_t::minChunkSize1, 2 * heap_t::minChunkSize1,
        64, 128, 256, 512, 1024
    };
    const uint32_t nchoices = static_cast<uint32_t>(choices.size());

    char** d_ptrs = nullptr;
    uint32_t* d_sizes = nullptr;
    uint32_t* d_tags = nullptr;
    uint32_t* d_choices = nullptr;
    int* d_error = nullptr;
    ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&d_ptrs), nslots * sizeof(char*)), cudaSuccess);
    ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&d_sizes), nslots * sizeof(uint32_t)), cudaSuccess);
    ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&d_tags), nslots * sizeof(uint32_t)), cudaSuccess);
    ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&d_choices), nchoices * sizeof(uint32_t)), cudaSuccess);
    ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&d_error), sizeof(int)), cudaSuccess);
    ASSERT_EQ(cudaMemset(d_ptrs, 0, nslots * sizeof(char*)), cudaSuccess);
    ASSERT_EQ(cudaMemset(d_sizes, 0, nslots * sizeof(uint32_t)), cudaSuccess);
    ASSERT_EQ(cudaMemset(d_tags, 0, nslots * sizeof(uint32_t)), cudaSuccess);
    ASSERT_EQ(cudaMemset(d_error, 0, sizeof(int)), cudaSuccess);
    std::copy(choices.begin(), choices.end(), d_choices);

    TestChurnKernel<<<8, 128>>>(d_ptrs, d_sizes, d_tags, nslots, iterations,
                               d_choices, nchoices, d_error);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    EXPECT_EQ(*d_error, 0);
    for (uint32_t slot = 0; slot < nslots; ++slot)
    {
        if (!d_ptrs[slot])
            continue;
        for (uint32_t i = 0; i < d_sizes[slot]; ++i)
            EXPECT_EQ(static_cast<uint8_t>(d_ptrs[slot][i]), testPattern(slot, i, d_tags[slot]))
                << "slot " << slot << " byte " << i;
        theHeap_ph->dealloc(d_ptrs[slot]);
    }
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    expectPoolRestored(initial);

    cudaFree(d_ptrs);
    cudaFree(d_sizes);
    cudaFree(d_tags);
    cudaFree(d_choices);
    cudaFree(d_error);
}

__global__ void PageBasedContentionKernel(heap_t* heap, uint32_t bytes,
                                         uint32_t count, uint32_t* failures)
{
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t idx = threadIdx.x + blockIdx.x * blockDim.x; idx < count;
         idx += stride)
    {
        void* first = heap->alloc(bytes);
        void* second = heap->alloc(bytes);
        if (!first || !second)
        {
            atomicAdd(failures, 1u);
            if (first) heap->dealloc(first);
            if (second) heap->dealloc(second);
            continue;
        }
        static_cast<unsigned char*>(first)[0] = static_cast<unsigned char>(idx);
        static_cast<unsigned char*>(second)[0] =
            static_cast<unsigned char>(idx ^ 0x5Au);
        heap->dealloc(second);
        heap->dealloc(first);
    }
}

TEST_F(ManagedHeapTest, PageBasedHighContentionAllocFree)
{
    cudaDeviceProp prop{};
    ASSERT_EQ(cudaGetDeviceProperties(&prop, 0), cudaSuccess);

    const uint32_t pageBytes = heap_t::_pagesize;
    if (pageBytes > 32768u)
        GTEST_SKIP() << "Skipping large page configuration to bound test memory";

    const uint32_t grid = static_cast<uint32_t>(
        std::max(1, prop.multiProcessorCount * 2));
    const uint32_t block = 96u;
    const uint32_t count = grid * block;
    const size_t neededPages = 2ull * static_cast<size_t>(count);
    const size_t heapSize =
        neededPages * (static_cast<size_t>(pageBytes) + 128ull) + 1024ull * 1024ull;

    size_t freeBytes = 0, totalBytes = 0;
    ASSERT_EQ(cudaMemGetInfo(&freeBytes, &totalBytes), cudaSuccess);
    if (heapSize + 64ull * 1024ull * 1024ull > freeBytes)
        GTEST_SKIP() << "Not enough free device memory for high-contention page test";

    std::unique_ptr<heap_t> heap(heap_t::create(heapSize));
    uint32_t* failures = nullptr;
    ASSERT_EQ(cudaMalloc(&failures, sizeof(uint32_t)), cudaSuccess);
    ASSERT_EQ(cudaMemset(failures, 0, sizeof(uint32_t)), cudaSuccess);

    PageBasedContentionKernel<<<grid, block>>>(heap.get(), pageBytes, count, failures);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    uint32_t hostFailures = 0;
    ASSERT_EQ(cudaMemcpy(&hostFailures, failures, sizeof(uint32_t),
                         cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(hostFailures, 0u);
    cudaFree(failures);
}

TEST_F(ManagedHeapTest, ConcurrentLargeAllocations)
{
    const size_t initial = theHeap_ph->getAvailableBytes();
    const uint32_t ps = heap_t::_pagesize;
    const std::vector<uint32_t> sizes = {ps + 17, 2 * ps, 3 * ps + 3};
    constexpr int kIterations = 50;
    std::atomic<int> error{0};

    auto worker = [&](uint32_t seed) {
        for (int it = 0; it < kIterations; ++it)
        {
            const uint32_t tag = seed * 1000u + it;
            for (uint32_t sz : sizes)
            {
                char* p = static_cast<char*>(theHeap_ph->alloc(sz));
                if (!p)
                {
                    error.store(1);
                    continue;
                }
                for (uint32_t i = 0; i < sz; ++i)
                    p[i] = static_cast<char>(testPattern(tag, i, 43));
                for (uint32_t i = 0; i < sz; ++i)
                {
                    if (static_cast<uint8_t>(p[i]) != testPattern(tag, i, 43))
                    {
                        error.store(1);
                        break;
                    }
                }
                theHeap_ph->dealloc(p);
            }
        }
    };

    run_on_cpu_threads(test_cpu_threads(), [&](int tid) { worker(7 + tid); });

    EXPECT_EQ(error.load(), 0);
    expectPoolRestored(initial);
}

TEST_F(ManagedHeapTest, ArenaLazyGrowth)
{
    const size_t initial = HEAP_SIZE;
    const size_t maximum = 3 * HEAP_SIZE;
    std::unique_ptr<heap_t> heap(heap_t::create(initial, maximum));
    const uint32_t ps = heap_t::_pagesize;

    EXPECT_LT(heap->_numpages, heap->_maxpages);
    EXPECT_EQ(heap->getAvailableBytes(), static_cast<size_t>(heap->_numpages) * ps);

    const uint32_t initial_pages = heap->_numpages;
    EXPECT_TRUE(heap->grow());
    EXPECT_GT(heap->_numpages, initial_pages);
    EXPECT_LE(heap->_numpages, heap->_maxpages);
    EXPECT_EQ(heap->getAvailableBytes(), static_cast<size_t>(heap->_numpages) * ps);

    char* p = static_cast<char*>(heap->alloc(heap_t::minChunkSize1));
    ASSERT_NE(p, nullptr);
    const uint32_t page =
        static_cast<uint32_t>((p - reinterpret_cast<char*>(heap->_page)) / ps);
    EXPECT_NE(heap->_ptes[page].chunksize, 0u);
    heap->dealloc(p);
    if (heap_t::_resetfreedpages)
        EXPECT_EQ(heap->_ptes[page].chunksize, 0u);
    else
        // Without page reset the small chunk leaves one page formatted; use a
        // fresh arena for the page-fill test so all pages start unformatted.
        heap.reset(heap_t::create(initial, maximum));

    std::vector<char*> pages;
    std::unordered_set<char*> seen_pages;
    for (size_t i = 0; i < static_cast<size_t>(heap->_maxpages) + 16; ++i)
    {
        p = static_cast<char*>(heap->alloc(ps));
        if (!p)
            break;
        EXPECT_TRUE(seen_pages.insert(p).second);
        pages.push_back(p);
    }
    EXPECT_GT(pages.size(), 0u);
    EXPECT_EQ(pages.size(), static_cast<size_t>(heap->_maxpages));
    {
        std::unordered_set<char*> unique_pages(pages.begin(), pages.end());
        EXPECT_EQ(unique_pages.size(), pages.size());
    }
    EXPECT_EQ(heap->_numpages, heap->_maxpages);
    EXPECT_EQ(heap->getAvailableBytes(), 0u);
    EXPECT_EQ(heap->alloc(ps), nullptr);
    EXPECT_FALSE(heap->grow());
    for (char* page_ptr : pages)
        heap->dealloc(page_ptr);
    EXPECT_EQ(heap->getAvailableBytes(), static_cast<size_t>(heap->_maxpages) * ps);
    char* reused = static_cast<char*>(heap->alloc(ps));
    ASSERT_NE(reused, nullptr);
    heap->dealloc(reused);
    EXPECT_FALSE(heap->grow());
}

TEST_F(ManagedHeapTest, ArenaDeviceGrowth)
{
    const size_t initial = HEAP_SIZE;
    const size_t maximum = 2 * HEAP_SIZE;
    std::unique_ptr<heap_t> heap(heap_t::create(initial, maximum));
    const uint32_t ps = heap_t::_pagesize;
    const uint32_t initial_pages = heap->_numpages;
    EXPECT_LT(initial_pages, heap->_maxpages);

    // One page per allocation forces page-based device growth without
    // exhausting the arena through coalescing packing.
    const uint32_t n = initial_pages + 16;
    const uint32_t sz = ps;
    char** d_ptrs = nullptr;
    ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&d_ptrs), n * sizeof(char*)), cudaSuccess);
    ASSERT_EQ(cudaMemset(d_ptrs, 0, n * sizeof(char*)), cudaSuccess);

    TestHeapAllocFillKernel<<<64, 256>>>(heap.get(), d_ptrs, n, sz, 71);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    EXPECT_GT(heap->_numpages, initial_pages);
    for (uint32_t i = 0; i < n; ++i)
    {
        ASSERT_NE(d_ptrs[i], nullptr) << "index " << i;
        for (uint32_t j = 0; j < sz; ++j)
            EXPECT_EQ(static_cast<uint8_t>(d_ptrs[i][j]), testPattern(i, j, 71))
                << "index " << i << " byte " << j;
    }

    TestHeapFreeKernel<<<64, 256>>>(heap.get(), d_ptrs, n);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const size_t available_after = heap->getAvailableBytes();
    if (heap_t::_resetfreedpages)
        EXPECT_EQ(available_after, static_cast<size_t>(heap->_numpages) * ps);
    else
        EXPECT_LE(available_after, static_cast<size_t>(heap->_numpages) * ps);
    cudaFree(d_ptrs);
}

TEST_F(ManagedHeapTest, ArenaLargePageAllocationGrowth)
{
    const size_t initial = HEAP_SIZE;
    const size_t maximum = 16 * HEAP_SIZE;
    std::unique_ptr<heap_t> heap(heap_t::create(initial, maximum));
    const uint32_t ps = heap_t::_pagesize;
    const uint32_t initial_pages = heap->_numpages;
    const size_t request = 10 * HEAP_SIZE;
    const uint32_t required_pages =
        static_cast<uint32_t>((request + ps - 1) / ps);

    ASSERT_LT(static_cast<size_t>(initial_pages) * ps, request);
    ASSERT_LT(static_cast<size_t>(8) * initial_pages * ps, request)
        << "the request must exceed the old eight-quantum growth limit";
    ASSERT_LE(request, static_cast<size_t>(heap->_maxpages) * ps);

    char* p = static_cast<char*>(heap->alloc(static_cast<uint>(request)));
    ASSERT_NE(p, nullptr);
    EXPECT_EQ(heap->_numpages, initial_pages + required_pages);

    p[0] = 0x5a;
    p[request - 1] = static_cast<char>(0xa5);
    EXPECT_EQ(static_cast<unsigned char>(p[0]), 0x5au);
    EXPECT_EQ(static_cast<unsigned char>(p[request - 1]), 0xa5u);

    heap->dealloc(p);
}

TEST_F(ManagedHeapTest, RejectsAboveFourGiB)
{
    if constexpr(heap_t::supports_large_allocations)
    {
        GTEST_SKIP() << "large allocations are enabled in this configuration";
    }
    else
    {
        EXPECT_FALSE(heap_t::supports_large_allocations);
        EXPECT_EQ(theHeap_ph->alloc(static_cast<std::size_t>(UINT32_MAX) + 1),
                  nullptr);
    }
}

TEST_F(ManagedHeapTest, ArenaValidation)
{
    EXPECT_THROW({ heap_t::create(HEAP_SIZE, HEAP_SIZE / 2); }, CUDA::error);
    EXPECT_THROW({ heap_t::create(1024, 1024); }, CUDA::error);
}

int main(int argc, char** argv) {
    const char prefix[] = "--device=";
    for (int i = 1; i < argc; ++i) {
        if (std::strncmp(argv[i], prefix, strlen(prefix)) == 0) {
            ::g_cuda_device = std::atoi(argv[i] + strlen(prefix));
            for (int j = i; j + 1 < argc; ++j) {
                argv[j] = argv[j + 1];
            }
            --argc;
            --i;
        }
    }

    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}

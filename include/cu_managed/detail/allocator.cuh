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
  Copyright (C) 2014 Institute of Radiation Physics,
                     Helmholtz-Zentrum Dresden - Rossendorf

  Author(s):  Markus Steinberger - steinberger ( at ) icg.tugraz.at
              Rene Widera - r.widera ( at ) hzdr.de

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

#include <cu_managed/config.hpp>
#include "heaputils.cuh"

#include <stdint.h>
#include <stdio.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

#ifndef __CUDA_ARCH__
#include <thread>
#endif

namespace cu_managed
{
  namespace detail
  {
  template<uint pagesize = cu_managed::DefaultHeapConfig::pagesize,
           uint accessblocks = cu_managed::DefaultHeapConfig::accessblocks,
           uint regionsize = cu_managed::DefaultHeapConfig::regionsize,
           uint wastefactor = cu_managed::DefaultHeapConfig::wastefactor,
           bool use_coalescing = cu_managed::DefaultHeapConfig::use_coalescing,
           bool resetfreedpages = cu_managed::DefaultHeapConfig::resetfreedpages,
           class Config = cu_managed::DefaultHeapConfig>
  class ManagedHeap
  {
  public:
    typedef ManagedHeap<pagesize,accessblocks,regionsize,wastefactor,use_coalescing,resetfreedpages,Config> myType;

    // The constructor passes `this` to a device initialization kernel, so the
    // heap object itself must live in managed memory. Use the factory instead
    // of constructing a stack or ordinary host-heap object. The caller owns
    // the returned pointer and must delete it.
    __host__ static myType* create(size_t memsize = 8*1024U*1024U,
                                   size_t maxmemsize = 0);

    static constexpr uint _pagesize = pagesize;
    static constexpr uint _accessblocks = accessblocks;
    static constexpr uint _regionsize = regionsize;
    static constexpr uint _wastefactor = wastefactor;
    static constexpr bool _use_coalescing = use_coalescing;
    static constexpr bool _resetfreedpages = resetfreedpages;

    // Public accessors for helpers that need the configured alignment or
    // minimum chunk size without exposing private members.
    static constexpr uint alignment() { return Config::dataAlignment; }
    static constexpr uint minimum_chunk_size() { return Config::minChunkSize; }

    // Device that created this heap. Host-side high-level APIs use this to
    // reject use from a different device.
    __host__ __device__ int device() const { return _device; }

    // True when a pointer lies inside this heap's reserved arena. This is a
    // coarse ownership check used by the pointer-only host fallback path; it
    // does not validate that the pointer is a live allocation or a chunk start.
    __host__ bool contains(const void* ptr) const noexcept
    {
      if(ptr == nullptr || _pool == nullptr)
        return false;
      const auto begin = reinterpret_cast<std::uintptr_t>(_pool);
      const auto end = begin + static_cast<std::uintptr_t>(_memsize);
      const auto value = reinterpret_cast<std::uintptr_t>(ptr);
      return value >= begin && value < end;
    }

    // Page-table chunk sizes are 32-bit by default. Large-allocation mode
    // stores them in 64 bits, which costs four extra bytes per PTE and 64-bit
    // atomics on the page-based paths.
    using chunk_size_t = std::conditional_t<Config::large_allocations,
                                            unsigned long long,
                                            std::uint32_t>;
    static constexpr bool supports_large_allocations = Config::large_allocations;

    /**
     * Allocate the ManagedHeap object in CUDA managed memory
     */
    void* operator new(size_t size)
    {
      void* ptr = nullptr;
      CUDA_CHECKED_CALL(cudaMallocManaged(&ptr, size));
      return ptr;
    }

    /**
     * Free the ManagedHeap object from CUDA managed memory
     */
    void operator delete(void* ptr) noexcept
    {
      cudaFree(ptr);
    }

    /**
     * Host side destructor that also cleans up the allocated memory.
     */
    __host__ ~ManagedHeap();

    /** Count, how many elements can be allocated at maximum
     *
     * Takes an input size and determines, how many elements of this size can
     * be allocated with the CreationPolicy Scatter. This will return the
     * maximum number of free slots of the indicated size. It is not
     * guaranteed where these slots are (regarding fragmentation). Therefore,
     * the practically usable number of slots might be smaller. This function
     * is executed in parallel. Speedup can possibly be increased by a higher
     * amount of parallel workers.
     *
     * @param slotSize the size of allocatable elements to count
     */
    __host__ unsigned getAvailableSlots(size_t const slotSize);

    /**
     * Count how many bytes can be allocated at maximum
     *
     * Traverses the entire heap and accumulates the amount of memory that is
     * currently unused. This number is purely theoretical as fragmentation may
     * prevent allocations of this size. The algorithm mirrors the strategy
     * used for getAvailableSlots and is executed in parallel on the device.
     */
    __host__ size_t getAvailableBytes();

    /**
     * alloc allocates the requested number of bytes via the heap
     * @return pointer to the memory region, 0 if it fails
     */
    __host__ __device__ void* alloc(std::size_t bytes);

    /**
     * dealloc frees the memory regions previously acllocted
     * @param mem pointer to the memory region to free
     */
    __host__ __device__ void dealloc(void* mem);

    /**
     * grow activates the next contiguous arena quantum on the host.
     * Device allocations grow automatically when they run out of space.
     */
    __host__ bool grow();

  private:
    /**
     * Host side constructor. Private: the object must be created in managed
     * memory, so use create().
     * @param memsize number of usable bytes initially activated
     * @param maxmemsize upper bound of the managed arena; 0 means memsize
     */
    __host__ ManagedHeap(size_t memsize, size_t maxmemsize);

#if _DEBUG || ANALYSEHEAP
  public:
#endif
    static constexpr uint minChunkSize0 = pagesize/(32*32);
    static constexpr uint minChunkSize1 = Config::minChunkSize; // configured minimum
    static constexpr uint dataAlignment = Config::dataAlignment; // must be a power of two
    static constexpr uint HierarchyThreshold =  (pagesize - 2*sizeof(uint))/33;

    // The page usage table has a 32-bit segment bitmask and each segment has a
    // 32-bit chunk bitmask. A page supports at most 32 segments, each holding
    // up to 32 chunks plus one 32-bit mask. Check that the configured page size
    // and minimum chunk size fit this hierarchy.
    static_assert(minChunkSize1 >= dataAlignment,
                  "ManagedHeap: minChunkSize1 must be at least dataAlignment");
    static_assert(minChunkSize1 % dataAlignment == 0,
                  "ManagedHeap: minChunkSize1 must be a multiple of dataAlignment");
    static_assert(pagesize % dataAlignment == 0,
                  "ManagedHeap: pagesize must be a multiple of dataAlignment");
    static_assert(pagesize >= minChunkSize1,
                  "ManagedHeap: pagesize must be at least minChunkSize1");
    static_assert(pagesize <= 32u * (32u * minChunkSize1 + sizeof(uint)),
                  "ManagedHeap: pagesize is too large for the configured "
                  "minChunkSize1 and the 32x32 page hierarchy");
    static_assert(pagesize <= 128u*1024u,
                  "ManagedHeap: pagesize must not exceed 128 KiB");
    static_assert(accessblocks > 0,
                  "ManagedHeap: accessblocks must be greater than zero");
    static_assert(regionsize > 0,
                  "ManagedHeap: regionsize must be greater than zero");
    static_assert(wastefactor > 0,
                  "ManagedHeap: wastefactor must be greater than zero");
    static_assert((dataAlignment & (dataAlignment - 1)) == 0,
                  "ManagedHeap: dataAlignment must be a power of two");

    //this are the parameters for hashing
    //the values have not been fully evaluated yet, so altering them
    //might strongly increase performance
    static constexpr uint hashingK = 38183;
    static constexpr uint hashingDistMP = 17497;  //128;
    static constexpr uint hashingDistWP = 1; //1; 2;
    static constexpr uint hashingDistWPRel = 1; //1; 4;

    /**
     * Page Table Entry struct
     * The PTE holds basic information about each page
     */
    struct PTE
    {
      chunk_size_t chunksize;
      uint count;
      uint bitmask;

      __host__ __device__ void init()
      {
        chunksize = 0;
        count = 0;
        bitmask = 0;
      }
    };
    /**
     * Page struct
     * The page struct is used to access the data on the page more efficiently
     * and to clear the area on the page, which might hold bitsfields later one
     */
    struct PAGE
    {
      char data[pagesize];

      /**
       * The pages init method
       * This method initializes the region on the page which might hold
       * bit fields when the page is used for a small chunk size
       * @param previous_chunksize the chunksize which was uses for the page before
       */
      __host__ __device__ void init(uint previous_chunksize = 0)
      {
        //TODO: we can speed this up for pages being freed, because we know the
        //chunksize used before (these bits must be zero again)

        // The hierarchy bitfields live at the end of the page, but their exact
        // offset depends on the chunk size. Clear all 32 segment masks plus the
        // largest possible slack of a hierarchical chunk, so every valid layout
        // is covered (not only one where the masks end exactly at pagesize).
        uint clear_bytes = 32u*sizeof(uint) + HierarchyThreshold + 2u*sizeof(uint);
        clear_bytes = std::min(clear_bytes, pagesize);
        constexpr uint vectorWidth = sizeof(uint4);
        clear_bytes = (clear_bytes + vectorWidth - 1) & ~(vectorWidth - 1);
        uint4* write = (uint4*)(data + (pagesize - clear_bytes));
        uint4* end = (uint4*)(data + pagesize);
        const uint4 zero = make_uint4(0, 0, 0, 0);
        while(write < end)
          *write++ = zero;
      }
    };

    // the data used by the allocator
    PTE* _ptes;
    uint* _regions;
    PAGE* _page;
    // Pages [0, _numpages) have initialized PTE/region metadata and are
    // usable. Pages [_numpages, _maxpages) are reserved virtual address space
    // but have neither metadata nor page-data masks initialized. Growth is
    // contiguous, so the high-water mark is the complete initialized-page map.
    uint _numpages;
    uint _maxpages;
    uint _growthpages;
    uint _growlock;
    size_t _memsize;
    uint _pagebasedMutex;
    uint _pagebasedNextTicket;
    uint _pagebasedServing;
    uint _firstFreePageBased;
    uint _firstfreeblock;
    void *_pool;
    int _device = -1;

    /**
     * randInit should create an random offset which can be used
     * as the initial position in a bitfield
     */
    __host__ __device__ inline uint randInit()
    {
      //start with the laneid offset
      return laneid();
    }

    /**
     * randInextspot delivers the next free spot in a bitfield
     * it searches for the next unset bit to the left of spot and
     * returns its offset. if there are no unset bits to the left
     * then it wraps around
     * @param bitfield the bitfield to be searched for
     * @param spot the spot from which to search to the left
     * @param spots number of bits that can be used
     * @return next free spot in the bitfield
     */
    __host__ __device__ inline uint nextspot(uint bitfield, uint spot, uint spots)
    {
      // spots == 32 is the largest hierarchy (a full 32-bit segment map). In
      // that case the wrap rotation below shifts a 32-bit value by 32, which is
      // undefined behaviour, so use a 64-bit intermediate. For smaller fields
      // the 32-bit path is equivalent.
      uint freebits;
      if(spots == 32)
      {
        uint64_t bits = bitfield;
        bits = (bits >> (spot + 1)) | (bits << (31 - spot));
        bits &= 0xFFFFFFFFu;
        freebits = (uint)~bits;
      }
      else
      {
        uint bits = (bitfield >> (spot + 1)) |
                    (bitfield << (spots - (spot + 1)));
        bits &= (1u << spots) - 1;
        freebits = (~bits) & ((1u << spots) - 1);
      }
      uint step = SWffs(freebits);
      // no free spot: keep the current position (the caller handles failure)
      return step ? (spot + step) % spots : spot;
    }

    /**
     * usespot marks finds one free spot in the bitfield, marks it and returns its offset
     * @param bitfield pointer to the bitfield to use
     * @param spots overall number of spots the bitfield is responsible for
     * @return if there is a free spot it returns the spot'S offset, otherwise -1
     */
    __host__ __device__ inline int usespot(uint *bitfield, uint spots)
    {
      //get first spot
      uint spot = randInit() % spots;
      for(;;)
      {
        uint mask = 1u << spot;
        uint old = SWatomicOr(bitfield, mask);
        if( (old & mask) == 0)
          return spot;
        // note: SWpopc(old) == spots should be sufficient,
        //but if someone corrupts the memory we end up in an endless loop in here...
        if(SWpopc(old) >= spots)
          return -1;
        spot = nextspot(old, spot, spots);
      }
    }

    /**
     * addChunkHierarchy finds a free chunk on a page which uses bit fields on the page
     * @param chunksize the chunksize of the page
     * @param fullsegments the number of full segments on the page (a 32 bits on the page)
     * @param additional_chunks the number of additional chunks in last segment (less than 32 bits on the page)
     * @param page the page to use
     * @return pointer to a free chunk on the page, 0 if we were unable to obtain a free chunk
     */
    __host__ __device__ inline void* addChunkHierarchy(uint chunksize, uint fullsegments, uint additional_chunks, uint page)
    {
      uint segments = fullsegments + (additional_chunks > 0 ? 1 : 0);
      uint spot = randInit() % segments;
      uint mask = SWatomicLoad(&_ptes[page].bitmask);
      if((mask & (1u << spot)) != 0)
        spot = nextspot(mask, spot, segments);
      uint tries = segments - SWpopc(mask);
      uint* onpagemasks = (uint*)(_page[page].data + chunksize*(fullsegments*32 + additional_chunks));
      for(uint i = 0; i < tries; ++i)
      {
        int hspot = usespot(onpagemasks + spot, spot < fullsegments ? 32 : additional_chunks);
        if(hspot != -1)
          return _page[page].data + (32*spot + hspot)*chunksize;
        else
          SWatomicOr((uint*)&_ptes[page].bitmask, 1u << spot);
        spot = nextspot(mask, spot, segments);
      }
      return 0;
    }

    /**
     * addChunkNoHierarchy finds a free chunk on a page which uses the bit fields of the pte only
     * @param chunksize the chunksize of the page
     * @param page the page to use
     * @param spots the number of chunks which fit on the page
     * @return pointer to a free chunk on the page, 0 if we were unable to obtain a free chunk
     */
    __host__ __device__ inline void* addChunkNoHierarchy(uint chunksize, uint page, uint spots)
    {
      int spot = usespot((uint*)&_ptes[page].bitmask, spots);
      if(spot == -1)
        return 0; //that should be impossible :)
      return _page[page].data + spot*chunksize;
    }

    /**
     * resetPageIfEmpty resets an empty page under the page-fill lock.
     * A failed allocation probe can race with the last free and leave the page
     * with count 0 but a non-zero chunksize; both the free path and the failed
     * probe path call this helper.
     */
    __host__ __device__ inline void resetPageIfEmpty(uint page)
    {
      // The count field doubles as the page lock. An allocation may observe
      // chunksize == 0 while the lock is held and reformat the page before the
      // lock is released; in that case the page is empty again after unlocking,
      // so retry the reset.
      for(uint attempt = 0; attempt < 8; ++attempt)
      {
        uint old = SWatomicCAS((uint*)&_ptes[page].count, 0u, pagesize);
        if(old != 0)
          return;
        _page[page].init();
        _ptes[page].chunksize = 0;
        SWthreadfence_system();
        SWatomicSub((uint*)&_ptes[page].count, pagesize);
        if(SWatomicLoad(&_ptes[page].count) == 0u &&
           SWatomicLoad(&_ptes[page].chunksize) != 0u)
          continue;
        return;
      }
    }

    /**
     * tryUsePage tries to use the page for the allocation request
     * @param page the page to use
     * @param chunksize the chunksize of the page
     * @return pointer to a free chunk on the page, 0 if we were unable to obtain a free chunk
     */
    __host__ __device__ inline void* tryUsePage(uint page, uint chunksize)
    {
      void* chunk_ptr = NULL;
      // Reserve one fill slot with a CAS loop. The count field doubles as the
      // page-format/reset lock (set to pagesize), so a blind atomicAdd can
      // race with a formatter/resetter and lose or corrupt the reservation.
      uint filllevel = 0;
      for(;;)
      {
        const uint count = SWatomicLoad((uint*)&_ptes[page].count);
        if(count >= pagesize)
          return NULL;
        if(SWatomicLoad(&_ptes[page].chunksize) !=
           static_cast<chunk_size_t>(chunksize))
          return NULL;
        const uint old = SWatomicCAS((uint*)&_ptes[page].count,
                                     count, count + 1u);
        if(old == count)
        {
          filllevel = count;
          break;
        }
      }
      // A page reset/format cannot run while our reservation is held, but
      // recheck the format in case a previous operation completed between the
      // initial probe and the successful CAS.
      if(SWatomicLoad(&_ptes[page].chunksize) !=
         static_cast<chunk_size_t>(chunksize))
      {
        SWatomicSub((uint*)&_ptes[page].count, 1u);
        if(resetfreedpages)
          resetPageIfEmpty(page);
        return NULL;
      }
      //recheck chunk size (it could be that the page got freed in the meanwhile...)
      if(!resetfreedpages || SWatomicLoad(&_ptes[page].chunksize) == chunksize)
      {
        if(chunksize <= HierarchyThreshold)
        {
          //more chunks than can be covered by the pte's single bitfield can be used
          uint segmentsize = chunksize*32 + sizeof(uint);
          uint fullsegments = 0;
          uint additional_chunks = 0;
          fullsegments = pagesize / segmentsize;
          additional_chunks = std::max(0u,(int)pagesize - (int)fullsegments*segmentsize - (int)sizeof(uint))/chunksize;
          if(filllevel < fullsegments * 32 + additional_chunks)
            chunk_ptr = addChunkHierarchy(chunksize, fullsegments, additional_chunks, page);
        }
        else
        {
          uint chunksinpage = std::min(pagesize / chunksize, 32u);
          if(filllevel < chunksinpage)
            chunk_ptr = addChunkNoHierarchy(chunksize, page, chunksinpage);
        }
      }

      //this one is full/not usable
      if(chunk_ptr == NULL)
      {
        SWatomicSub((uint*)&(_ptes[page].count), 1u);
        // A failed probe may have raced with the last free; if it left the
        // page empty, perform the same reset check as the free path.
        if(resetfreedpages)
          resetPageIfEmpty(page);
      }

      return chunk_ptr;
    }

    /**
     * Format a previously unused page and allocate its first chunk while the
     * count lock is still held. This prevents publishing a page with
     * chunksize set but count zero, which would be indistinguishable from a
     * safely empty page to concurrent allocators.
     */
    __host__ __device__ inline void* formatPageAndAllocate(uint page, uint chunksize)
    {
      _page[page].init();
      void* chunk_ptr = 0;
      if(chunksize <= HierarchyThreshold)
      {
        uint segmentsize = chunksize*32 + sizeof(uint);
        uint fullsegments = pagesize / segmentsize;
        uint additional_chunks =
            std::max(0,(int)(pagesize - fullsegments*segmentsize) - (int)sizeof(uint))/chunksize;
        chunk_ptr = addChunkHierarchy(chunksize, fullsegments, additional_chunks, page);
      }
      else
      {
        uint chunksinpage = std::min(pagesize / chunksize, 32u);
        chunk_ptr = addChunkNoHierarchy(chunksize, page, chunksinpage);
      }

      if(chunk_ptr != 0)
      {
        SWatomicExch(&_ptes[page].chunksize, static_cast<chunk_size_t>(chunksize));
        SWthreadfence_system();
        SWatomicExch((uint*)&_ptes[page].count, 1u);
        return chunk_ptr;
      }

      // Leave a truly empty page if formatting a fresh page failed.
      _page[page].init();
      SWatomicExch((uint*)&_ptes[page].bitmask, 0u);
      SWatomicExch(&_ptes[page].chunksize, chunk_size_t(0));
      SWthreadfence_system();
      SWatomicExch((uint*)&_ptes[page].count, 0u);
      return 0;
    }

    /**
     * Number of contiguous pages whose PTE/region metadata is initialized.
     */
    __host__ __device__ inline uint activePages() const
    {
      return SWatomicLoad((uint*)&_numpages);
    }

    enum class GrowResult
    {
      Grown,
      AtCapacity,
      Contended
    };

    static constexpr uint maxGrowthSpins = 256;

    __host__ __device__ static void growthBackoff(uint spin)
    {
#if defined(__CUDA_ARCH__)
      const unsigned ns = spin < 8 ? (1u << spin) : 256u;
      __nanosleep(ns);
#else
      (void)spin;
      std::this_thread::yield();
#endif
    }

    /**
     * Activate reserved arena pages. The default growth quantum is used unless
     * minpages requires a larger step. PTE/region metadata was zeroed eagerly
     * during construction, so growth only advances the active high-water mark.
     * Page data and page mask areas remain untouched; PAGE::init() runs when a
     * page is first used for chunked allocation.
     */
    __host__ __device__ GrowResult growArena(uint minpages = 0)
    {
      if(activePages() >= _maxpages)
        return GrowResult::AtCapacity;
      if(SWatomicCAS((uint*)&_growlock, 0u, 1u) != 0u)
        return GrowResult::Contended;
      uint start = SWatomicLoad((uint*)&_numpages);
      if(start >= _maxpages)
      {
        SWatomicExch((uint*)&_growlock, 0u);
        return GrowResult::AtCapacity;
      }
      uint quantum = _growthpages != 0 ? _growthpages : regionsize;
      if(minpages > quantum)
        quantum = minpages;
      uint remaining = _maxpages - start;
      if(quantum > remaining)
        quantum = remaining;
      uint end = start + quantum;
      if(end <= start)
      {
        SWatomicExch((uint*)&_growlock, 0u);
        return GrowResult::AtCapacity;
      }
      SWthreadfence_system();
      SWatomicExch((uint*)&_numpages, end);
      SWatomicMax((uint*)&_firstFreePageBased, end - 1);
      SWatomicExch((uint*)&_growlock, 0u);
      return GrowResult::Grown;
    }

    /**
     * allocChunked tries to allocate the demanded number of bytes on one of the pages
     * @param bytes the number of bytes to allocate
     * @return pointer to a free chunk on a page, 0 if we were unable to obtain a free chunk
     */
    __host__ __device__ void* allocChunked(uint bytes)
    {
      uint pagesperblock = _maxpages/accessblocks;
      uint active = activePages();
#if defined(__CUDA_ARCH__)
      uint reloff = warpSize*bytes / pagesize;
#else
      // nvcc defines __CUDACC__ in the host pass too, where the CUDA
      // device-builtin warpSize is not a resolvable host symbol. The host
      // path only needs the warp width as a hash constant.
      uint reloff = 32u*bytes / pagesize;
#endif
      uint startpage = (bytes*hashingK + hashingDistMP*smid() + (hashingDistWP+hashingDistWPRel*reloff)*warpid() ) % pagesperblock;
      uint maxchunksize = std::min(pagesize,std::max(wastefactor*bytes, static_cast<uint>(minChunkSize1)));
      uint startblock = SWatomicLoad(&_firstfreeblock);
      uint ptetry = startpage + startblock*pagesperblock;
      uint checklevel = regionsize*3/4;
      for(uint finder = 0; finder < 2; ++finder)
      {
        for(uint b = startblock; b < accessblocks; ++b)
        {
          uint blockend = std::min((b+1)*pagesperblock, active);
          while(ptetry < blockend)
          {
            uint region = ptetry/regionsize;
            uint regionfilllevel = SWatomicLoad(_regions + region);
            if(regionfilllevel < checklevel )
            {
              uint regionend = std::min((region+1)*regionsize, active);
              for( ; ptetry < regionend; ++ptetry)
              {
                chunk_size_t chunksize = SWatomicLoad(&_ptes[ptetry].chunksize);
                if(chunksize >= bytes && chunksize <= maxchunksize && chunksize < pagesize)
                {
                  void * res = tryUsePage(ptetry, static_cast<uint>(chunksize));
                  if(res != 0)  return res;
                }
                else if(chunksize == 0 &&
                        SWatomicLoad(&_ptes[ptetry].count) == 0u)
                {
                  // Reserve the page with the count lock, initialize its mask
                  // area, and allocate the first chunk before publishing it as
                  // an active page. This avoids an empty-but-formatted page
                  // state that is ambiguous with a safely reusable page.
                  uint oldcount = SWatomicCAS((uint*)&_ptes[ptetry].count, 0u, pagesize);
                  if(oldcount == 0u)
                  {
                    uint new_chunksize = std::max(bytes, static_cast<uint>(minChunkSize1));
                    uint check = SWatomicLoad(&_ptes[ptetry].chunksize);
                    if(check == 0u)
                    {
                      void * res = formatPageAndAllocate(ptetry, new_chunksize);
                      if(res != 0)  return res;
                    }
                    else
                    {
                      SWatomicSub((uint*)&_ptes[ptetry].count, pagesize);
                    }
                  }
                }
              }
              //could not alloc in region, tell that
              if(regionfilllevel + 1 <= regionsize)
                SWatomicMax((uint*)(_regions + region), regionfilllevel+1);
            }
            else
              ptetry += regionsize;
              //ptetry = (region+1)*regionsize;
          }
          //randomize the thread writing the info
          //if(warpid() + laneid() == 0)
          if(b > startblock)
            SWatomicExch(&_firstfreeblock, b);
        }

        //we are really full :/ so lets search every page for a spot!
        startblock = 0;
        checklevel = regionsize + 1;
        ptetry = 0;
      }
      return 0;
    }

    /**
     * deallocChunked frees the chunk on the page and updates all data accordingly
     * @param mem pointer to the chunk
     * @param page the page the chunk is on
     * @param chunksize the chunksize used for the page
     */
    __host__ __device__ void deallocChunked(void* mem, uint page, uint chunksize)
    {
      uint inpage_offset = ((char*)mem - _page[page].data);
      if(chunksize <= HierarchyThreshold)
      {
        //one more level in hierarchy
        uint segmentsize = chunksize*32 + sizeof(uint);
        uint fullsegments = pagesize / segmentsize;
        uint additional_chunks = std::max(0,(int)(pagesize - fullsegments*segmentsize) - (int)sizeof(uint))/chunksize;
        uint segment = inpage_offset / (chunksize*32);
        uint withinsegment = (inpage_offset - segment*(chunksize*32))/chunksize;
        //mark it as free
        uint* onpagemasks = (uint*)(_page[page].data + chunksize*(fullsegments*32 + additional_chunks));
        uint old = SWatomicAnd(onpagemasks + segment, ~(1u << withinsegment));

        // always do this, since it might fail due to a race-condition with addChunkHierarchy
        SWatomicAnd((uint*)&_ptes[page].bitmask, ~(1u << segment));
      }
      else
      {
        uint segment = inpage_offset / chunksize;
        SWatomicAnd((uint*)&_ptes[page].bitmask, ~(1u << segment));
      }
      //reduce filllevel as free
      uint oldfilllevel = SWatomicSub((uint*)&_ptes[page].count, 1u);


      if(resetfreedpages)
      {
        // If this free left the page empty, try to lock and reset it. If a
        // concurrent probe temporarily raised the count, that probe's failure
        // path performs the same check.
        resetPageIfEmpty(page);
      }

      //meta information counters ... should not be changed by too many threads, so..
      if(oldfilllevel == pagesize / 2 / chunksize)
      {
        uint region = page / regionsize;
        SWatomicExch(_regions + region, 0u);
        uint block = region * regionsize * accessblocks / _maxpages ;
        if(warpid() + laneid() == 0)
          SWatomicMin((uint*)&_firstfreeblock, block);
      }
    }

    /**
     * markpages marks a fixed number of pages as used
     * @param startpage first page to mark
     * @param pages number of pages to mark
     * @param bytes number of overall bytes to mark pages for
     * @return true on success, false if one of the pages is not free
     */
    __host__ __device__ bool markpages(uint startpage, uint pages, std::size_t bytes)
    {
      int abortPage = -1;
      for(uint trypage = startpage; trypage < startpage + pages; ++trypage)
      {
        // Use the count field as a short page-format lock so a concurrent
        // chunk formatter cannot initialize/use the same page.
        uint oldcount = SWatomicCAS((uint*)&_ptes[trypage].count, 0u, pagesize);
        if(oldcount != 0)
        {
          abortPage = trypage;
          break;
        }
        uint old = SWatomicCAS(&_ptes[trypage].chunksize, chunk_size_t(0), static_cast<chunk_size_t>(bytes));
        if(old != 0)
        {
          SWatomicSub((uint*)&_ptes[trypage].count, pagesize);
          abortPage = trypage;
          break;
        }
      }
      if(abortPage == -1)
      {
        for(uint trypage = startpage; trypage < startpage + pages; ++trypage)
          SWatomicSub((uint*)&_ptes[trypage].count, pagesize);
        return true;
      }
      for(uint trypage = startpage; trypage < abortPage; ++trypage)
      {
        SWatomicCAS(&_ptes[trypage].chunksize, static_cast<chunk_size_t>(bytes), chunk_size_t(0));
        SWatomicSub((uint*)&_ptes[trypage].count, pagesize);
      }
      return false;
    }

    /**
     * allocPageBasedSingleRegion tries to allocate the demanded number of bytes on a continues sequence of pages
     * @param startpage first page to be used
     * @param endpage last page to be used
     * @param bytes number of overall bytes to mark pages for
     * @return pointer to the first page to use, 0 if we were unable to use all the requested pages
     */
    __host__ __device__ void* allocPageBasedSingleRegion(uint startpage, uint endpage, std::size_t bytes)
    {
      const std::size_t pagestoalloc = divup(bytes, static_cast<std::size_t>(pagesize));
      if(pagestoalloc > _maxpages)
        return 0;
      const uint pages = static_cast<uint>(pagestoalloc);
      std::size_t freecount = 0;
      bool left_free = false;
      for(uint search_page = startpage+1; search_page > endpage; )
      {
        --search_page;
        if(SWatomicLoad(&_ptes[search_page].chunksize) == 0)
        {
          if(++freecount == pagestoalloc)
          {
            //try filling it up
            if(markpages(search_page, pages, bytes))
            {
              //mark that we filled up everything up to here
              if(!left_free)
                SWatomicCAS((uint*)&_firstFreePageBased, startpage, search_page - 1);
              return _page[search_page].data;
            }
          }
        }
        else
        {
          left_free = true;
          freecount = 0;
        }
      }
      return 0;
    }

    /**
     * allocPageBasedSingle tries to allocate the demanded number of bytes on a continues sequence of pages
     * @param bytes number of overall bytes to mark pages for
     * @return pointer to the first page to use, 0 if we were unable to use all the requested pages
     * @pre only a single thread of a warp is allowed to call the function concurrently
     */
    __host__ __device__ void* allocPageBasedSingle(std::size_t bytes)
    {
      // Fair ticket lock: under full occupancy a plain test-and-set spinlock
      // can starve a waiter indefinitely. Tickets preserve FIFO service.
      const uint ticket = SWatomicAdd(&_pagebasedNextTicket, 1u);
      uint spins = 0;
      while(SWatomicLoad(&_pagebasedServing) != ticket)
      {
#if defined(__CUDA_ARCH__)
        __nanosleep(spins < 8 ? (1u << spins) : 1024u);
#else
        std::this_thread::yield();
#endif
        ++spins;
      }
      //search for free spot from the back
      uint active = activePages();
      uint spage = SWatomicLoad(&_firstFreePageBased);
      if(spage >= active)
        spage = active - 1;
      void* res = allocPageBasedSingleRegion(spage, 0, bytes);
      if(res == 0)
        //also check the rest of the pages
          res = allocPageBasedSingleRegion(active - 1, spage, bytes);

      // Release the ticket lock.
      SWatomicAdd(&_pagebasedServing, 1u);
      return res;
    }
    /**
     * allocPageBased tries to allocate the demanded number of bytes on a continues sequence of pages
     * @param bytes number of overall bytes to mark pages for
     * @return pointer to the first page to use, 0 if we were unable to use all the requested pages
     */
    __host__ __device__ void* allocPageBased(std::size_t bytes)
    {
      //this is rather slow, but we dont expect that to happen often anyway

      //only one thread per warp can acquire the mutex
      void* res = 0;
      warp_serial
        res = allocPageBasedSingle(bytes);
      return res;
    }

    /**
     * deallocPageBased frees the memory placed on a sequence of pages
     * @param mem pointer to the first page
     * @param page the first page
     * @param bytes the number of bytes to be freed
     */
    __host__ __device__ void deallocPageBased(void* mem, uint page, std::size_t bytes)
    {
        (void)mem;
        const std::size_t pagestoalloc = divup(bytes, static_cast<std::size_t>(pagesize));
        if(pagestoalloc > _maxpages || page > _maxpages - pagestoalloc)
          return;
        const uint pages = static_cast<uint>(pagestoalloc);
        // Page-based allocations do not use the hierarchy masks. Leave them
        // stale here; the first subsequent chunked use formats the page with
        // PAGE::init() under the PTE count lock before publishing a chunk size.
        for(uint p = page; p < page+pages; ++p)
          SWatomicCAS(&_ptes[p].chunksize, static_cast<chunk_size_t>(bytes), chunk_size_t(0));
        SWatomicMax((uint*)&_firstFreePageBased, static_cast<uint>(page+pages-1));
    }


    /**
     * alloc_internal_direct allocates the requested number of bytes via the heap with coalescing disabled
     * @param bytes number of bytes to allocate
     * @return pointer to the allocated memory
     */
    __host__ __device__ void* alloc_internal_direct(std::size_t bytes)
    {
      if(bytes == 0)
        return 0;
      //take care of padding
      bytes = (bytes + dataAlignment - 1) &
          ~(static_cast<std::size_t>(dataAlignment) - 1);
      void* res = (bytes < pagesize)
          ? allocChunked(static_cast<uint>(bytes))
          : allocPageBased(bytes);
      if(res != 0)
        return res;

      // Page-based requests grow by at least the number of pages they need.
      // Chunked requests need at least one fresh page but still use the normal
      // growth quantum to amortize metadata initialization. Concurrent growers
      // publish a larger active range; if one holds the growth lock, back off
      // and retry instead of treating that as an exhausted growth budget.
      const bool pagebased = bytes >= pagesize;
      const std::size_t required = pagebased ? divup(bytes, static_cast<std::size_t>(pagesize)) : 1;
      if(pagebased && required > _maxpages)
        return 0;
      const uint requiredpages = static_cast<uint>(required);

      uint spins = 0;
      for(;;)
      {
        uint before = activePages();
        GrowResult growResult = growArena(requiredpages);
        uint after = activePages();
        res = pagebased ? allocPageBased(bytes) : allocChunked(static_cast<uint>(bytes));
        if(res != 0)
          return res;

        if(growResult == GrowResult::AtCapacity || after >= _maxpages)
          return 0;

        if(growResult == GrowResult::Contended && after == before)
        {
          if(++spins >= maxGrowthSpins)
            return 0;
          growthBackoff(spins);
          continue;
        }

        // A grower made progress or another thread published pages; retry
        // without counting this as contention.
        spins = 0;
      }
    }

    /**
     * dealloc_internal_direct frees the memory regions previously acllocted via the heap with coalescing disabled
     * @param mempointer to the memory region to free
     */
    __host__ __device__ void dealloc_internal_direct(void* mem)
    {
      if(mem == 0)
        return;
      //lets see on which page we are on
      uint page = ((char*)mem - (char*)_page)/pagesize;
      chunk_size_t chunksize = SWatomicLoad(&_ptes[page].chunksize);

      //is the pointer the beginning of a chunk?
      uint inpage_offset = ((char*)mem - _page[page].data);
      uint block = inpage_offset/chunksize;
      uint inblockoffset = inpage_offset - block*chunksize;
      if(inblockoffset != 0)
      {
        uint* counter = (uint*)(_page[page].data + block*chunksize);
        //coalesced mem free
        uint old = SWatomicSub(counter, 1u);
        if(old != 1)
          return;
        mem = (void*) counter;
      }

      if(chunksize < pagesize)
        deallocChunked(mem, page, static_cast<uint>(chunksize));
      else
        deallocPageBased(mem, page, static_cast<std::size_t>(chunksize));
    }

    /**
     * alloc_internal_coalesced combines the memory requests of all threads within a warp and allocates them together
     * idea is based on XMalloc: A Scalable Lock-free Dynamic Memory Allocator for Many-core Machines
     * doi: 10.1109/CIT.2010.206
     * @param bytes number of bytes to allocate
     * @return pointer to the allocated memory
     */
    __device__ void* alloc_internal_coalesced(uint bytes)
    {
      // Identify the participating threads at the beginning of this function.
      const uint mask = __activemask();
      const uint lane = cu_managed::detail::laneid();

      // Take care of padding.
      bytes = (bytes + dataAlignment - 1) & ~(dataAlignment - 1);

      const bool coalescible = bytes > 0 && bytes < (pagesize / 32);
      const uint coalescibleMask = __ballot_sync(mask, coalescible);
      const uint threadcount = __popc(coalescibleMask);

      uint myoffset = 0;
      uint req_size = bytes;
      uint leader = 0;
      const bool can_use_coalescing = coalescible && threadcount > 1;

      if (threadcount > 1)
      {
        // Compute offsets entirely within the warp. Lanes with non-coalescible
        // requests contribute zero bytes; the first coalescible lane owns the
        // 16-byte header and allocates the combined block.
        leader = static_cast<uint>(__ffs(coalescibleMask) - 1);
        if (mask == 0xffffffffu)
        {
          const uint weight = coalescible ? bytes : 0;
          uint scan = weight;
          #pragma unroll
          for (int offset = 1; offset < 32; offset <<= 1)
          {
            const uint upstream = __shfl_up_sync(0xffffffffu, scan, offset);
            if (lane >= static_cast<uint>(offset))
              scan += upstream;
          }
          myoffset = 16 + scan - weight;
          const uint total = __shfl_sync(0xffffffffu, scan, 31);
          if (can_use_coalescing)
            req_size = (myoffset == 16) ? (16 + total) : 0;
        }
        else
        {
          uint prefix = 16;
          uint total = 16;
          for (uint bits = coalescibleMask; bits != 0; bits &= bits - 1)
          {
            const int src = __ffs(bits) - 1;
            const uint value = __shfl_sync(mask, bytes, src);
            if (lane > static_cast<uint>(src))
              prefix += value;
            total += value;
          }
          myoffset = prefix;
          if (can_use_coalescing)
            req_size = (myoffset == 16) ? total : 0;
        }
      }

      char* myalloc = (char*)alloc_internal_direct(req_size);
      if (req_size && can_use_coalescing && myalloc != 0)
        *(uint*)myalloc = threadcount;

      void* myres = myalloc;
      if (threadcount > 1)
      {
        __threadfence_block();
#if __CUDA_ARCH__ >= 700
        __syncwarp(mask);
#endif
        unsigned long long base =
            reinterpret_cast<unsigned long long>(myalloc);
        base = __shfl_sync(mask, base, leader);
        char* coalescedBase = reinterpret_cast<char*>(base);
        if (can_use_coalescing)
          myres = coalescedBase ? coalescedBase + myoffset : 0;
      }
      return myres;
    }

    /**
     * dealloc_internal_coalesced frees the memory regions previously acllocted via alloc_internal<true>
     * @param mempointer to the memory region to free
     */
    __device__ void dealloc_internal_coalesced(void* mem)
    {
      if(mem == 0)
        return;
      //lets see on which page we are on
      uint page = ((char*)mem - (char*)_page)/pagesize;
      chunk_size_t chunksize = SWatomicLoad(&_ptes[page].chunksize);

      //is the pointer the beginning of a chunk?
      uint inpage_offset = ((char*)mem - _page[page].data);
      uint block = inpage_offset/chunksize;
      uint inblockoffset = inpage_offset - block*chunksize;
      if(inblockoffset != 0)
      {
        uint* counter = (uint*)(_page[page].data + block*chunksize);
        //coalesced mem free
        uint old = SWatomicSub(counter, 1u);
        if(old != 1)
          return;
        mem = (void*) counter;
      }

      if(chunksize < pagesize)
        deallocChunked(mem, page, static_cast<uint>(chunksize));
      else
        deallocPageBased(mem, page, static_cast<std::size_t>(chunksize));
    }


  public:

    /**
     * init inits the heap data structures
     * the init method must be called before the heap can be used. the method can be called
     * with an arbitrary number of threads, which will increase the inits efficiency
     * @param memory pointer to the managed arena
     * @param memsize number of usable bytes initially activated
     * @param maxmemsize upper bound of the managed arena
     */
    __device__ void init(void* memory, size_t memsize, size_t maxmemsize)
    {
      uint linid = threadIdx.x + blockDim.x*(threadIdx.y + threadIdx.z*blockDim.y);
      uint threads = blockDim.x*blockDim.y*blockDim.z;
      uint linblockid = blockIdx.x + gridDim.x*(blockIdx.y + blockIdx.z*gridDim.y);
      uint blocks =  gridDim.x*gridDim.y*gridDim.z;
      linid = linid + linblockid*threads;

      const unsigned long long bytesperregion =
          static_cast<unsigned long long>(regionsize) * (sizeof(PTE) + pagesize) + sizeof(uint);
      uint maxregions = static_cast<uint>(static_cast<unsigned long long>(maxmemsize) / bytesperregion);
      uint maxpages = maxregions * regionsize;
      uint initialregions = static_cast<uint>(static_cast<unsigned long long>(memsize) / bytesperregion);
      initialregions = std::min(initialregions, maxregions);
      uint initialpages = std::min(initialregions * regionsize, maxpages);

      PAGE* page = (PAGE*)(memory);
      //sec check for alignment
      PointerEquivalent alignmentstatus = ((PointerEquivalent)page) & (dataAlignment -1);
      if(alignmentstatus != 0)
      {
        page =(PAGE*)(((PointerEquivalent)page) + dataAlignment - alignmentstatus);
        if(linid == 0) printf("Heap Warning: memory to use not 16 byte aligned...\n");
      }
      PTE* ptes = (PTE*)(page + maxpages);
      uint* regions = (uint*)(ptes + maxpages);
      //sec check for mem size
      while(maxregions > 0 &&
            (void*)(regions + maxregions) > (((char*)memory) + maxmemsize))
      {
        --maxregions;
        maxpages = maxregions * regionsize;
        initialregions = std::min(initialregions, maxregions);
        initialpages = std::min(initialpages, maxpages);
        ptes = (PTE*)(page + maxpages);
        regions = (uint*)(ptes + maxpages);
        if(linid == 0) printf("Heap Warning: needed to reduce number of regions to stay within memory limit\n");
      }
      //if(linid == 0) printf("Heap info: wasting %d bytes\n",(((POINTEREQUIVALENT)memory) + maxmemsize) - (POINTEREQUIVALENT)(regions + maxregions));

      threads = threads*blocks;

      // Zero all PTE and region metadata eagerly. This is small compared with
      // the page data and lets growth publish a new high-water mark without a
      // serial per-page initialization loop. Page data and hierarchy masks stay
      // untouched until first use.
      for(uint i = linid; i < maxpages; i+= threads)
        ptes[i].init();
      for(uint i = linid; i < maxregions; i+= threads)
        regions[i] = 0;

      if(linid == 0)
      {
        _memsize = maxmemsize;
        _numpages = initialpages;
        _maxpages = maxpages;
        _growthpages = initialpages;
        _growlock = 0;
        _ptes = ptes;
        _page = page;
        _regions = regions;
        _firstfreeblock = 0;
        _pagebasedMutex = 0;
        _pagebasedNextTicket = 0;
        _pagebasedServing = 0;
        _firstFreePageBased = initialpages-1;
        _pool = memory;

        if( (char*) (_page+maxpages) > (char*)(memory) + maxmemsize)
          printf("error in heap alloc: maxpages too high\n");
      }
    }

    /** counts how many elements of a size fit inside a given page
     *
     * Examines a (potentially already used) page to find how many elements
     * of size chunksize still fit on the page. This includes hierarchically
     * organized pages and empty pages. The algorithm determines the number
     * of chunks in the page in a manner similar to the allocation algorithm
     * of CreationPolicies::Scatter.
     *
     * @param page the number of the page to examine. The page needs to be
     *        formatted with a chunksize and potentially a hierarchy.
     * @param chunksize the size of element that should be placed inside the
     *        page. This size must be appropriate to the formatting of the
     *        page.
     */
    __device__ unsigned countFreeChunksInPage(uint32_t page, uint32_t chunksize){
      uint32_t filledChunks = SWatomicLoad(&_ptes[page].count);
      if(chunksize <= HierarchyThreshold)
      {
        uint32_t segmentsize = chunksize*32 + sizeof(uint32_t); //each segment can hold 32 2nd-level chunks
        uint32_t fullsegments = pagesize / segmentsize; //there might be space for more than 32 segments with 32 2nd-level chunks
        uint32_t additional_chunks = std::max(0u,(int)pagesize - (int)fullsegments*segmentsize - (int)sizeof(uint32_t))/chunksize;
        uint32_t level2Chunks = fullsegments * 32 + additional_chunks;

        //if(filledChunks > 0 || __popc(_ptes[page].bitmask) != 0){
        //  uint32_t freeChunks = level2Chunks-filledChunks;
        //  uint* onpagemasks = (uint*)(_page[page].data + chunksize*(fullsegments*32 + additional_chunks));
        //  printf("Page: %u chunksize: %u  segmentsize: %u  additionalchunks: %u  chunksInPage: %u  filledChunks: %u  freeChunks %u  _ptes.bitmask: %X  onPageMasks(%u): %X %X %X %X %X %X %X %X\n",
        //      page, _ptes[page].chunksize, segmentsize, additional_chunks, level2Chunks, filledChunks, freeChunks, _ptes[page].bitmask, fullsegments+1,
        //      onpagemasks[0],
        //      onpagemasks[1],
        //      onpagemasks[2],
        //      onpagemasks[3],
        //      onpagemasks[4],
        //      onpagemasks[5],
        //      onpagemasks[6],
        //      onpagemasks[7]
        //      );
        //}
        return level2Chunks - filledChunks;
      }else{
        uint32_t chunksinpage = std::min(pagesize / chunksize, 32u); //without hierarchy, there can not be more than 32 chunks
        return chunksinpage - filledChunks;
      }
    }

    /** counts the number of available slots inside the heap
     *
     * Searches the heap for all possible locations of an element with size
     * slotSize. The used traversal algorithms are similar to the allocation
     * strategy of CreationPolicies::Scatter, to ensure comparable results.
     * There are 3 different algorithms, based on the size of the requested
     * slot: 1 slot spans over multiple pages, 1 slot fits in one chunk
     * within a page, 1 slot fits in a fraction of a chunk.
     *
     * @param slotSize the amount of bytes that a single slot accounts for
     * @param gid the id of the thread. this id does not have to correspond
     *        with threadId.x, but there must be a continuous range of ids
     *        beginning from 0.
     * @param stride the stride should be equal to the number of different
     *        gids (and therefore of value max(gid)-1)
     */
    __device__ unsigned getAvailableSlotsDeviceFunction(size_t slotSize, int gid, int stride)
    {
      unsigned slotcount = 0;
      uint active = activePages();
      if(slotSize < pagesize){ // multiple slots per page
        for(uint32_t currentpage = gid; currentpage < active; currentpage += stride){
          uint32_t maxchunksize = std::min(pagesize, std::max(static_cast<uint32_t>(minChunkSize1), wastefactor*(uint32_t)slotSize));
          uint32_t region = currentpage/regionsize;
          uint32_t regionfilllevel = SWatomicLoad(_regions + region);

          chunk_size_t chunksize = SWatomicLoad(&_ptes[currentpage].chunksize);
          if(chunksize >= slotSize && chunksize <= maxchunksize){ //how many chunks left? (each chunk is big enough)
            slotcount += countFreeChunksInPage(currentpage, static_cast<uint32_t>(chunksize));
          }else if(chunksize == 0){
            const uint32_t new_chunksize = max((uint32_t)slotSize, static_cast<uint32_t>(minChunkSize1)); //ensure minimum chunk size
            slotcount += countFreeChunksInPage(currentpage, new_chunksize); //how many chunks fit in one page?
          }else{
            continue; //the chunks on this page are too small for the request :(
          }
        }
      }else{ // 1 slot needs multiple pages
        if(gid > 0) return 0; //do this serially
        const std::size_t pagestoalloc = divup(slotSize, static_cast<std::size_t>(pagesize));
        std::size_t freecount = 0;
        for(uint32_t currentpage = active; currentpage > 0;){ //this already includes all superblocks
          --currentpage;
          if(SWatomicLoad(&_ptes[currentpage].chunksize) == 0){
            if(++freecount == pagestoalloc){
              freecount = 0;
              ++slotcount;
            }
          }else{ // the sequence of free pages was interrupted
            freecount = 0;
          }
        }
      }
      return slotcount;
    }

    /** Count the number of free bytes in the heap
     *
     * Traverses the heap similarly to getAvailableSlotsDeviceFunction and
     * accumulates the remaining memory. The result is theoretical and might
     * not be fully allocatable due to fragmentation.
     */
    __device__ size_t getAvailableBytesDeviceFunction(int gid, int stride)
    {
      size_t bytecount = 0;
      uint active = activePages();
      for(uint32_t currentpage = gid; currentpage < active; currentpage += stride){
        chunk_size_t chunksize = SWatomicLoad(&_ptes[currentpage].chunksize);
        if(chunksize == 0){
          bytecount += pagesize;
        }else if(chunksize < pagesize){
          bytecount += static_cast<size_t>(countFreeChunksInPage(
              currentpage, static_cast<uint32_t>(chunksize))) * chunksize;
        }
      }
      return bytecount;
    }
  };

  /**
   * global init heap method
   */
  template<uint pagesize, uint accessblocks, uint regionsize, uint wastefactor,  bool use_coalescing, bool resetfreedpages, class Config>
  __global__ void initHeapKernel(ManagedHeap<pagesize, accessblocks, regionsize, wastefactor, use_coalescing, resetfreedpages, Config>* heap, void* heapmem, size_t memsize, size_t maxmemsize)
  {
    heap->init(heapmem, memsize, maxmemsize);
  }

  template<uint pagesize, uint accessblocks, uint regionsize, uint wastefactor,  bool use_coalescing, bool resetfreedpages, class Config>
  __host__ ManagedHeap<pagesize,accessblocks,regionsize,wastefactor,use_coalescing,resetfreedpages,Config>*
  ManagedHeap<pagesize,accessblocks,regionsize,wastefactor,use_coalescing,resetfreedpages,Config>::create(
      size_t memsize, size_t maxmemsize)
  {
    return new ManagedHeap(memsize, maxmemsize);
  }

  template<uint pagesize, uint accessblocks, uint regionsize, uint wastefactor,  bool use_coalescing, bool resetfreedpages, class Config>
  __host__ ManagedHeap<pagesize,accessblocks,regionsize,wastefactor,use_coalescing,resetfreedpages,Config>::ManagedHeap(size_t memsize, size_t maxmemsize)
  {
    if(maxmemsize == 0)
      maxmemsize = memsize;
    if(maxmemsize < memsize)
      throw CUDA::error("ManagedHeap: maxmemsize must be at least memsize");

    // Both sizes must yield at least one metadata region and at least one page
    // per access block. They are runtime values, so this cannot be a
    // static_assert.
    const size_t bytesperregion =
        static_cast<size_t>(regionsize) * (sizeof(PTE) + pagesize) + sizeof(uint);
    const size_t maxregions = maxmemsize / bytesperregion;
    const size_t maxpages = maxregions * regionsize;
    if(maxregions == 0 || maxpages < accessblocks)
      throw CUDA::error("ManagedHeap: maxmemsize is too small; it does not "
                        "yield a region with at least accessblocks pages");
    const size_t initialregions = memsize / bytesperregion;
    const size_t initialpages = std::min(initialregions * regionsize, maxpages);
    if(initialregions == 0 || initialpages < accessblocks)
      throw CUDA::error("ManagedHeap: memsize is too small; it does not yield "
                        "a region with at least accessblocks pages");

    int device = 0;
    CUDA_CHECKED_CALL(cudaGetDevice(&device));
    _device = device;

    void* pool;
    CUDA_CHECKED_CALL(cudaMallocManaged(&pool, maxmemsize));
    initHeapKernel<<<1,256>>>(this, pool, memsize, maxmemsize);
    CUDA_CHECKED_CALL(cudaDeviceSynchronize());
  }

  template<uint pagesize, uint accessblocks, uint regionsize, uint wastefactor,  bool use_coalescing, bool resetfreedpages, class Config>
  __host__ bool ManagedHeap<pagesize,accessblocks,regionsize,wastefactor,use_coalescing,resetfreedpages,Config>::grow()
  {
    return growArena() == GrowResult::Grown;
  }

  template<uint pagesize, uint accessblocks, uint regionsize, uint wastefactor,  bool use_coalescing, bool resetfreedpages, class Config>
  __host__ ManagedHeap<pagesize,accessblocks,regionsize,wastefactor,use_coalescing,resetfreedpages,Config>::~ManagedHeap()
  {
    cudaFree(_pool);
  }

  template<uint pagesize, uint accessblocks, uint regionsize, uint wastefactor, bool use_coalescing, bool resetfreedpages, class Config>
  __host__ __device__ void* ManagedHeap<pagesize,accessblocks,regionsize,wastefactor,use_coalescing,resetfreedpages,Config>::alloc(std::size_t bytes)
  {
    // Without large-allocation mode the PTE stores a 32-bit chunk size, so one
    // request is limited to UINT32_MAX bytes. Large-allocation mode widens the
    // PTE and allows the page-based paths to handle larger requests.
    if(!Config::large_allocations && bytes > static_cast<std::size_t>(UINT32_MAX))
      return nullptr;
#if __CUDA_ARCH__
    if(use_coalescing && bytes <= static_cast<std::size_t>(UINT32_MAX))
      return alloc_internal_coalesced(static_cast<uint>(bytes));
#endif
    return alloc_internal_direct(bytes);
  }

  template<uint pagesize, uint accessblocks, uint regionsize, uint wastefactor,  bool use_coalescing, bool resetfreedpages, class Config>
  __host__ __device__ void ManagedHeap<pagesize,accessblocks,regionsize,wastefactor,use_coalescing,resetfreedpages,Config>::dealloc(void* mem)
  {
#if __CUDA_ARCH__
    if(use_coalescing)
      dealloc_internal_coalesced(mem);
    else
#endif
      dealloc_internal_direct(mem);
  }

  template<uint pagesize, uint accessblocks, uint regionsize, uint wastefactor,  bool use_coalescing, bool resetfreedpages, class Config>
  __global__ void getAvailableSlotsKernel(ManagedHeap<pagesize, accessblocks, regionsize, wastefactor, use_coalescing, resetfreedpages, Config>* heap, size_t slotSize, unsigned* slots){
    int gid       = threadIdx.x + blockIdx.x*blockDim.x;
    int nWorker   = gridDim.x * blockDim.x;
    unsigned temp = heap->getAvailableSlotsDeviceFunction(slotSize, gid, nWorker);
    if(temp) SWatomicAdd(slots, temp);
  }

  template<uint pagesize, uint accessblocks, uint regionsize, uint wastefactor, bool use_coalescing, bool resetfreedpages, class Config>
  __global__ void getAvailableBytesKernel(ManagedHeap<pagesize, accessblocks, regionsize, wastefactor, use_coalescing, resetfreedpages, Config>* heap, size_t* bytes){
    int gid     = threadIdx.x + blockIdx.x*blockDim.x;
    int nWorker = gridDim.x * blockDim.x;
    size_t temp = heap->getAvailableBytesDeviceFunction(gid, nWorker);
    if(temp) SWatomicAdd((unsigned long long*)bytes, (unsigned long long)temp);
  }

  template<uint pagesize, uint accessblocks, uint regionsize, uint wastefactor, bool use_coalescing, bool resetfreedpages, class Config>
  __host__ unsigned ManagedHeap<pagesize,accessblocks,regionsize,wastefactor,use_coalescing,resetfreedpages,Config>::getAvailableSlots(size_t const slotSize){
    unsigned h_slots = 0;
    unsigned* d_slots;
    CUDA_CHECKED_CALL(cudaMalloc((void**) &d_slots, sizeof(unsigned)));
    CUDA_CHECKED_CALL(cudaMemcpy(d_slots, &h_slots, sizeof(unsigned), cudaMemcpyHostToDevice));

    getAvailableSlotsKernel<<<64,256>>>(this,slotSize, d_slots);
    CUDA_CHECKED_CALL(cudaDeviceSynchronize());
    CUDA_CHECK_ERROR();

    CUDA_CHECKED_CALL(cudaMemcpy(&h_slots, d_slots, sizeof(unsigned), cudaMemcpyDeviceToHost));
    cudaFree(d_slots);
    return h_slots;
  }

  template<uint pagesize, uint accessblocks, uint regionsize, uint wastefactor, bool use_coalescing, bool resetfreedpages, class Config>
  __host__ size_t ManagedHeap<pagesize,accessblocks,regionsize,wastefactor,use_coalescing,resetfreedpages,Config>::getAvailableBytes(){
    size_t h_bytes = 0;
    size_t* d_bytes;
    CUDA_CHECKED_CALL(cudaMalloc((void**) &d_bytes, sizeof(size_t)));
    CUDA_CHECKED_CALL(cudaMemcpy(d_bytes, &h_bytes, sizeof(size_t), cudaMemcpyHostToDevice));

    getAvailableBytesKernel<<<64,256>>>(this, d_bytes);
    CUDA_CHECKED_CALL(cudaDeviceSynchronize());
    CUDA_CHECK_ERROR();

    CUDA_CHECKED_CALL(cudaMemcpy(&h_bytes, d_bytes, sizeof(size_t), cudaMemcpyDeviceToHost));
    cudaFree(d_bytes);
    return h_bytes;
  }
} // namespace detail
} // namespace cu_managed

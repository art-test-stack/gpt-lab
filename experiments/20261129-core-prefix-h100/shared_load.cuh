// Included inside the pinned FlashAttention namespace.
__forceinline__ __device__ int core_physical(const int* prompt, const int* answer, int i) {
    return i < prompt[1] ? prompt[0] + i : answer[2] + i - prompt[1];
}

template <typename Element, typename Coord, typename Tile>
__forceinline__ __device__ void core_load(const Element* source, int stride, int head,
                                          const int* prompt, const int* answer, int block,
                                          const Coord& coordinates, Tile& tile) {
    #pragma unroll
    for (int r = 0; r < size<1>(tile); ++r) {
        #pragma unroll
        for (int d = 0; d < size<2>(tile); ++d) {
            int i = block + get<0>(coordinates(0, r, d));
            int col = get<1>(coordinates(0, r, d));
            bool valid = i < prompt[1] + answer[3];
            auto src = source + (valid ? core_physical(prompt, answer, i) * stride + head + col : 0);
            auto dst = static_cast<uint32_t>(__cvta_generic_to_shared(&tile(0, r, d)));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::
                         "r"(dst), "l"(src), "r"(valid ? 16 : 0));
#endif
        }
    }
}

template <typename Element, typename Coord, typename Tile>
__forceinline__ __device__ void core_store(Element* output, int stride, int head,
                                           const int* prompt, const int* answer, int block,
                                           const Coord& coordinates, const Tile& tile) {
    #pragma unroll
    for (int r = 0; r < size<1>(tile); ++r) {
        int i = block + get<0>(coordinates(0, r, 0));
        if (i >= prompt[1] + answer[3] || (i < prompt[1] && answer[1] != 0)) continue;
        auto row = output + core_physical(prompt, answer, i) * stride + head;
        #pragma unroll
        for (int d = 0; d < size<2>(tile); ++d) {
            #pragma unroll
            for (int j = 0; j < size<0>(tile); ++j) {
                row[get<1>(coordinates(j, r, d))] = tile(j, r, d);
            }
        }
    }
}

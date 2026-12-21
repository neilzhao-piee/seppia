#include "models/muse_glimmer/kernels.h"

#include "core/check.h"
#include "core/cuda_check.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace seppia::models::muse_glimmer::kernels_mg {
namespace {

__device__ __forceinline__ void copy_kv_row_u4(const uint16_t* __restrict__ k_src,
                                               const uint16_t* __restrict__ v_src,
                                               uint16_t* __restrict__ k_dst,
                                               uint16_t* __restrict__ v_dst, int row_elems,
                                               int tid) {
    const int n_u4 = row_elems >> 3;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint16_t* src = (warp == 0) ? k_src : v_src;
    uint16_t* dst = (warp == 0) ? k_dst : v_dst;
    const auto* src4 = reinterpret_cast<const uint4*>(src);
    auto* dst4 = reinterpret_cast<uint4*>(dst);
    for (int i = lane; i < n_u4; i += 32) {
        dst4[i] = src4[i];
    }
    const int tail_start = n_u4 << 3;
    for (int i = tail_start + lane; i < row_elems; i += 32) {
        dst[i] = src[i];
    }
}

__global__ void __launch_bounds__(64)
swa_ring_write_one_kernel(const uint16_t* __restrict__ k_src, const uint16_t* __restrict__ v_src,
                          uint16_t* __restrict__ k_ring, uint16_t* __restrict__ v_ring,
                          int64_t pos0, const int64_t* __restrict__ pos_dev, int window,
                          int row_elems) {
    const int64_t p = (pos_dev != nullptr) ? *pos_dev : pos0;
    if (p < 0 || window <= 0) return;
    const int64_t slot = p % static_cast<int64_t>(window);
    const int64_t off = slot * static_cast<int64_t>(row_elems);
    copy_kv_row_u4(k_src, v_src, k_ring + off, v_ring + off, row_elems,
                   static_cast<int>(threadIdx.x));
}

__global__ void __launch_bounds__(64)
swa_ring_stage_tail_and_new_kernel(const uint16_t* __restrict__ k_ring,
                                   const uint16_t* __restrict__ v_ring,
                                   const uint16_t* __restrict__ k_new,
                                   const uint16_t* __restrict__ v_new,
                                   uint16_t* __restrict__ k_stage, uint16_t* __restrict__ v_stage,
                                   int64_t pos0, const int64_t* __restrict__ pos_dev,
                                   int64_t* __restrict__ staged_pos_dev, int tokens, int window,
                                   int row_elems) {
    const int64_t p0 = (pos_dev != nullptr) ? *pos_dev : pos0;
    if (p0 < 0 || window <= 0) return;
    const int64_t max_tail = static_cast<int64_t>(window - 1);
    const int64_t tail_len = (p0 < max_tail) ? p0 : max_tail;
    if (blockIdx.x == 0 && threadIdx.x == 0 && staged_pos_dev != nullptr) {
        staged_pos_dev[0] = tail_len;
        staged_pos_dev[1] = tail_len;
    }
    const int64_t total_rows = tail_len + static_cast<int64_t>(tokens);
    const int tid = static_cast<int>(threadIdx.x);
    for (int64_t row = static_cast<int64_t>(blockIdx.x); row < total_rows;
         row += static_cast<int64_t>(gridDim.x)) {
        const int64_t dst_off = row * static_cast<int64_t>(row_elems);
        if (row < tail_len) {
            const int64_t orig_pos = p0 - tail_len + row;
            const int64_t src_slot = orig_pos % static_cast<int64_t>(window);
            const int64_t src_off = src_slot * static_cast<int64_t>(row_elems);
            copy_kv_row_u4(k_ring + src_off, v_ring + src_off, k_stage + dst_off,
                           v_stage + dst_off, row_elems, tid);
        } else {
            const int64_t new_row = row - tail_len;
            const int64_t src_off = new_row * static_cast<int64_t>(row_elems);
            copy_kv_row_u4(k_new + src_off, v_new + src_off, k_stage + dst_off, v_stage + dst_off,
                           row_elems, tid);
        }
    }
}

__global__ void __launch_bounds__(64)
swa_ring_commit_range_kernel(const uint16_t* __restrict__ k_new,
                             const uint16_t* __restrict__ v_new, uint16_t* __restrict__ k_ring,
                             uint16_t* __restrict__ v_ring, int64_t pos0,
                             const int64_t* __restrict__ pos_dev, int count,
                             const kernels::TreeCommit* __restrict__ commit_dev, int window,
                             int row_elems) {
    const int64_t p0 = (pos_dev != nullptr) ? *pos_dev : pos0;
    if (p0 < 0 || window <= 0) return;
    const int n = (commit_dev != nullptr) ? min(commit_dev->count, count) : count;
    if (n <= 0) return;
    const int start = (n > window) ? (n - window) : 0;
    const int tid = static_cast<int>(threadIdx.x);
    for (int idx = start + static_cast<int>(blockIdx.x); idx < n;
         idx += static_cast<int>(gridDim.x)) {
        const int src_row = (commit_dev != nullptr) ? static_cast<int>(commit_dev->path[idx]) : idx;
        if (src_row < 0) continue;
        const int64_t dst_slot = (p0 + static_cast<int64_t>(idx)) % static_cast<int64_t>(window);
        const int64_t src_off = static_cast<int64_t>(src_row) * static_cast<int64_t>(row_elems);
        const int64_t dst_off = dst_slot * static_cast<int64_t>(row_elems);
        copy_kv_row_u4(k_new + src_off, v_new + src_off, k_ring + dst_off, v_ring + dst_off,
                       row_elems, tid);
    }
}

__global__ void __launch_bounds__(64)
swa_ring_commit_layers_kernel(const SwaLayerRingDesc* __restrict__ descs, int num_layers,
                              int64_t pos0, const int64_t* __restrict__ pos_dev, int count,
                              const kernels::TreeCommit* __restrict__ commit_dev, int window,
                              int row_elems) {
    const int layer = static_cast<int>(blockIdx.y);
    if (layer >= num_layers) return;
    const int64_t p0 = (pos_dev != nullptr) ? *pos_dev : pos0;
    if (p0 < 0 || window <= 0) return;
    const int n = (commit_dev != nullptr) ? min(commit_dev->count, count) : count;
    if (n <= 0) return;
    const int start = (n > window) ? (n - window) : 0;
    const int idx = start + static_cast<int>(blockIdx.x);
    if (idx >= n) return;
    const int src_row = (commit_dev != nullptr) ? static_cast<int>(commit_dev->path[idx]) : idx;
    if (src_row < 0) return;
    const SwaLayerRingDesc d = descs[layer];
    const int64_t dst_slot = (p0 + static_cast<int64_t>(idx)) % static_cast<int64_t>(window);
    const int64_t src_off = static_cast<int64_t>(src_row) * static_cast<int64_t>(row_elems);
    const int64_t dst_off = dst_slot * static_cast<int64_t>(row_elems);
    copy_kv_row_u4(static_cast<const uint16_t*>(d.k_stash) + src_off,
                   static_cast<const uint16_t*>(d.v_stash) + src_off,
                   static_cast<uint16_t*>(d.k_ring_base) + dst_off,
                   static_cast<uint16_t*>(d.v_ring_base) + dst_off, row_elems,
                   static_cast<int>(threadIdx.x));
}

__global__ void __launch_bounds__(64)
swa_ring_write_slots_kernel(const uint16_t* __restrict__ k_src,
                            const uint16_t* __restrict__ v_src, char* __restrict__ k_ring_base,
                            char* __restrict__ v_ring_base, int64_t ring_slot_stride_bytes,
                            const kernels::SlotInput* __restrict__ slots_dev, int bucket_slots,
                            int max_rows, int window, int row_elems) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= max_rows || window <= 0) return;
    int slot_idx = -1;
    for (int i = 0; i < bucket_slots; ++i) {
        const kernels::SlotInput s = slots_dev[i];
        if (s.slot_id < 0) continue;
        const int n_rows = 1 + (s.draft_tokens > 0 ? s.draft_tokens : 0);
        if (row >= s.offset_rows && row < s.offset_rows + n_rows) {
            slot_idx = i;
            break;
        }
    }
    if (slot_idx < 0) return;
    const kernels::SlotInput s = slots_dev[slot_idx];
    const int local_row = row - s.offset_rows;
    const int64_t tok_pos = static_cast<int64_t>(s.seq_tokens) + static_cast<int64_t>(local_row);
    const int64_t rslot = tok_pos % static_cast<int64_t>(window);
    const int64_t src_off = static_cast<int64_t>(row) * static_cast<int64_t>(row_elems);
    const int64_t dst_off = rslot * static_cast<int64_t>(row_elems);
    auto* const k_ring = reinterpret_cast<uint16_t*>(
        k_ring_base + static_cast<int64_t>(s.slot_id) * ring_slot_stride_bytes);
    auto* const v_ring = reinterpret_cast<uint16_t*>(
        v_ring_base + static_cast<int64_t>(s.slot_id) * ring_slot_stride_bytes);
    copy_kv_row_u4(k_src + src_off, v_src + src_off, k_ring + dst_off, v_ring + dst_off, row_elems,
                   static_cast<int>(threadIdx.x));
}

__global__ void __launch_bounds__(64)
swa_ring_commit_slots_layers_kernel(const SwaLayerRingDesc* __restrict__ descs, int num_layers,
                                    int64_t ring_slot_stride_bytes,
                                    const kernels::SlotInput* __restrict__ slots_dev,
                                    const int32_t* __restrict__ slot_accepted_dev,
                                    const kernels::SlotTreeCommit* __restrict__ slot_commits_dev,
                                    int bucket_slots, int max_rows, int window, int row_elems) {
    const int layer = static_cast<int>(blockIdx.y);
    const int slot_idx = static_cast<int>(blockIdx.x);
    if (layer >= num_layers || slot_idx >= bucket_slots || window <= 0) return;
    const kernels::SlotInput s = slots_dev[slot_idx];
    if (s.slot_id < 0) return;
    const int acc = (slot_commits_dev != nullptr && slot_commits_dev[slot_idx].count > 0)
                        ? static_cast<int>(slot_commits_dev[slot_idx].count)
                        : (slot_accepted_dev != nullptr ? slot_accepted_dev[slot_idx] : 1);
    if (acc <= 0) return;
    const SwaLayerRingDesc d = descs[layer];
    auto* const k_ring = reinterpret_cast<uint16_t*>(
        static_cast<char*>(d.k_ring_base) +
        static_cast<int64_t>(s.slot_id) * ring_slot_stride_bytes);
    auto* const v_ring = reinterpret_cast<uint16_t*>(
        static_cast<char*>(d.v_ring_base) +
        static_cast<int64_t>(s.slot_id) * ring_slot_stride_bytes);
    const auto* const k_st = static_cast<const uint16_t*>(d.k_stash);
    const auto* const v_st = static_cast<const uint16_t*>(d.v_stash);
    const int tid = static_cast<int>(threadIdx.x);
    for (int i = 0; i < acc; ++i) {
        const int local_src =
            (slot_commits_dev != nullptr && slot_commits_dev[slot_idx].count > 0)
                ? static_cast<int>(slot_commits_dev[slot_idx].path[i])
                : i;
        const int src_row = s.offset_rows + local_src;
        if (src_row < 0 || src_row >= max_rows) continue;
        const int64_t rslot =
            (static_cast<int64_t>(s.seq_tokens) + static_cast<int64_t>(i)) %
            static_cast<int64_t>(window);
        const int64_t src_off = static_cast<int64_t>(src_row) * static_cast<int64_t>(row_elems);
        const int64_t dst_off = rslot * static_cast<int64_t>(row_elems);
        copy_kv_row_u4(k_st + src_off, v_st + src_off, k_ring + dst_off, v_ring + dst_off,
                       row_elems, tid);
    }
}

__device__ __forceinline__ float block_reduce_sum_256(float v) {
    __shared__ float s_warp[8];
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    if (lane == 0) s_warp[warp] = v;
    __syncthreads();
    float total = (static_cast<int>(threadIdx.x) < 8) ? s_warp[lane] : 0.0f;
    if (warp == 0) {
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            total += __shfl_down_sync(0xFFFFFFFFu, total, off);
        }
    }
    __shared__ float s_total;
    if (threadIdx.x == 0) s_total = total;
    __syncthreads();
    return s_total;
}

__global__ void __launch_bounds__(256)
apply_edit_bf16_kernel(__nv_bfloat16* __restrict__ x, int rows, int hidden, edit::Visit visit) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) return;
    const int tid = static_cast<int>(threadIdx.x);
    __nv_bfloat16* const row_ptr = x + static_cast<std::size_t>(row) * static_cast<std::size_t>(hidden);

    const bool has_abl = visit.has_ablation() && visit.ablation_dir != nullptr &&
                         visit.ablation_params != nullptr;
    const bool has_det = has_abl && visit.ablation == edit::AblationKind::detected &&
                         visit.ablation_detector != nullptr;
    const bool has_steer = visit.has_steer();

    float coeff = 0.0f;
    if (has_abl) {
        float dot_r = 0.0f;
        float dot_d = 0.0f;
        for (int c = tid; c < hidden; c += 256) {
            const float v = __bfloat162float(row_ptr[c]);
            dot_r += v * visit.ablation_dir[c];
            if (has_det) dot_d += v * visit.ablation_detector[c];
        }
        dot_r = block_reduce_sum_256(dot_r);
        if (has_det) dot_d = block_reduce_sum_256(dot_d);
        __shared__ float s_coeff;
        if (tid == 0) {
            const float4 ap = *reinterpret_cast<const float4*>(visit.ablation_params);
            if (has_det) {
                s_coeff = (dot_d > ap.w) ? (ap.x * fmaxf(dot_r - ap.y, ap.z)) : 0.0f;
            } else {
                s_coeff = ap.x * fmaxf(dot_r - ap.y, ap.z);
            }
        }
        __syncthreads();
        coeff = s_coeff;
    }

    const float sa = has_steer ? visit.steer_alpha : 0.0f;
    for (int c = tid; c < hidden; c += 256) {
        float v = __bfloat162float(row_ptr[c]);
        if (has_abl && coeff != 0.0f) v -= coeff * visit.ablation_dir[c];
        if (has_steer) v += sa * visit.steer_vec[c];
        row_ptr[c] = __float2bfloat16(v);
    }
}

}  // namespace

void swa_ring_write_one(const void* k_src_bf16, const void* v_src_bf16, void* k_ring_bf16,
                        void* v_ring_bf16, int64_t pos0, const int64_t* pos_dev, int window,
                        int kv_heads, int head_dim, Stream stream) {
    SEPPIA_CHECK(k_src_bf16 != nullptr && v_src_bf16 != nullptr && k_ring_bf16 != nullptr &&
                     v_ring_bf16 != nullptr,
                 "muse_glimmer::swa_ring_write_one: null pointer");
    SEPPIA_CHECK(window > 0 && kv_heads > 0 && head_dim > 0,
                 "muse_glimmer::swa_ring_write_one: invalid dims");
    const int row_elems = kv_heads * head_dim;
    swa_ring_write_one_kernel<<<1, 64, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint16_t*>(k_src_bf16), static_cast<const uint16_t*>(v_src_bf16),
        static_cast<uint16_t*>(k_ring_bf16), static_cast<uint16_t*>(v_ring_bf16), pos0, pos_dev,
        window, row_elems);
    CUDA_CHECK(cudaGetLastError());
}

void swa_ring_stage_tail_and_new(const void* k_ring_bf16, const void* v_ring_bf16,
                                 const void* k_new_bf16, const void* v_new_bf16,
                                 void* k_stage_bf16, void* v_stage_bf16, int64_t pos0,
                                 const int64_t* pos_dev, int64_t* staged_pos_dev, int tokens,
                                 int window, int kv_heads, int head_dim, Stream stream) {
    if (tokens <= 0) return;
    SEPPIA_CHECK(k_ring_bf16 != nullptr && v_ring_bf16 != nullptr && k_new_bf16 != nullptr &&
                     v_new_bf16 != nullptr && k_stage_bf16 != nullptr && v_stage_bf16 != nullptr,
                 "muse_glimmer::swa_ring_stage_tail_and_new: null pointer");
    SEPPIA_CHECK(window > 0 && kv_heads > 0 && head_dim > 0,
                 "muse_glimmer::swa_ring_stage_tail_and_new: invalid dims");
    const int row_elems = kv_heads * head_dim;
    const int64_t max_tail = static_cast<int64_t>(window - 1);
    const int64_t total_rows =
        (pos_dev != nullptr ? max_tail : std::min(pos0, max_tail)) + static_cast<int64_t>(tokens);
    const unsigned grid = static_cast<unsigned>(std::clamp<int64_t>(total_rows, 1, 512));
    swa_ring_stage_tail_and_new_kernel<<<grid, 64, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint16_t*>(k_ring_bf16), static_cast<const uint16_t*>(v_ring_bf16),
        static_cast<const uint16_t*>(k_new_bf16), static_cast<const uint16_t*>(v_new_bf16),
        static_cast<uint16_t*>(k_stage_bf16), static_cast<uint16_t*>(v_stage_bf16), pos0, pos_dev,
        staged_pos_dev, tokens, window, row_elems);
    CUDA_CHECK(cudaGetLastError());
}

void swa_ring_commit_range(const void* k_new_bf16, const void* v_new_bf16, void* k_ring_bf16,
                           void* v_ring_bf16, int64_t pos0, const int64_t* pos_dev, int count,
                           const kernels::TreeCommit* commit_dev, int window, int kv_heads,
                           int head_dim, Stream stream) {
    if (count <= 0) return;
    SEPPIA_CHECK(k_new_bf16 != nullptr && v_new_bf16 != nullptr && k_ring_bf16 != nullptr &&
                     v_ring_bf16 != nullptr,
                 "muse_glimmer::swa_ring_commit_range: null pointer");
    SEPPIA_CHECK(window > 0 && kv_heads > 0 && head_dim > 0,
                 "muse_glimmer::swa_ring_commit_range: invalid dims");
    const int row_elems = kv_heads * head_dim;
    const unsigned grid = static_cast<unsigned>(std::clamp(std::min(count, window), 1, 512));
    swa_ring_commit_range_kernel<<<grid, 64, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint16_t*>(k_new_bf16), static_cast<const uint16_t*>(v_new_bf16),
        static_cast<uint16_t*>(k_ring_bf16), static_cast<uint16_t*>(v_ring_bf16), pos0, pos_dev,
        count, commit_dev, window, row_elems);
    CUDA_CHECK(cudaGetLastError());
}

void swa_ring_commit_layers(const SwaLayerRingDesc* descs_dev, int num_layers, int64_t pos0,
                            const int64_t* pos_dev, int count,
                            const kernels::TreeCommit* commit_dev, int window, int kv_heads,
                            int head_dim, Stream stream) {
    if (num_layers <= 0 || count <= 0) return;
    SEPPIA_CHECK(descs_dev != nullptr && window > 0 && kv_heads > 0 && head_dim > 0,
                 "muse_glimmer::swa_ring_commit_layers: invalid args");
    const int row_elems = kv_heads * head_dim;
    const dim3 grid(static_cast<unsigned>(std::min(count, window)),
                    static_cast<unsigned>(num_layers));
    swa_ring_commit_layers_kernel<<<grid, 64, 0, static_cast<cudaStream_t>(stream)>>>(
        descs_dev, num_layers, pos0, pos_dev, count, commit_dev, window, row_elems);
    CUDA_CHECK(cudaGetLastError());
}

void swa_ring_write_slots(const void* k_src_bf16, const void* v_src_bf16, void* k_ring_base_bf16,
                          void* v_ring_base_bf16, int64_t ring_slot_stride_bytes,
                          const kernels::SlotInput* slots_dev, int bucket_slots, int max_rows,
                          int window, int kv_heads, int head_dim, Stream stream) {
    if (bucket_slots <= 0 || max_rows <= 0) return;
    SEPPIA_CHECK(k_src_bf16 != nullptr && v_src_bf16 != nullptr && k_ring_base_bf16 != nullptr &&
                     v_ring_base_bf16 != nullptr && slots_dev != nullptr,
                 "muse_glimmer::swa_ring_write_slots: null pointer");
    SEPPIA_CHECK(window > 0 && kv_heads > 0 && head_dim > 0,
                 "muse_glimmer::swa_ring_write_slots: invalid dims");
    const int row_elems = kv_heads * head_dim;
    swa_ring_write_slots_kernel<<<static_cast<unsigned>(max_rows), 64, 0,
                                  static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint16_t*>(k_src_bf16), static_cast<const uint16_t*>(v_src_bf16),
        static_cast<char*>(k_ring_base_bf16), static_cast<char*>(v_ring_base_bf16),
        ring_slot_stride_bytes, slots_dev, bucket_slots, max_rows, window, row_elems);
    CUDA_CHECK(cudaGetLastError());
}

void swa_ring_commit_slots_layers(const SwaLayerRingDesc* descs_dev, int num_layers,
                                  int64_t ring_slot_stride_bytes,
                                  const kernels::SlotInput* slots_dev,
                                  const int32_t* slot_accepted_dev,
                                  const kernels::SlotTreeCommit* slot_commits_dev,
                                  int bucket_slots, int max_rows, int window, int kv_heads,
                                  int head_dim, Stream stream) {
    if (num_layers <= 0 || bucket_slots <= 0 || max_rows <= 0) return;
    SEPPIA_CHECK(descs_dev != nullptr && slots_dev != nullptr && window > 0 && kv_heads > 0 &&
                     head_dim > 0,
                 "muse_glimmer::swa_ring_commit_slots_layers: invalid args");
    const int row_elems = kv_heads * head_dim;
    const dim3 grid(static_cast<unsigned>(bucket_slots), static_cast<unsigned>(num_layers));
    swa_ring_commit_slots_layers_kernel<<<grid, 64, 0, static_cast<cudaStream_t>(stream)>>>(
        descs_dev, num_layers, ring_slot_stride_bytes, slots_dev, slot_accepted_dev,
        slot_commits_dev, bucket_slots, max_rows, window, row_elems);
    CUDA_CHECK(cudaGetLastError());
}

void apply_edit_bf16(void* x_bf16, int rows, int hidden, const edit::Visit& visit, Stream stream) {
    if (rows <= 0 || hidden <= 0 || !visit.is_active()) return;
    SEPPIA_CHECK(x_bf16 != nullptr, "muse_glimmer::apply_edit_bf16: null x_bf16");
    apply_edit_bf16_kernel<<<static_cast<unsigned>(rows), 256, 0,
                             static_cast<cudaStream_t>(stream)>>>(
        static_cast<__nv_bfloat16*>(x_bf16), rows, hidden, visit);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::models::muse_glimmer::kernels_mg

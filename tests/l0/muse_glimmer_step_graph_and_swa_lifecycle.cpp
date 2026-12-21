#include "l0_common.h"

#include "core/cuda_check.h"
#include "core/memory.h"
#include "core/perf.h"
#include "models/common/registry.h"
#include "models/muse_glimmer/internal.h"
#include "models/muse_glimmer/muse_glimmer.h"

#include <cuda_runtime.h>
#include <nlohmann/json.hpp>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::test;
namespace mg = seppia::models::muse_glimmer;

uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

struct StEntry {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    std::vector<std::byte> bytes;
};

void write_safetensors(const std::filesystem::path& path, const std::vector<StEntry>& entries) {
    nlohmann::json header = nlohmann::json::object();
    std::size_t off = 0;
    for (const auto& e : entries) {
        header[e.name] = {
            {"dtype", e.dtype},
            {"shape", e.shape},
            {"data_offsets", {off, off + e.bytes.size()}},
        };
        off += e.bytes.size();
    }
    const std::string hdr_str = header.dump();
    const uint64_t hdr_len = static_cast<uint64_t>(hdr_str.size());
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(&hdr_len), 8);
    out.write(hdr_str.data(), static_cast<std::streamsize>(hdr_str.size()));
    for (const auto& e : entries) {
        out.write(reinterpret_cast<const char*>(e.bytes.data()),
                  static_cast<std::streamsize>(e.bytes.size()));
    }
}

StEntry make_bf16(const std::string& name, std::vector<int64_t> shape, float val,
                  uint32_t salt = 0) {
    std::size_t n = 1;
    for (int64_t d : shape) n *= static_cast<std::size_t>(d);
    std::vector<std::byte> b(n * 2);
    for (std::size_t i = 0; i < n; ++i) {
        const float jitter =
            0.7f + 0.5f * std::sin(static_cast<float>((i * 5 + salt) % 127) * 0.37f);
        const uint16_t v = f32_to_bf16(val * jitter);
        std::memcpy(b.data() + i * 2, &v, 2);
    }
    return {name, "BF16", std::move(shape), std::move(b)};
}

StEntry make_f32(const std::string& name, std::vector<int64_t> shape, float val) {
    std::size_t n = 1;
    for (int64_t d : shape) n *= static_cast<std::size_t>(d);
    std::vector<std::byte> b(n * 4);
    for (std::size_t i = 0; i < n; ++i) {
        std::memcpy(b.data() + i * 4, &val, 4);
    }
    return {name, "F32", std::move(shape), std::move(b)};
}

void build_tiny_muse_glimmer_dir(const std::filesystem::path& dir) {
    constexpr int k_h = 256;
    constexpr int k_layers = 4;
    constexpr int k_qh = 16;
    constexpr int k_kvh = 1;
    constexpr int k_hd = 128;
    constexpr int k_inter = 512;
    constexpr int k_vocab = 256;
    constexpr int k_win = 16;

    nlohmann::json cfg = {
        {"architectures", {"MuseGlimmerForConditionalGeneration"}},
        {"model_type", "muse_glimmer"},
        {"text_config",
         {
             {"model_type", "muse_glimmer_text"},
             {"hidden_size", k_h},
             {"num_hidden_layers", k_layers},
             {"num_attention_heads", k_qh},
             {"num_key_value_heads", k_kvh},
             {"head_dim", k_hd},
             {"intermediate_size", k_inter},
             {"vocab_size", k_vocab},
             {"sliding_window", k_win},
             {"max_position_embeddings", 2048},
             {"rms_norm_eps", 1e-5},
             {"post_norm_eps", 1e-8},
             {"qk_scale_factor", 3.87},
             {"output_multiplier", 0.19611613513818404},
             {"final_logit_softcapping", 20.0},
             {"layer_types",
              {"sliding_attention", "sliding_attention", "sliding_attention", "full_attention"}},
             {"layer_rope_theta", {500000.0, 500000.0, 500000.0, 0.0}},
         }},
    };
    std::ofstream(dir / "config.json") << cfg.dump(2);

    std::vector<StEntry> ts;
    ts.push_back(make_bf16("model.language_model.embed_tokens.weight", {k_vocab, k_h}, 0.08f, 1));
    ts.push_back(make_f32("model.language_model.norm.weight", {k_h}, 1.0f));
    ts.push_back(make_bf16("lm_head.weight", {k_vocab, k_h}, 0.06f, 2));

    for (int l = 0; l < k_layers; ++l) {
        const std::string p = "model.language_model.layers." + std::to_string(l) + ".";
        const uint32_t s = static_cast<uint32_t>(100 * (l + 1));
        ts.push_back(make_f32(p + "input_layernorm.weight", {k_h}, 0.0f));
        ts.push_back(make_f32(p + "post_attention_layernorm.weight", {k_h}, 0.0f));
        ts.push_back(make_f32(p + "pre_feedforward_layernorm.weight", {k_h}, 0.0f));
        ts.push_back(make_f32(p + "post_feedforward_layernorm.weight", {k_h}, 0.0f));
        ts.push_back(make_bf16(p + "self_attn.q_proj.weight", {k_qh * k_hd, k_h}, 0.03f, s + 1));
        ts.push_back(make_bf16(p + "self_attn.k_proj.weight", {k_kvh * k_hd, k_h}, 0.03f, s + 2));
        ts.push_back(make_bf16(p + "self_attn.v_proj.weight", {k_kvh * k_hd, k_h}, 0.03f, s + 3));
        ts.push_back(
            make_bf16(p + "self_attn.gate_proj.weight", {k_qh * k_hd, k_h}, 0.03f, s + 4));
        ts.push_back(make_bf16(p + "self_attn.o_proj.weight", {k_h, k_qh * k_hd}, 0.03f, s + 5));
        ts.push_back(make_bf16(p + "mlp.gate_proj.weight", {k_inter, k_h}, 0.03f, s + 6));
        ts.push_back(make_bf16(p + "mlp.up_proj.weight", {k_inter, k_h}, 0.03f, s + 7));
        ts.push_back(make_bf16(p + "mlp.down_proj.weight", {k_h, k_inter}, 0.03f, s + 8));
    }
    write_safetensors(dir / "model.safetensors", ts);
}

void test_step_graph_key_and_io() {
    mg::StepGraphKey k1{};
    k1.bucket_rows = 1;
    k1.bucket_slots = 1;
    k1.head_kind = mg::StepHeadKind::dense_logits;
    k1.step_kind = mg::StepKind::linear_decode;
    k1.flags = static_cast<uint16_t>(mg::k_step_paged_kv);
    k1.kv_generation = 1;
    k1.edit_plan_hash = 0;

    mg::StepGraphKey k2 = k1;
    SEPPIA_TEST_CHECK(k1 == k2);
    k2.kv_generation = 2;
    SEPPIA_TEST_CHECK(!(k1 == k2));
    k2 = k1;
    k2.edit_plan_hash = 0x1234ULL;
    SEPPIA_TEST_CHECK(!(k1 == k2));
    k2 = k1;
    k2.flags |= static_cast<uint16_t>(mg::k_step_defer_swa);
    SEPPIA_TEST_CHECK(!(k1 == k2));

    mg::StepIoBuffer io;
    io.allocate(false);
    SEPPIA_TEST_CHECK(io.in_host() != nullptr && io.out_host() != nullptr);
    io.in_host()->tokens[0] = 17;
    SEPPIA_TEST_EQ(io.in_host()->tokens[0], 17);

    mg::StepIoBuffer fb;
    fb.allocate(true);
    SEPPIA_TEST_CHECK(!fb.is_mapped);
    SEPPIA_TEST_CHECK(fb.in_mapped_dev() == nullptr);
    SEPPIA_TEST_CHECK(fb.in_host() != nullptr);
}

void test_swa_lifecycle_and_graph_replay() {
    mg::register_family();
    TempDir tmp("seppia_mg_swa_lifecycle");
    build_tiny_muse_glimmer_dir(tmp.path());

    const auto detected = models::detect_model(tmp.path());
    SEPPIA_TEST_CHECK(detected.family == models::ArchFamily::muse_glimmer);

    models::RuntimeConfig rcfg{};
    rcfg.model_path = tmp.path();
    rcfg.model = detected.config;
    rcfg.facts = gpu::read(0);
    rcfg.profile = gpu::pick(rcfg.facts, gpu::Preset::auto_pick);
    rcfg.profile.precision.kv = kv::Format::bf16;
    rcfg.max_ctx_tokens = 256;
    rcfg.cap_ctx_tokens = 256;
    rcfg.use_cuda_graphs = true;
    rcfg.use_pruned_unembed = false;

    mg::Runtime rt(rcfg, edit::Plan{});
    models::PoolConfig pcfg{};
    pcfg.max_slots = 4;
    pcfg.reserved_kv_pages = 32;
    pcfg.initial_kv_pages = 16;
    pcfg.checkpoint_slots = 2;
    pcfg.max_spec_verify_rows = 16;
    rt.init_batch_pool(pcfg);

    const std::vector<int32_t> pages0 = {0, 1, 2, 3};
    const std::vector<int32_t> pages1 = {4, 5, 6, 7};
    rt.set_slot_pages(0, pages0);
    rt.set_slot_pages(1, pages1);

    std::vector<int32_t> prompt(24);
    for (int i = 0; i < 24; ++i) prompt[static_cast<std::size_t>(i)] = (i * 7 + 3) % 256;
    models::PrefillRequest preq{};
    preq.tokens = prompt;
    preq.slot_id = 0;
    preq.page_ids = pages0;
    const auto pres = rt.prefill(preq);
    SEPPIA_TEST_EQ(pres.processed_tokens, 24);
    SEPPIA_TEST_CHECK(pres.last_logits_dev != nullptr);

    const models::SlotRef slot0{0, models::SlotKind::active};
    const models::SlotRef slot1{1, models::SlotKind::active};
    const models::SlotRef ckpt0{0, models::SlotKind::checkpoint};
    rt.copy_slot(ckpt0, slot0);

    std::vector<float> l_eager(static_cast<std::size_t>(rt.vocab_size()));
    std::vector<float> l_graph(static_cast<std::size_t>(rt.vocab_size()));
    const int32_t next_tok = 42;
    rt.set_inputs(std::span<const int32_t>(&next_tok, 1), 24);
    rt.copy_logits_to_host(rt.run_step_eager(1), l_eager);

    rt.copy_slot(slot0, ckpt0);
    perf::state().decode_graph.reset();
    rt.set_inputs(std::span<const int32_t>(&next_tok, 1), 24);
    rt.copy_logits_to_host(rt.run_step(1), l_graph);
    SEPPIA_TEST_CHECK(perf::state().decode_graph.seen.load());
    SEPPIA_TEST_CHECK(!perf::state().decode_graph.off.load());
    SEPPIA_TEST_EQ(rt.step_graph_captures(), uint64_t{1});

    for (std::size_t i = 0; i < l_eager.size(); ++i) {
        SEPPIA_TEST_CHECK(std::isfinite(l_eager[i]));
        SEPPIA_TEST_CHECK(std::abs(l_eager[i] - l_graph[i]) < 1e-4f);
    }

    const int32_t tok2 = 99;
    rt.set_inputs(std::span<const int32_t>(&tok2, 1), 25);
    (void)rt.run_step(1);
    SEPPIA_TEST_EQ(rt.step_graph_captures(), uint64_t{1});

    const std::size_t pack_bytes = rt.pack_pages(pages0, ckpt0, nullptr, 0);
    SEPPIA_TEST_CHECK(pack_bytes > 0);
    cuda::DeviceBuffer pack_buf(pack_bytes);
    const std::size_t written = rt.pack_pages(pages0, ckpt0, pack_buf.data(), pack_bytes);
    SEPPIA_TEST_EQ(written, pack_bytes);

    rt.reset_slot(0);
    rt.unpack_pages(pages0, slot0, pack_buf.data(), pack_bytes);
    std::vector<float> l_unpacked(static_cast<std::size_t>(rt.vocab_size()));
    rt.set_inputs(std::span<const int32_t>(&next_tok, 1), 24);
    rt.copy_logits_to_host(rt.run_step(1), l_unpacked);
    for (std::size_t i = 0; i < l_graph.size(); ++i) {
        SEPPIA_TEST_CHECK(std::abs(l_unpacked[i] - l_graph[i]) < 1e-4f);
    }

    rt.copy_kv_pages(pages1, pages0);
    rt.copy_slot(slot1, ckpt0);
    rt.copy_slot(slot0, ckpt0);

    const int grown = rt.grow_kv_pages(24);
    SEPPIA_TEST_EQ(grown, 24);
    SEPPIA_TEST_EQ(rt.step_graph_cache_size(), std::size_t{0});
    const int shrunk = rt.shrink_kv_pages(16);
    SEPPIA_TEST_EQ(shrunk, 16);
    SEPPIA_TEST_EQ(rt.step_graph_cache_size(), std::size_t{0});

    rt.set_inputs(std::span<const int32_t>(&next_tok, 1), 24);
    std::vector<float> l_post_vmm(static_cast<std::size_t>(rt.vocab_size()));
    rt.copy_logits_to_host(rt.run_step(1), l_post_vmm);
    for (std::size_t i = 0; i < l_graph.size(); ++i) {
        SEPPIA_TEST_CHECK(std::abs(l_post_vmm[i] - l_graph[i]) < 1e-4f);
    }

    std::size_t free0 = 0;
    std::size_t total0 = 0;
    CUDA_CHECK(cudaMemGetInfo(&free0, &total0));
    for (int iter = 0; iter < 4; ++iter) {
        rt.copy_slot(slot0, ckpt0);
        rt.set_inputs(std::span<const int32_t>(&next_tok, 1), 24);
        (void)rt.run_step(1);
    }
    cuda::sync_setup(rt.stream());
    std::size_t free1 = 0;
    std::size_t total1 = 0;
    CUDA_CHECK(cudaMemGetInfo(&free1, &total1));
    SEPPIA_TEST_EQ(free0, free1);
}

void test_checkpoint_reuse_prefill_parity_and_warm_graphs() {
    mg::register_family();
    TempDir tmp("seppia_mg_ckpt_parity");
    build_tiny_muse_glimmer_dir(tmp.path());

    const auto detected = models::detect_model(tmp.path());
    SEPPIA_TEST_CHECK(detected.family == models::ArchFamily::muse_glimmer);

    models::RuntimeConfig rcfg{};
    rcfg.model_path = tmp.path();
    rcfg.model = detected.config;
    rcfg.facts = gpu::read(0);
    rcfg.profile = gpu::pick(rcfg.facts, gpu::Preset::auto_pick);
    rcfg.profile.precision.kv = rcfg.facts.has_fp8 ? kv::Format::fp8 : kv::Format::int8;
    rcfg.max_ctx_tokens = 256;
    rcfg.cap_ctx_tokens = 256;
    rcfg.use_cuda_graphs = true;
    rcfg.use_pruned_unembed = false;

    mg::Runtime rt(rcfg, edit::Plan{});
    models::PoolConfig pcfg{};
    pcfg.max_slots = 4;
    pcfg.reserved_kv_pages = 32;
    pcfg.initial_kv_pages = 16;
    pcfg.checkpoint_slots = 2;
    pcfg.max_spec_verify_rows = 16;
    rt.init_batch_pool(pcfg);

    const std::vector<int32_t> pages0 = {0, 1, 2, 3};
    const std::vector<int32_t> pages1 = {4, 5, 6, 7};
    const std::vector<int32_t> pages2 = {8, 9, 10, 11};
    const models::SlotRef slot0{0, models::SlotKind::active};
    const models::SlotRef slot1{1, models::SlotKind::active};
    const models::SlotRef ckpt0{0, models::SlotKind::checkpoint};

    constexpr int k_total = 41;
    constexpr int k_split = 32;
    std::vector<int32_t> prompt(k_total);
    for (int i = 0; i < k_total; ++i) prompt[static_cast<std::size_t>(i)] = (i * 11 + 5) % 256;
    const std::span<const int32_t> p_full(prompt);
    const std::span<const int32_t> p_head(prompt.data(), k_split);
    const std::span<const int32_t> p_tail(prompt.data() + k_split, k_total - k_split);
    const int vocab = rt.vocab_size();

    rt.reset_slot(0);
    rt.set_slot_pages(0, pages2);
    models::PrefillRequest req_full{};
    req_full.tokens = p_full;
    req_full.slot_id = 0;
    req_full.page_ids = pages2;
    const auto res_full = rt.prefill(req_full);
    std::vector<float> l_unbroken(static_cast<std::size_t>(vocab));
    rt.copy_logits_to_host(res_full.last_logits_dev, l_unbroken);

    rt.reset_slot(0);
    rt.set_slot_pages(0, pages0);
    models::PrefillRequest req_head{};
    req_head.tokens = p_head;
    req_head.slot_id = 0;
    req_head.page_ids = pages0;
    req_head.wants_logits = false;
    (void)rt.prefill(req_head);
    rt.copy_slot(ckpt0, slot0);

    models::PrefillRequest req_tail{};
    req_tail.tokens = p_tail;
    req_tail.start_pos = k_split;
    req_tail.slot_id = 0;
    req_tail.page_ids = pages0;
    const auto res_direct_tail = rt.prefill(req_tail);
    std::vector<float> l_direct_split(static_cast<std::size_t>(vocab));
    rt.copy_logits_to_host(res_direct_tail.last_logits_dev, l_direct_split);

    rt.reset_slot(0);
    rt.copy_slot(slot0, ckpt0);
    rt.set_slot_pages(0, pages0);
    const auto res_restore_s0 = rt.prefill(req_tail);
    std::vector<float> l_restore_s0(static_cast<std::size_t>(vocab));
    rt.copy_logits_to_host(res_restore_s0.last_logits_dev, l_restore_s0);

    rt.reset_slot(1);
    rt.copy_kv_pages(std::span<const int32_t>(pages1.data(), 2),
                     std::span<const int32_t>(pages0.data(), 2));
    rt.copy_slot(slot1, ckpt0);
    models::PrefillRequest req_tail_s1{};
    req_tail_s1.tokens = p_tail;
    req_tail_s1.start_pos = k_split;
    req_tail_s1.slot_id = 1;
    req_tail_s1.page_ids = pages1;
    const auto res_restore_s1 = rt.prefill(req_tail_s1);
    std::vector<float> l_restore_s1(static_cast<std::size_t>(vocab));
    rt.copy_logits_to_host(res_restore_s1.last_logits_dev, l_restore_s1);

    float max_restore_s0 = 0.0f;
    float max_restore_s1 = 0.0f;
    float max_unbroken_vs_split = 0.0f;
    int arg_unbroken = 0;
    int arg_split = 0;
    for (int i = 0; i < vocab; ++i) {
        const auto ui = static_cast<std::size_t>(i);
        SEPPIA_TEST_CHECK(std::isfinite(l_unbroken[ui]) && std::isfinite(l_direct_split[ui]) &&
                          std::isfinite(l_restore_s0[ui]) && std::isfinite(l_restore_s1[ui]));
        max_restore_s0 = std::max(max_restore_s0, std::abs(l_direct_split[ui] - l_restore_s0[ui]));
        max_restore_s1 = std::max(max_restore_s1, std::abs(l_direct_split[ui] - l_restore_s1[ui]));
        max_unbroken_vs_split =
            std::max(max_unbroken_vs_split, std::abs(l_unbroken[ui] - l_direct_split[ui]));
        if (l_unbroken[ui] > l_unbroken[static_cast<std::size_t>(arg_unbroken)]) arg_unbroken = i;
        if (l_direct_split[ui] > l_direct_split[static_cast<std::size_t>(arg_split)]) arg_split = i;
    }
    SEPPIA_TEST_CHECK(max_restore_s0 == 0.0f);
    SEPPIA_TEST_CHECK(max_restore_s1 == 0.0f);
    SEPPIA_TEST_CHECK(max_unbroken_vs_split < 1e-2f);
    SEPPIA_TEST_EQ(arg_unbroken, arg_split);

    const std::array<int, 2> slot_buckets{1, 2};
    const std::array<int, 2> verify_buckets{8, 16};
    rt.warm_batch_graphs(slot_buckets, verify_buckets);
    SEPPIA_TEST_CHECK(rt.step_graph_cache_size() > 0);
}

}  // namespace

int main() {
    if (seppia::test::skip_without_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("muse_glimmer_step_graph_and_swa_lifecycle", [] {
        test_step_graph_key_and_io();
        test_swa_lifecycle_and_graph_replay();
        test_checkpoint_reuse_prefill_parity_and_warm_graphs();
    });
}

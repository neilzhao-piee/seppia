#pragma once

#include "core/arena.h"
#include "core/stream.h"
#include "models/common/graph.h"
#include "models/common/model.h"
#include "models/muse_glimmer/arch.h"
#include "nn/ctx.h"
#include "nn/mlp.h"
#include "nn/norm.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

namespace seppia::models::muse_glimmer {

struct StepGraphKey {
    int rows = 0;
    uint32_t flags = 0;
    bool operator==(const StepGraphKey&) const noexcept = default;
};

struct BlockWeights {
    nn::RmsNorm<__nv_bfloat16> input_norm{};
    nn::RmsNorm<__nv_bfloat16> post_norm{};
    nn::Mlp mlp{};
};

struct Weights {
    ArchParams params{};
    std::vector<BlockWeights> blocks;
};

struct State {
    cuda::Arena scratch;
    model::GraphCache<StepGraphKey> step_graphs;
    int max_ctx_tokens = 0;
};

class Runtime final : public ModelRuntime {
  public:
    Runtime(const RuntimeConfig& cfg, edit::Plan edit_plan);
    ~Runtime() override = default;

    const ModelConfig& config() const noexcept override { return cfg_.model; }
    const gpu::Facts& facts() const noexcept override { return cfg_.facts; }
    const gpu::Paths& paths() const noexcept override { return cfg_.profile.precision.paths; }
    Stream stream() const noexcept override { return stream_.get(); }
    const edit::Plan& edit_plan() const noexcept override { return edit_plan_; }
    const weights::Policy& resolved_policy() const noexcept override { return cfg_.policy; }
    uint64_t model_hash() const noexcept override { return 0; }
    std::string_view family_name() const noexcept override { return k_family_name; }
    int vocab_size() const noexcept override { return cfg_.model.vocab_size; }
    int max_ctx_tokens() const noexcept override { return state_.max_ctx_tokens; }
    kv::Format kv_format() const noexcept override { return cfg_.memory_plan.resolved_kv_format; }
    bool has_vision() const noexcept override { return false; }
    bool has_drafter() const noexcept override { return bound_drafter_ != nullptr; }
    bool has_width(int m) const noexcept override { return m == 1; }
    std::span<const int> verify_widths() const noexcept override { return {}; }
    draft::SharedWeights shared_drafter_weights() const noexcept override { return {}; }
    void bind_drafter(draft::Drafter* drafter) override { bound_drafter_ = drafter; }
    void init_batch_pool(const PoolConfig&) override {}
    void reset_state() override { reset_slot(0); }
    void set_inputs(std::span<const int32_t>, int) override {}
    const float* run_step(int) override { return nullptr; }
    const float* run_step_eager(int) override { return nullptr; }
    void run_greedy_step1() override {}
    SpecStats run_spec_decode(
        const float*, int, int, const Sampling&, std::span<const int32_t>, draft::Drafter&,
        const std::function<bool(std::span<const int32_t>)>&, CancelToken,
        std::span<const int32_t> = {}, const SpecRoundHook* = nullptr) override {
        return {};
    }
    void copy_logits_to_host(const float*, std::span<float>) const override {}

    void load_weights();
    void init_state();
    void reset_slot(int32_t slot_id) override;
    void forward_step(nn::Ctx& c, int rows);
    PrefillResult prefill(const PrefillRequest& req, draft::Drafter* drafter = nullptr) override;
    const float* decode_logits(int32_t token_id, int pos_tokens) override;

  private:
    RuntimeConfig cfg_{};
    edit::Plan edit_plan_{};
    cuda::OwnedStream stream_{};
    draft::Drafter* bound_drafter_ = nullptr;
    Weights weights_{};
    State state_{};
};

}  // namespace seppia::models::muse_glimmer

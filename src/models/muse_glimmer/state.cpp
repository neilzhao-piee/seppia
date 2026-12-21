#include "models/muse_glimmer/internal.h"
#include "core/check.h"

namespace seppia::models::muse_glimmer {

void Runtime::init_state() {
    SEPPIA_CHECK(cfg_.max_ctx_tokens > 0, "muse_glimmer: max_ctx_tokens must be positive");
    state_.max_ctx_tokens = cfg_.max_ctx_tokens;
    nn::Ctx mc = nn::Ctx::measure();
    forward_step(mc, 1);
    state_.scratch.resize(mc.total_bytes());
}

void Runtime::reset_slot(int32_t slot_id) {
    SEPPIA_CHECK(slot_id >= 0, "muse_glimmer: negative slot_id");
}

}  // namespace seppia::models::muse_glimmer

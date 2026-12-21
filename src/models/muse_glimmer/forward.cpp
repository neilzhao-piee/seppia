#include "models/muse_glimmer/internal.h"
#include "core/check.h"

namespace seppia::models::muse_glimmer {

void Runtime::forward_step(nn::Ctx& c, int rows) {
    SEPPIA_CHECK(rows > 0, "muse_glimmer: forward_step requires positive rows");
    auto scope = c.scope();
    (void)scope;
}

PrefillResult Runtime::prefill(const PrefillRequest& req, draft::Drafter*) {
    const int rows = static_cast<int>(req.tokens.size());
    if (rows <= 0) return PrefillResult{};
    nn::Ctx ctx = nn::Ctx::over(state_.scratch.at(0), state_.scratch.capacity_bytes(), stream_.get());
    forward_step(ctx, rows);
    return PrefillResult{.last_logits_dev = nullptr, .processed_tokens = rows, .cancelled = false};
}

const float* Runtime::decode_logits(int32_t token_id, int pos_tokens) {
    (void)token_id;
    SEPPIA_CHECK(pos_tokens >= 0, "muse_glimmer: negative decode position");
    nn::Ctx ctx = nn::Ctx::over(state_.scratch.at(0), state_.scratch.capacity_bytes(), stream_.get());
    forward_step(ctx, 1);
    return nullptr;
}

}  // namespace seppia::models::muse_glimmer

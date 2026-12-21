#pragma once

#include "models/muse_glimmer/arch.h"
#include "text/chat.h"

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <type_traits>
#include <vector>

namespace seppia::models::muse_glimmer {

inline constexpr std::string_view k_bos_token = "<|begin_of_text|>";
inline constexpr std::string_view k_eos_token = "<|end_of_text|>";
inline constexpr std::string_view k_eom_token = "<|eom|>";
inline constexpr std::string_view k_eot_token = "<|eot|>";
inline constexpr std::string_view k_start_token = "<|start|>";
inline constexpr std::string_view k_message_token = "<|message|>";
inline constexpr std::string_view k_image_token = "<|patch|>";
inline constexpr std::string_view k_video_token = "<|video|>";

inline constexpr std::string_view k_recipient_prefix = " to=";
inline constexpr std::string_view k_structured_output_header = "to=user<|message|>";
inline constexpr std::string_view k_default_reasoning_effort = "xhigh";

struct PromptMetadata {
    std::string_view recipient_prefix = k_recipient_prefix;
    std::string_view message_sep = k_message_token;
    std::string_view structured_output_header = k_structured_output_header;
    std::string_view default_reasoning_effort = k_default_reasoning_effort;
    std::array<int32_t, 2> required_stop_ids = {k_eos_token_id, k_eot_token_id};
    bool allow_bare_recipient_switch = true;
    bool inject_json_schema_in_system = true;
    bool supports_disable_thinking = false;
};

static_assert(std::is_trivially_copyable_v<PromptMetadata>);
static_assert(!std::is_polymorphic_v<PromptMetadata>);

const PromptMetadata& prompt_metadata() noexcept;

const text::ChatDialect& chat_dialect() noexcept;

std::optional<int> reasoning_strength_for(std::string_view effort) noexcept;

bool has_leading_bos_token(std::string_view rendered_prompt) noexcept;

std::vector<int32_t> guard_double_bos(std::span<const int32_t> token_ids,
                                      int32_t bos_id = k_bos_token_id);

}  // namespace seppia::models::muse_glimmer

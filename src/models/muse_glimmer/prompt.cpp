#include "models/muse_glimmer/prompt.h"

namespace seppia::models::muse_glimmer {

const PromptMetadata& prompt_metadata() noexcept {
    static constexpr PromptMetadata k_meta{};
    return k_meta;
}

const text::ChatDialect& chat_dialect() noexcept {
    static constexpr text::ChatDialect k_dialect{
        .name = "muse_glimmer",
        .framing = text::ChatFraming::recipient_header,
        .effort_policy = text::EffortPolicy::four_tier_lmhx,
        .strip_generation_tags = false,
        .require_template = true,
        .add_generation_prompt = true,
        .normalize_content_parts = false,
        .trim_stream_text = false,
        .strip_leading_newline_after_think = false,
        .probe_token = k_start_token,
        .probe_token_alt = k_message_token,
        .turn_open = k_start_token,
        .turn_close = k_eom_token,
        .text_channel = "user",
        .thinking_channel = "self",
        .tool_json_channel = {},
        .tool_text_channel = {},
        .tool_error_channel = {},
        .think_open = {},
        .think_close = {},
        .tool_open = "<atem:function_calls>",
        .tool_close = "</atem:function_calls>",
        .required_stops = {k_eos_token, k_eot_token},
        .optional_stops = {},
        .grammar_hard_stops = {k_eos_token, k_eot_token},
        .image_placeholder = k_image_token,
        .fallback_image_placeholder_id = k_image_token_id,
        .fallback_template = {},
        .required_template_tokens = {},
        .tag_tools =
            {
                .invoke_open = "<atem:invoke name=\"",
                .invoke_name_close = "\">",
                .invoke_close = "</atem:invoke>",
                .param_open = "<atem:parameter name=\"",
                .param_name_close = "\">",
                .param_close = "</atem:parameter>",
                .param_string_true_attr = {},
                .param_string_false_attr = {},
            },
        .tool_framing = text::ToolFraming::inline_xml,
        .tool_args_sep = {},
        .tool_call_id_sep = {},
        .thinking_channel_alt = "commentary",
        .recipient_prefix = k_recipient_prefix,
        .message_sep = k_message_token,
        .header_modifier_prefix = " constrain=",
        .structured_output_header = k_structured_output_header,
        .allow_bare_recipient_switch = true,
        .inject_json_schema_in_system = true,
        .image_start = "<|image_start|>",
        .image_end = "<|image_end|>",
    };
    return k_dialect;
}

std::optional<int> reasoning_strength_for(std::string_view effort) noexcept {
    if (effort.empty() || effort == "xhigh") return 512;
    if (effort == "low") return 8;
    if (effort == "medium") return 32;
    if (effort == "high") return 256;
    return std::nullopt;
}

bool has_leading_bos_token(std::string_view rendered_prompt) noexcept {
    return rendered_prompt.starts_with(k_bos_token);
}

std::vector<int32_t> guard_double_bos(std::span<const int32_t> token_ids, int32_t bos_id) {
    if (token_ids.size() >= 2 && token_ids[0] == bos_id && token_ids[1] == bos_id) {
        std::size_t start = 1;
        while (start + 1 < token_ids.size() && token_ids[start + 1] == bos_id) {
            ++start;
        }
        return std::vector<int32_t>(token_ids.begin() + static_cast<std::ptrdiff_t>(start),
                                    token_ids.end());
    }
    return std::vector<int32_t>(token_ids.begin(), token_ids.end());
}

}  // namespace seppia::models::muse_glimmer

#include "core/gguf.h"
#include "gguf_writer.h"
#include "models/common/footprint.h"
#include "models/common/probe.h"
#include "models/common/registry.h"
#include "models/muse_glimmer/arch.h"
#include "models/muse_glimmer/names.h"
#include "models/muse_glimmer/probe.h"
#include "models/muse_glimmer/prompt.h"
#include "muse_glimmer_chat_fixture.h"
#include "seppia/kv.h"
#include "test_support.h"
#include "text/chat.h"
#include "text/jinja.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <barrier>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

using namespace seppia;
namespace mg = seppia::models::muse_glimmer;

nlohmann::json make_muse_glimmer_config_json(int num_layers = mg::k_default_layers,
                                             bool include_vision = true) {
    nlohmann::json layer_types = nlohmann::json::array();
    nlohmann::json layer_rope_theta = nlohmann::json::array();
    for (int i = 0; i < num_layers; ++i) {
        const bool sliding = mg::is_default_sliding_layer(i);
        layer_types.push_back(sliding ? "sliding_attention" : "full_attention");
        layer_rope_theta.push_back(sliding ? mg::k_default_rope_theta : 0.0f);
    }

    nlohmann::json root = {
        {"architectures", nlohmann::json::array({"MuseGlimmerForConditionalGeneration"})},
        {"model_type", "muse_glimmer"},
        {"image_token_id", mg::k_image_token_id},
        {"video_token_id", mg::k_video_token_id},
        {"text_config",
         {
             {"model_type", "muse_glimmer_text"},
             {"hidden_size", mg::k_default_hidden},
             {"num_hidden_layers", num_layers},
             {"num_attention_heads", mg::k_default_q_heads},
             {"num_key_value_heads", mg::k_default_kv_heads},
             {"head_dim", mg::k_default_head_dim},
             {"intermediate_size", mg::k_default_inter_size},
             {"vocab_size", mg::k_default_vocab_size},
             {"sliding_window", mg::k_default_sliding_window_tokens},
             {"max_position_embeddings", mg::k_default_max_pos_tokens},
             {"rms_norm_eps", mg::k_default_rms_norm_eps},
             {"post_norm_eps", mg::k_default_post_norm_eps},
             {"qk_scale_factor", mg::k_default_qk_scale_factor},
             {"output_multiplier", mg::k_default_output_multiplier},
             {"final_logit_softcapping", mg::k_default_final_logit_softcapping},
             {"rope_parameters",
              {{"rope_theta", mg::k_default_rope_theta}, {"rope_type", "default"}}},
             {"layer_types", std::move(layer_types)},
             {"layer_rope_theta", std::move(layer_rope_theta)},
         }},
    };
    if (include_vision) {
        root["vision_config"] = {
            {"model_type", "muse_glimmer_vision"},
            {"hidden_size", mg::k_vision_hidden},
            {"num_hidden_layers", mg::k_vision_layers},
            {"num_attention_heads", mg::k_vision_heads},
            {"intermediate_size", mg::k_vision_inter_size},
            {"patch_size", mg::k_vision_patch_size},
            {"use_ij_pos_encoding", true},
        };
    }
    return root;
}

void write_synthetic_muse_glimmer_gguf(const std::filesystem::path& path,
                                       int num_layers = mg::k_default_layers,
                                       int pattern_len_override = -1,
                                       bool bad_pattern_type = false) {
    test::GgufWriter w;
    w.header(0, 16);
    w.kv_str("general.architecture", "muse-glimmer");
    w.kv_u32("muse-glimmer.block_count", static_cast<uint32_t>(num_layers));
    w.kv_u32("muse-glimmer.embedding_length", static_cast<uint32_t>(mg::k_default_hidden));
    w.kv_u32("muse-glimmer.feed_forward_length", static_cast<uint32_t>(mg::k_default_inter_size));
    w.kv_u32("muse-glimmer.attention.head_count", static_cast<uint32_t>(mg::k_default_q_heads));
    w.kv_u32("muse-glimmer.attention.head_count_kv",
             static_cast<uint32_t>(mg::k_default_kv_heads));
    w.kv_u32("muse-glimmer.attention.key_length", static_cast<uint32_t>(mg::k_default_head_dim));
    w.kv_u32("muse-glimmer.vocab_size", static_cast<uint32_t>(mg::k_default_vocab_size));
    w.kv_u32("muse-glimmer.context_length", static_cast<uint32_t>(mg::k_default_max_pos_tokens));
    w.kv_u32("muse-glimmer.attention.sliding_window",
             static_cast<uint32_t>(mg::k_default_sliding_window_tokens));
    w.kv_f32("muse-glimmer.rope.freq_base", mg::k_default_rope_theta);
    w.kv_f32("muse-glimmer.rope.freq_base_swa", mg::k_default_rope_theta);
    w.kv_f32("muse-glimmer.attention.layer_norm_rms_epsilon", mg::k_default_rms_norm_eps);
    w.kv_f32("muse-glimmer.logit_scale", mg::k_default_output_multiplier);
    w.kv_f32("muse-glimmer.final_logit_softcapping", mg::k_default_final_logit_softcapping);

    const int plen = pattern_len_override >= 0 ? pattern_len_override : num_layers;
    if (bad_pattern_type) {
        std::vector<std::string> bad(static_cast<std::size_t>(plen), "swa");
        w.kv_str_array("muse-glimmer.attention.sliding_window_pattern", bad);
    } else {
        std::vector<bool> pattern(static_cast<std::size_t>(plen), false);
        for (int i = 0; i < plen; ++i) {
            pattern[static_cast<std::size_t>(i)] = mg::is_default_sliding_layer(i);
        }
        std::vector<uint8_t> raw_bools(pattern.size());
        for (std::size_t i = 0; i < pattern.size(); ++i) raw_bools[i] = pattern[i] ? 1u : 0u;
        w.kv_header("muse-glimmer.attention.sliding_window_pattern", gguf::ValueType::array);
        w.pod<uint32_t>(static_cast<uint32_t>(gguf::ValueType::bool_));
        w.pod<uint64_t>(static_cast<uint64_t>(raw_bools.size()));
        w.raw(raw_bools.data(), raw_bools.size());
    }

    w.pad_to(32);
    w.write_to(path);
}

void test_arch_defaults_and_validation() {
    const mg::ArchParams arch = mg::default_arch_params();
    arch.validate();

    SEPPIA_TEST_EQ(arch.hidden, 6656);
    SEPPIA_TEST_EQ(arch.num_layers, 52);
    SEPPIA_TEST_EQ(arch.q_heads, 32);
    SEPPIA_TEST_EQ(arch.kv_heads, 2);
    SEPPIA_TEST_EQ(arch.head_dim, 128);
    SEPPIA_TEST_EQ(arch.gqa(), 16);
    SEPPIA_TEST_EQ(arch.q_dim(), 4096);
    SEPPIA_TEST_EQ(arch.kv_dim(), 256);
    SEPPIA_TEST_EQ(arch.qkvg_dim(), 8704);
    SEPPIA_TEST_EQ(arch.inter_size, 19968);
    SEPPIA_TEST_EQ(arch.vocab_size, 202048);
    SEPPIA_TEST_EQ(arch.sliding_window_tokens, 2048);
    SEPPIA_TEST_EQ(arch.num_sliding_layers(), 39);
    SEPPIA_TEST_EQ(arch.num_full_layers(), 13);
    SEPPIA_TEST_NEAR(arch.rms_norm_eps, 1e-5f, 1e-10f);
    SEPPIA_TEST_NEAR(arch.post_norm_eps, 1e-8f, 1e-12f);
    SEPPIA_TEST_NEAR(arch.qk_scale_factor, 3.87f, 1e-6f);
    SEPPIA_TEST_NEAR(arch.output_multiplier, 1.0f / std::sqrt(26.0f), 1e-6f);
    SEPPIA_TEST_NEAR(arch.final_logit_softcapping, 20.0f, 1e-6f);
    SEPPIA_TEST_EQ(arch.rope_kind, RopeKind::neox);
    SEPPIA_TEST_CHECK(arch.has_centered_layer_norms);
    SEPPIA_TEST_CHECK(!mg::k_final_norm_is_centered);
    SEPPIA_TEST_EQ(mg::swa_ring_slot_bytes(arch), std::size_t{81788928});
    SEPPIA_TEST_EQ(mg::swa_ring_slot_bytes(arch), std::size_t{78} << 20);

    for (int i = 0; i < arch.num_layers; ++i) {
        const bool expected_sliding = (i % 4) != 3;
        SEPPIA_TEST_EQ(arch.layer_is_sliding(i), expected_sliding);
        SEPPIA_TEST_EQ(arch.layer_uses_rope(i), expected_sliding);
        SEPPIA_TEST_NEAR(arch.rope_theta_for(i), expected_sliding ? 500000.0f : 0.0f, 1e-6f);
    }

    SEPPIA_TEST_CHECK(mg::is_supported_kv_format(kv::Format::bf16));
    SEPPIA_TEST_CHECK(mg::is_supported_kv_format(kv::Format::fp8));
    SEPPIA_TEST_CHECK(mg::is_supported_kv_format(kv::Format::int8));
    SEPPIA_TEST_CHECK(mg::is_supported_kv_format(kv::Format::seal4));
    SEPPIA_TEST_CHECK(mg::is_supported_kv_format(kv::Format::seal42));
    SEPPIA_TEST_CHECK(mg::is_supported_kv_format(kv::Format::seal3));
    SEPPIA_TEST_CHECK(mg::is_supported_kv_format(kv::Format::seal2));
    SEPPIA_TEST_CHECK(!mg::is_supported_kv_format(kv::Format::k8v4));
    SEPPIA_TEST_CHECK(!mg::is_supported_kv_format(kv::Format::int4));
    SEPPIA_TEST_CHECK(!mg::is_supported_kv_format(kv::Format::fp4));
    SEPPIA_TEST_CHECK(!mg::is_supported_kv_format(kv::Format::tq4));
    SEPPIA_TEST_CHECK(!mg::is_supported_kv_format(kv::Format::tq3));

    auto expect_invalid = [](auto mutate) {
        mg::ArchParams bad = mg::default_arch_params();
        mutate(bad);
        SEPPIA_TEST_THROWS(bad.validate(), std::invalid_argument);
    };
    expect_invalid([](mg::ArchParams& a) { a.hidden = 0; });
    expect_invalid([](mg::ArchParams& a) { a.q_heads = 31; });
    expect_invalid([](mg::ArchParams& a) { a.head_dim = 127; });
    expect_invalid([](mg::ArchParams& a) { a.rms_norm_eps = 0.0f; });
    expect_invalid([](mg::ArchParams& a) { a.rms_norm_eps = std::numeric_limits<float>::quiet_NaN(); });
    expect_invalid([](mg::ArchParams& a) { a.post_norm_eps = -1e-8f; });
    expect_invalid([](mg::ArchParams& a) { a.qk_scale_factor = 0.0f; });
    expect_invalid([](mg::ArchParams& a) { a.output_multiplier = 0.0f; });
    expect_invalid([](mg::ArchParams& a) { a.final_logit_softcapping = -1.0f; });
    expect_invalid([](mg::ArchParams& a) { a.rope_kind = RopeKind::alibi_rel; });
    expect_invalid([](mg::ArchParams& a) { a.is_sliding.pop_back(); });
    expect_invalid([](mg::ArchParams& a) { a.layer_rope_theta.pop_back(); });
    expect_invalid([](mg::ArchParams& a) { a.sliding_window_tokens = 0; });
    expect_invalid([](mg::ArchParams& a) { a.layer_rope_theta[0] = 0.0f; });
    expect_invalid([](mg::ArchParams& a) { a.layer_rope_theta[3] = 500000.0f; });
}

void test_json_and_gguf_probe() {
    const models::Family& fam = mg::family();
    SEPPIA_TEST_EQ(fam.id, models::ArchFamily::muse_glimmer);
    SEPPIA_TEST_EQ(fam.name, std::string_view("muse_glimmer"));
    const models::Family* found = models::find_family(models::ArchFamily::muse_glimmer);
    SEPPIA_TEST_CHECK(found != nullptr);
    SEPPIA_TEST_EQ(found->id, fam.id);
    SEPPIA_TEST_EQ(found->name, fam.name);
    SEPPIA_TEST_EQ(models::classify_arch("muse_glimmer"), models::ArchFamily::muse_glimmer);
    SEPPIA_TEST_EQ(models::classify_arch("muse_glimmer_text"), models::ArchFamily::muse_glimmer);
    SEPPIA_TEST_EQ(models::classify_arch("MuseGlimmerForConditionalGeneration"),
                   models::ArchFamily::muse_glimmer);
    SEPPIA_TEST_EQ(models::classify_arch("muse-glimmer"), models::ArchFamily::muse_glimmer);

    SEPPIA_TEST_CHECK(fam.default_sampling != nullptr);
    const Sampling def_sampling = fam.default_sampling();
    SEPPIA_TEST_NEAR(def_sampling.temperature, 1.0f, 1e-6f);
    SEPPIA_TEST_NEAR(def_sampling.top_p, 0.95f, 1e-6f);
    SEPPIA_TEST_EQ(def_sampling.top_k, 64);

    test::TempDir tmp("seppia_test_mg_probe");

    const auto hf_dir = tmp.child("hf");
    test::write_text_file(hf_dir / "config.json", make_muse_glimmer_config_json().dump());
    const models::DetectedModel det_hf = models::detect_model(hf_dir);
    SEPPIA_TEST_EQ(det_hf.family, models::ArchFamily::muse_glimmer);
    SEPPIA_TEST_EQ(det_hf.config.hidden, 6656);
    SEPPIA_TEST_EQ(det_hf.config.num_layers, 52);
    SEPPIA_TEST_EQ(det_hf.config.full_visits, 13);
    SEPPIA_TEST_EQ(det_hf.config.sliding_visits, 39);
    SEPPIA_TEST_EQ(det_hf.config.sliding_window, 2048);
    SEPPIA_TEST_EQ(det_hf.config.rope_kind, RopeKind::neox);
    SEPPIA_TEST_CHECK(det_hf.config.has_vision);

    const mg::ArchParams hf_arch = mg::load_arch_params(hf_dir);
    SEPPIA_TEST_EQ(hf_arch.rope_kind, RopeKind::neox);
    SEPPIA_TEST_CHECK(hf_arch.has_centered_layer_norms);
    SEPPIA_TEST_NEAR(hf_arch.post_norm_eps, 1e-8f, 1e-12f);
    SEPPIA_TEST_NEAR(hf_arch.qk_scale_factor, 3.87f, 1e-6f);

    {
        nlohmann::json bad = make_muse_glimmer_config_json(8);
        bad["text_config"]["layer_types"].push_back("sliding_attention");
        SEPPIA_TEST_THROWS(
            mg::parse_arch_json(models::JsonProbeView{bad, bad["text_config"]}),
            std::invalid_argument);
    }
    {
        nlohmann::json bad = make_muse_glimmer_config_json(8);
        bad["text_config"]["layer_types"][0] = "linear_attention";
        SEPPIA_TEST_THROWS(
            mg::parse_arch_json(models::JsonProbeView{bad, bad["text_config"]}),
            std::invalid_argument);
    }
    {
        nlohmann::json bad = make_muse_glimmer_config_json(8);
        bad["text_config"]["layer_rope_theta"][3] = 500000.0f;
        SEPPIA_TEST_THROWS(
            mg::parse_arch_json(models::JsonProbeView{bad, bad["text_config"]}),
            std::invalid_argument);
    }

    const auto gguf_path = tmp.child("muse_glimmer.gguf");
    write_synthetic_muse_glimmer_gguf(gguf_path);
    const models::DetectedModel det_gguf = models::detect_model(gguf_path);
    SEPPIA_TEST_EQ(det_gguf.family, models::ArchFamily::muse_glimmer);
    SEPPIA_TEST_EQ(det_gguf.config.hidden, 6656);
    SEPPIA_TEST_EQ(det_gguf.config.num_layers, 52);
    SEPPIA_TEST_EQ(det_gguf.config.full_visits, 13);
    SEPPIA_TEST_EQ(det_gguf.config.sliding_visits, 39);
    SEPPIA_TEST_EQ(det_gguf.config.rope_kind, RopeKind::interleaved);

    const mg::ArchParams gguf_arch = mg::load_arch_params(gguf_path);
    SEPPIA_TEST_EQ(gguf_arch.rope_kind, RopeKind::interleaved);
    SEPPIA_TEST_CHECK(!gguf_arch.has_centered_layer_norms);
    SEPPIA_TEST_EQ(gguf_arch.num_sliding_layers(), 39);
    SEPPIA_TEST_EQ(gguf_arch.num_full_layers(), 13);
    SEPPIA_TEST_NEAR(gguf_arch.output_multiplier, mg::k_default_output_multiplier, 1e-6f);
    SEPPIA_TEST_NEAR(gguf_arch.final_logit_softcapping, 20.0f, 1e-6f);

    const auto bad_len_gguf = tmp.child("bad_len.gguf");
    write_synthetic_muse_glimmer_gguf(bad_len_gguf, 8, 7, false);
    SEPPIA_TEST_THROWS(mg::load_arch_params(bad_len_gguf), std::invalid_argument);

    const auto bad_type_gguf = tmp.child("bad_type.gguf");
    write_synthetic_muse_glimmer_gguf(bad_type_gguf, 8, 8, true);
    SEPPIA_TEST_THROWS(mg::load_arch_params(bad_type_gguf), std::invalid_argument);

    models::FootprintProbeInput fpin{};
    fpin.config = det_hf.config;
    fpin.facts.cc_major = 12;
    fpin.facts.has_fp8 = true;
    fpin.profile.precision.kv = kv::Format::fp8;
    const gpu::ModelFootprint fp = models::probe_footprint(det_hf, fpin);

    SEPPIA_TEST_EQ(fp.default_kv_format, kv::Format::fp8);
    SEPPIA_TEST_CHECK(fp.prefer_default_kv_format);
    SEPPIA_TEST_CHECK(fp.has_slot_checkpoints);
    SEPPIA_TEST_EQ(fp.bytes_per_slot_state, std::size_t{78} << 20);
    SEPPIA_TEST_EQ(fp.bytes_per_checkpoint, std::size_t{78} << 20);
    SEPPIA_TEST_CHECK(fp.vision_dynamic_peak_bytes >= (std::size_t{294} << 20));

    models::FootprintProbeInput gguf_fpin = fpin;
    gguf_fpin.model_path = gguf_path;
    gguf_fpin.config = det_gguf.config;
    const gpu::ModelFootprint fp_gguf = models::probe_footprint(det_gguf, gguf_fpin);
    SEPPIA_TEST_EQ(fp_gguf.bytes_per_slot_state, std::size_t{78} << 20);
    SEPPIA_TEST_EQ(fp_gguf.bytes_per_checkpoint, std::size_t{78} << 20);

    const auto fp8_idx = static_cast<std::size_t>(kv::Format::fp8);
    const std::size_t expected_fp8_page =
        std::size_t{13} *
        kernels::attn::gqa_visit_bytes(kv::Format::fp8, kernels::attn::k_kv_page_tokens, 2, 128);
    SEPPIA_TEST_EQ(fp.kv_by_format[fp8_idx].bytes_per_page, expected_fp8_page);
    SEPPIA_TEST_EQ(fp.kv_by_format[static_cast<std::size_t>(kv::Format::k8v4)].bytes_per_page,
                   std::size_t{0});
    SEPPIA_TEST_EQ(fp.kv_by_format[static_cast<std::size_t>(kv::Format::tq4)].bytes_per_page,
                   std::size_t{0});

    fpin.profile.precision.kv = kv::Format::seal4;
    const gpu::ModelFootprint fp_seal = models::probe_footprint(det_hf, fpin);
    SEPPIA_TEST_CHECK(fp_seal.bytes_per_checkpoint > (std::size_t{78} << 20));

    for (const kv::Format fmt :
         {kv::Format::seal4, kv::Format::seal42, kv::Format::seal3, kv::Format::seal2}) {
        SEPPIA_TEST_EQ(mg::batch_branch_mode(0, fmt), models::BranchMode::checkpointed);
        SEPPIA_TEST_CHECK(mg::batch_checkpoint_slots(false, 0, 0, fmt) > 0);
        SEPPIA_TEST_EQ(mg::batch_branch_mode(39, fmt), models::BranchMode::checkpointed);
    }
    for (const kv::Format fmt : {kv::Format::bf16, kv::Format::fp8, kv::Format::int8}) {
        SEPPIA_TEST_EQ(mg::batch_branch_mode(0, fmt), models::BranchMode::any_page);
        SEPPIA_TEST_EQ(mg::batch_checkpoint_slots(false, 0, 0, fmt), 0);
        SEPPIA_TEST_EQ(mg::batch_branch_mode(39, fmt), models::BranchMode::checkpointed);
        SEPPIA_TEST_CHECK(mg::batch_checkpoint_slots(false, 0, 39, fmt) > 0);
    }

    const auto full_only_dir = tmp.child("hf_full_only");
    nlohmann::json full_only_cfg = make_muse_glimmer_config_json(4, false);
    full_only_cfg["text_config"]["layer_types"] = {
        "full_attention", "full_attention", "full_attention", "full_attention"};
    full_only_cfg["text_config"]["layer_rope_theta"] = {0.0f, 0.0f, 0.0f, 0.0f};
    test::write_text_file(full_only_dir / "config.json", full_only_cfg.dump());
    const models::DetectedModel det_full_only = models::detect_model(full_only_dir);
    SEPPIA_TEST_EQ(det_full_only.config.sliding_visits, 0);
    SEPPIA_TEST_EQ(det_full_only.config.full_visits, 4);
    models::FootprintProbeInput fpin_full{};
    fpin_full.config = det_full_only.config;
    fpin_full.facts.cc_major = 12;
    fpin_full.facts.has_fp8 = true;
    fpin_full.profile.precision.kv = kv::Format::seal4;
    const gpu::ModelFootprint fp_full_seal = models::probe_footprint(det_full_only, fpin_full);
    SEPPIA_TEST_CHECK(fp_full_seal.has_slot_checkpoints);
    SEPPIA_TEST_CHECK(fp_full_seal.bytes_per_checkpoint > 0);
    fpin_full.profile.precision.kv = kv::Format::fp8;
    const gpu::ModelFootprint fp_full_fp8 = models::probe_footprint(det_full_only, fpin_full);
    SEPPIA_TEST_CHECK(!fp_full_fp8.has_slot_checkpoints);
    SEPPIA_TEST_EQ(fp_full_fp8.bytes_per_checkpoint, std::size_t{0});
}

void test_hf_canonical_legacy_and_gguf_names() {
    const mg::ArchParams params = mg::default_arch_params();

    const std::array<std::string_view, 19> canonical_keys = {
        "model.language_model.embed_tokens.weight",
        "model.language_model.embed_tokens.weight_scale",
        "model.language_model.embed_tokens.weight_scale_2",
        "model.language_model.layers.0.input_layernorm.weight",
        "model.language_model.layers.0.post_attention_layernorm.weight",
        "model.language_model.layers.0.pre_feedforward_layernorm.weight",
        "model.language_model.layers.0.post_feedforward_layernorm.weight",
        "model.language_model.layers.0.self_attn.q_proj.weight",
        "model.language_model.layers.0.self_attn.k_proj.weight",
        "model.language_model.layers.0.self_attn.v_proj.weight",
        "model.language_model.layers.0.self_attn.gate_proj.weight",
        "model.language_model.layers.0.self_attn.o_proj.weight",
        "model.language_model.layers.0.mlp.gate_proj.weight",
        "model.language_model.layers.0.mlp.gate_proj.input_scale",
        "model.language_model.layers.0.mlp.up_proj.weight",
        "model.language_model.layers.0.mlp.down_proj.weight",
        "model.language_model.norm.weight",
        "lm_head.weight",
        "model.vision_tower.layers.0.attn.q_proj.weight_scale_inv",
    };
    SEPPIA_TEST_EQ(mg::detect_hf_norm_layout(canonical_keys), mg::HfNormLayout::canonical);
    const auto cmap = mg::build_safetensors_key_map(canonical_keys, params);
    SEPPIA_TEST_EQ(cmap.at("token_embd.weight"),
                   std::string("model.language_model.embed_tokens.weight"));
    SEPPIA_TEST_EQ(cmap.at("token_embd.weight_scale_2"),
                   std::string("model.language_model.embed_tokens.weight_scale_2"));
    SEPPIA_TEST_EQ(cmap.at("blk.0.attn_norm.weight"),
                   std::string("model.language_model.layers.0.input_layernorm.weight"));
    SEPPIA_TEST_EQ(cmap.at("blk.0.post_attention_norm.weight"),
                   std::string("model.language_model.layers.0.post_attention_layernorm.weight"));
    SEPPIA_TEST_EQ(cmap.at("blk.0.ffn_norm.weight"),
                   std::string("model.language_model.layers.0.pre_feedforward_layernorm.weight"));
    SEPPIA_TEST_EQ(cmap.at("blk.0.post_ffw_norm.weight"),
                   std::string("model.language_model.layers.0.post_feedforward_layernorm.weight"));
    SEPPIA_TEST_EQ(cmap.at("blk.0.attn_gate.weight"),
                   std::string("model.language_model.layers.0.self_attn.gate_proj.weight"));
    SEPPIA_TEST_EQ(cmap.at("blk.0.ffn_gate.input_scale"),
                   std::string("model.language_model.layers.0.mlp.gate_proj.input_scale"));
    SEPPIA_TEST_EQ(cmap.at("output_norm.weight"), std::string("model.language_model.norm.weight"));
    SEPPIA_TEST_EQ(cmap.at("output.weight"), std::string("lm_head.weight"));

    const auto pre_attn = mg::map_key("model.language_model.layers.0.input_layernorm.weight", params);
    const auto post_attn =
        mg::map_key("model.language_model.layers.0.post_attention_layernorm.weight", params);
    const auto pre_ffn =
        mg::map_key("model.language_model.layers.0.pre_feedforward_layernorm.weight", params);
    const auto post_ffn =
        mg::map_key("model.language_model.layers.0.post_feedforward_layernorm.weight", params);
    const auto final_norm = mg::map_key("model.language_model.norm.weight", params);
    SEPPIA_TEST_CHECK(pre_attn.has_value() && post_attn.has_value() && pre_ffn.has_value() &&
                      post_ffn.has_value() && final_norm.has_value());
    SEPPIA_TEST_CHECK(mg::is_centered_hf_norm(pre_attn->norm_role));
    SEPPIA_TEST_CHECK(mg::is_centered_hf_norm(post_attn->norm_role));
    SEPPIA_TEST_CHECK(mg::is_centered_hf_norm(pre_ffn->norm_role));
    SEPPIA_TEST_CHECK(mg::is_centered_hf_norm(post_ffn->norm_role));
    SEPPIA_TEST_CHECK(!mg::is_centered_hf_norm(final_norm->norm_role));
    SEPPIA_TEST_NEAR(mg::norm_eps_for(pre_attn->norm_role, params), 1e-5f, 1e-10f);
    SEPPIA_TEST_NEAR(mg::norm_eps_for(post_attn->norm_role, params), 1e-8f, 1e-12f);
    SEPPIA_TEST_NEAR(mg::norm_eps_for(pre_ffn->norm_role, params), 1e-5f, 1e-10f);
    SEPPIA_TEST_NEAR(mg::norm_eps_for(post_ffn->norm_role, params), 1e-8f, 1e-12f);
    SEPPIA_TEST_NEAR(mg::norm_eps_for(final_norm->norm_role, params), 1e-5f, 1e-10f);

    const std::array<std::string_view, 5> legacy_keys = {
        "model.layers.0.input_layernorm.weight",
        "model.layers.0.post_attn_norm.weight",
        "model.layers.0.post_attention_layernorm.weight",
        "model.layers.0.post_ffn_norm.weight",
        "model.norm.weight",
    };
    SEPPIA_TEST_EQ(mg::detect_hf_norm_layout(legacy_keys), mg::HfNormLayout::legacy);
    const auto lmap = mg::build_safetensors_key_map(legacy_keys, params);
    SEPPIA_TEST_EQ(lmap.at("blk.0.attn_norm.weight"),
                   std::string("model.layers.0.input_layernorm.weight"));
    SEPPIA_TEST_EQ(lmap.at("blk.0.post_attention_norm.weight"),
                   std::string("model.layers.0.post_attn_norm.weight"));
    SEPPIA_TEST_EQ(lmap.at("blk.0.ffn_norm.weight"),
                   std::string("model.layers.0.post_attention_layernorm.weight"));
    SEPPIA_TEST_EQ(lmap.at("blk.0.post_ffw_norm.weight"),
                   std::string("model.layers.0.post_ffn_norm.weight"));
    SEPPIA_TEST_EQ(lmap.at("output_norm.weight"), std::string("model.norm.weight"));

    const auto qn = mg::map_key(mg::gguf_block_key(3, "attn_q_norm.weight"), params);
    const auto kn = mg::map_key(mg::gguf_block_key(3, "attn_k_norm.weight"), params);
    SEPPIA_TEST_CHECK(qn.has_value() && qn->norm_role == mg::NormRole::q_norm);
    SEPPIA_TEST_CHECK(kn.has_value() && kn->norm_role == mg::NormRole::k_norm);
    SEPPIA_TEST_CHECK(!mg::is_centered_hf_norm(qn->norm_role));
    SEPPIA_TEST_CHECK(mg::is_vision_key("model.vision_projection.weight"));
    SEPPIA_TEST_CHECK(mg::is_vision_key("mm.0.weight"));
    SEPPIA_TEST_CHECK(mg::is_ignored_key("model.language_model.layers.0.self_attn.rotary_emb.inv_freq"));

    SEPPIA_TEST_THROWS(
        mg::map_key("model.language_model.layers.52.input_layernorm.weight", params),
        std::invalid_argument);
    const std::array<std::string_view, 2> dup_keys = {
        "model.language_model.norm.weight",
        "model.norm.weight",
    };
    SEPPIA_TEST_THROWS(mg::build_safetensors_key_map(dup_keys, params), std::invalid_argument);
}

void test_jinja_sameas_and_unique() {
    using Json = nlohmann::ordered_json;
    const text::JinjaTemplate sameas_tmpl(
        "{{ f is sameas false }}|"
        "{{ t is sameas true }}|"
        "{{ n is sameas none }}|"
        "{{ z is sameas false }}|"
        "{{ one is sameas true }}|"
        "{{ empty is sameas false }}|"
        "{{ n is sameas false }}|"
        "{{ missing is sameas false }}|"
        "{{ missing is not sameas false }}|"
        "{{ arr is sameas arr }}|"
        "{{ arr is sameas [1] }}");
    const Json ctx = {
        {"f", false},
        {"t", true},
        {"n", nullptr},
        {"z", 0},
        {"one", 1},
        {"empty", ""},
        {"arr", Json::array({1})},
    };
    SEPPIA_TEST_EQ(sameas_tmpl.render(ctx),
                   std::string("True|True|True|False|False|False|False|False|True|True|False"));

    const text::JinjaTemplate unique_tmpl(
        "{{ items | unique(case_sensitive=true) | join(',') }}|"
        "{{ items | unique(case_sensitive=false) | join(',') }}");
    const Json uctx = {{"items", Json::array({"Alpha", "beta", "Alpha", "alpha", "beta"})}};
    SEPPIA_TEST_EQ(unique_tmpl.render(uctx), std::string("Alpha,beta,alpha|Alpha,beta"));
}

void test_verbatim_chat_template_and_prompt_metadata() {
    using Json = nlohmann::ordered_json;

    const mg::PromptMetadata& meta = mg::prompt_metadata();
    SEPPIA_TEST_EQ(meta.recipient_prefix, std::string_view(" to="));
    SEPPIA_TEST_EQ(meta.message_sep, std::string_view("<|message|>"));
    SEPPIA_TEST_EQ(meta.structured_output_header, std::string_view("to=user<|message|>"));
    SEPPIA_TEST_EQ(meta.required_stop_ids[0], mg::k_eos_token_id);
    SEPPIA_TEST_EQ(meta.required_stop_ids[1], mg::k_eot_token_id);
    SEPPIA_TEST_CHECK(meta.allow_bare_recipient_switch);
    SEPPIA_TEST_CHECK(meta.inject_json_schema_in_system);
    SEPPIA_TEST_CHECK(!meta.supports_disable_thinking);

    SEPPIA_TEST_EQ(mg::reasoning_strength_for("").value(), 512);
    SEPPIA_TEST_EQ(mg::reasoning_strength_for("low").value(), 8);
    SEPPIA_TEST_EQ(mg::reasoning_strength_for("medium").value(), 32);
    SEPPIA_TEST_EQ(mg::reasoning_strength_for("high").value(), 256);
    SEPPIA_TEST_EQ(mg::reasoning_strength_for("xhigh").value(), 512);
    SEPPIA_TEST_CHECK(!mg::reasoning_strength_for("none").has_value());

    const text::ChatFormat fmt = test::make_muse_glimmer_chat_format();
    SEPPIA_TEST_EQ(fmt.dialect().name, std::string_view("muse_glimmer"));
    SEPPIA_TEST_EQ(fmt.dialect().effort_policy, text::EffortPolicy::four_tier_lmhx);

    const auto bos_id = fmt.tokenizer().bos_token_id();
    const auto eos_id = fmt.tokenizer().token_id("<|end_of_text|>");
    const auto eot_id = fmt.tokenizer().token_id("<|eot|>");
    SEPPIA_TEST_CHECK(bos_id.has_value() && eos_id.has_value() && eot_id.has_value());

    const std::vector<int32_t> stops = fmt.stop_ids();
    SEPPIA_TEST_CHECK(std::find(stops.begin(), stops.end(), *eos_id) != stops.end());
    SEPPIA_TEST_CHECK(std::find(stops.begin(), stops.end(), *eot_id) != stops.end());
    const text::ChatFormat::GrammarSpec gspec = fmt.grammar_spec();
    SEPPIA_TEST_CHECK(std::find(gspec.hard_stop_ids.begin(), gspec.hard_stop_ids.end(), *eos_id) !=
                      gspec.hard_stop_ids.end());
    SEPPIA_TEST_CHECK(std::find(gspec.hard_stop_ids.begin(), gspec.hard_stop_ids.end(), *eot_id) !=
                      gspec.hard_stop_ids.end());

    const Json basic_msgs = Json::array({
        {{"role", "system"}, {"content", "Reasoning effort should stay focused."}},
        {{"role", "user"}, {"content", "Test <|escape|> and <image> and <video>"}},
    });
    text::ChatOptions def_opts{};
    def_opts.template_kwargs = Json{{"current_date", "2026-12-20"}};
    const text::RenderedPrompt def_rendered = fmt.render(basic_msgs, nullptr, def_opts);

    SEPPIA_TEST_CHECK(mg::has_leading_bos_token(def_rendered.text));
    SEPPIA_TEST_CHECK(!def_rendered.text.starts_with("<|begin_of_text|><|begin_of_text|>"));
    SEPPIA_TEST_CHECK(def_rendered.ids.size() >= 2);
    SEPPIA_TEST_EQ(def_rendered.ids[0], *bos_id);
    SEPPIA_TEST_CHECK(def_rendered.ids[1] != *bos_id);
    SEPPIA_TEST_CHECK(def_rendered.text.find("Reasoning strength should stay focused.") !=
                      std::string::npos);
    SEPPIA_TEST_CHECK(def_rendered.text.find("Reasoning strength: 512.") != std::string::npos);
    SEPPIA_TEST_CHECK(def_rendered.text.find("< |escape|>") != std::string::npos);
    SEPPIA_TEST_CHECK(def_rendered.text.find("< image>") != std::string::npos);
    SEPPIA_TEST_CHECK(def_rendered.text.find("< video>") != std::string::npos);
    SEPPIA_TEST_CHECK(def_rendered.text.ends_with("<|start|>assistant"));

    for (const auto& [effort, strength] :
         std::array<std::pair<std::string_view, std::string_view>, 4>{{
             {"low", "Reasoning strength: 8."},
             {"medium", "Reasoning strength: 32."},
             {"high", "Reasoning strength: 256."},
             {"xhigh", "Reasoning strength: 512."},
         }}) {
        text::ChatOptions opts = def_opts;
        opts.enable_thinking = true;
        opts.reasoning_effort = std::string(effort);
        const text::RenderedPrompt rendered = fmt.render(basic_msgs, nullptr, opts);
        SEPPIA_TEST_CHECK(rendered.text.find(strength) != std::string::npos);
        SEPPIA_TEST_CHECK(rendered.text.ends_with("<|start|>assistant"));
        SEPPIA_TEST_CHECK(rendered.prefill_ids.empty());
    }

    {
        text::ChatOptions no_think = def_opts;
        no_think.enable_thinking = false;
        const text::RenderedPrompt rendered = fmt.render(basic_msgs, nullptr, no_think);
        SEPPIA_TEST_CHECK(rendered.text.find("Reasoning strength: 8.") != std::string::npos);
        SEPPIA_TEST_CHECK(rendered.text.ends_with("<|start|>assistant to=user<|message|>"));
        SEPPIA_TEST_CHECK(rendered.prefill_ids == fmt.no_thinking_prefill());
        const text::Completion parsed =
            fmt.parse(fmt.tokenizer().encode("Direct answer.<|eot|>", true), rendered.prefill_ids);
        SEPPIA_TEST_EQ(parsed.reasoning_content, "");
        SEPPIA_TEST_EQ(parsed.content, "Direct answer.");

        text::ChatOptions no_think_json = no_think;
        no_think_json.constrain_json = true;
        const text::RenderedPrompt rendered_json = fmt.render(basic_msgs, nullptr, no_think_json);
        SEPPIA_TEST_CHECK(rendered_json.text.find("Reasoning strength: 8.") != std::string::npos);
        SEPPIA_TEST_CHECK(rendered_json.text.ends_with("<|start|>assistant to=user<|message|>"));

        for (const std::string_view off_effort : {"none", "off"}) {
            text::ChatOptions off_opts = def_opts;
            off_opts.reasoning_effort = std::string(off_effort);
            const text::RenderedPrompt rendered_off = fmt.render(basic_msgs, nullptr, off_opts);
            SEPPIA_TEST_CHECK(rendered_off.text.find("Reasoning strength: 8.") != std::string::npos);
            SEPPIA_TEST_CHECK(rendered_off.text.ends_with("<|start|>assistant to=user<|message|>"));
            SEPPIA_TEST_CHECK(rendered_off.prefill_ids == fmt.no_thinking_prefill());
        }

        text::ChatOptions bad_opts = def_opts;
        bad_opts.reasoning_effort = "bogus";
        SEPPIA_TEST_THROWS(fmt.render(basic_msgs, nullptr, bad_opts), text::ChatError);
    }

    const Json tools = Json::array({
        {
            {"type", "function"},
            {"function",
             {
                 {"name", "get_weather"},
                 {"description", "Fetch weather"},
                 {"parameters",
                  {{"type", "object"},
                   {"properties", {{"city", {{"type", "string"}}}}},
                   {"required", Json::array({"city"})}}},
             }},
        },
        {
            {"type", "namespace"},
            {"name", "files"},
            {"description", "Workspace files"},
            {"defer_loading", true},
            {"tools",
             Json::array({
                 {{"type", "function"},
                  {"function",
                   {{"name", "read"},
                    {"description", "Read file"},
                    {"defer_loading", false},
                    {"parameters", {{"type", "object"}, {"properties", Json::object()}}}}}},
                 {{"type", "function"},
                  {"function",
                   {{"name", "search"},
                    {"description", "Search files"},
                    {"parameters", {{"type", "object"}, {"properties", Json::object()}}}}}},
             })},
        },
        {
            {"type", "namespace"},
            {"name", "files"},
            {"description", "Duplicate namespace recipient check"},
            {"defer_loading", false},
            {"tools", Json::array()},
        },
    });

    const Json tool_msgs = Json::array({
        {{"role", "user"}, {"content", "Check weather in Rome"}},
        {
            {"role", "assistant"},
            {"reasoning_content", "Call weather first."},
            {"content", "Checking now."},
            {"tool_calls",
             Json::array({{{"id", "call_1"},
                           {"type", "function"},
                           {"function",
                            {{"name", "get_weather"}, {"arguments", R"({"city":"Rome"})"}}}}})},
        },
        {{"role", "tool"}, {"tool_call_id", "call_1"}, {"content", "Sunny 22C"}},
    });

    text::ChatOptions schema_opts = def_opts;
    schema_opts.reasoning_effort = "medium";
    schema_opts.template_kwargs["response_format"] = {
        {"type", "json_schema"},
        {"json_schema",
         {{"name", "weather_reply"},
          {"schema",
           {{"type", "object"}, {"properties", {{"temp_c", {{"type", "integer"}}}}}}}}},
    };
    const text::RenderedPrompt tool_rendered = fmt.render(tool_msgs, tools, schema_opts);

    SEPPIA_TEST_CHECK(tool_rendered.text.find("\"files.read\"") != std::string::npos);
    SEPPIA_TEST_CHECK(tool_rendered.text.find("\"files.search\"") == std::string::npos);
    SEPPIA_TEST_CHECK(tool_rendered.text.find("\"has_deferred_functions\": true") !=
                      std::string::npos);
    SEPPIA_TEST_CHECK(
        tool_rendered.text.find(
            "# Valid recipients: \"self\", \"commentary\", \"[func_name] (e.g., get_weather)\", \"files.*\", \"user\".") !=
        std::string::npos);
    SEPPIA_TEST_CHECK(
        tool_rendered.text.find(
            "In your final response to the user's latest message the output must adhere to the following json schema:") !=
        std::string::npos);
    SEPPIA_TEST_CHECK(tool_rendered.text.find("<|start|>assistant to=self<|message|>Call weather first.<|eom|>") !=
                      std::string::npos);
    SEPPIA_TEST_CHECK(tool_rendered.text.find("<|start|>assistant to=commentary<|message|>Checking now.<|eom|>") !=
                      std::string::npos);
    SEPPIA_TEST_CHECK(tool_rendered.text.find("<atem:invoke name=\"get_weather\">") !=
                      std::string::npos);
    SEPPIA_TEST_CHECK(tool_rendered.text.find("<atem:parameter name=\"city\">Rome</atem:parameter>") !=
                      std::string::npos);
    SEPPIA_TEST_CHECK(tool_rendered.text.find("<tool_output name=\"get_weather\">\nSunny 22C\n</tool_output><|eot|>") !=
                      std::string::npos);

    const std::array<int32_t, 4> dup_bos = {mg::k_bos_token_id, mg::k_bos_token_id, 10, 20};
    const std::vector<int32_t> deduped = mg::guard_double_bos(dup_bos);
    SEPPIA_TEST_EQ(deduped.size(), std::size_t{3});
    SEPPIA_TEST_EQ(deduped[0], mg::k_bos_token_id);
    SEPPIA_TEST_EQ(deduped[1], 10);
    SEPPIA_TEST_EQ(deduped[2], 20);

    const std::array<int32_t, 3> single_bos = {mg::k_bos_token_id, 10, 20};
    const std::vector<int32_t> kept = mg::guard_double_bos(single_bos);
    SEPPIA_TEST_EQ(kept.size(), std::size_t{3});
    SEPPIA_TEST_EQ(kept[0], mg::k_bos_token_id);
}

void test_concurrent_probe_and_chat_tsan() {
    using Json = nlohmann::ordered_json;

    test::TempDir tmp("seppia_test_mg_tsan");
    const auto hf_dir = tmp.child("hf");
    test::write_text_file(hf_dir / "config.json", make_muse_glimmer_config_json().dump());
    const auto gguf_path = tmp.child("mg.gguf");
    write_synthetic_muse_glimmer_gguf(gguf_path);

    const text::ChatFormat fmt = test::make_muse_glimmer_chat_format();
    const mg::ArchParams default_params = mg::default_arch_params();
    const std::array<std::string_view, 5> sample_keys = {
        "model.language_model.embed_tokens.weight",
        "model.language_model.layers.0.input_layernorm.weight",
        "model.language_model.layers.0.post_attention_layernorm.weight",
        "model.language_model.layers.0.pre_feedforward_layernorm.weight",
        "model.language_model.norm.weight",
    };

    const Json tools = Json::array({
        {{"type", "namespace"},
         {"name", "calc"},
         {"description", "Math"},
         {"defer_loading", true},
         {"tools",
          Json::array({
              {{"type", "function"},
               {"function",
                {{"name", "add"},
                 {"description", "Add"},
                 {"defer_loading", false},
                 {"parameters", {{"type", "object"}, {"properties", Json::object()}}}}}},
              {{"type", "function"},
               {"function",
                {{"name", "mul"},
                 {"description", "Mul"},
                 {"parameters", {{"type", "object"}, {"properties", Json::object()}}}}}},
          })}},
    });

    constexpr int k_threads = 12;
    constexpr int k_iters = 12;
    std::barrier start_gate(k_threads);
    std::vector<std::exception_ptr> errors(k_threads);
    std::vector<std::thread> workers;
    workers.reserve(k_threads);

    for (int t = 0; t < k_threads; ++t) {
        workers.emplace_back([&, t] {
            try {
                start_gate.arrive_and_wait();
                constexpr std::array<std::string_view, 4> k_efforts = {"low", "medium", "high",
                                                                       "xhigh"};
                for (int it = 0; it < k_iters; ++it) {
                    const models::DetectedModel det_hf = models::detect_model(hf_dir);
                    SEPPIA_TEST_EQ(det_hf.family, models::ArchFamily::muse_glimmer);
                    const models::DetectedModel det_gguf = models::detect_model(gguf_path);
                    SEPPIA_TEST_EQ(det_gguf.family, models::ArchFamily::muse_glimmer);
                    SEPPIA_TEST_EQ(det_gguf.config.rope_kind, RopeKind::interleaved);

                    models::FootprintProbeInput fpin{};
                    fpin.model_path = gguf_path;
                    fpin.config = det_gguf.config;
                    fpin.facts.cc_major = 12;
                    fpin.facts.has_fp8 = true;
                    const gpu::ModelFootprint fp = models::probe_footprint(det_gguf, fpin);
                    SEPPIA_TEST_EQ(fp.bytes_per_slot_state, std::size_t{78} << 20);

                    const auto mapped = mg::build_safetensors_key_map(sample_keys, default_params);
                    SEPPIA_TEST_EQ(mapped.size(), sample_keys.size());

                    const Json msgs = Json::array({
                        {{"role", "user"},
                         {"content", "Thread " + std::to_string(t) + " iter " + std::to_string(it)}},
                    });
                    text::ChatOptions opts{};
                    opts.reasoning_effort =
                        std::string(k_efforts[static_cast<std::size_t>((t + it) % 4)]);
                    opts.template_kwargs = Json{
                        {"current_date", "2026-12-20"},
                        {"response_format",
                         {{"type", "json_schema"},
                          {"json_schema",
                           {{"schema",
                             {{"type", "object"},
                              {"properties", {{"ok", {{"type", "boolean"}}}}}}}}}}},
                    };
                    const text::RenderedPrompt out = fmt.render(msgs, tools, opts);
                    SEPPIA_TEST_CHECK(mg::has_leading_bos_token(out.text));
                    SEPPIA_TEST_CHECK(out.text.find("\"calc.add\"") != std::string::npos);
                    SEPPIA_TEST_CHECK(out.text.find("\"calc.mul\"") == std::string::npos);
                }
            } catch (...) {
                errors[static_cast<std::size_t>(t)] = std::current_exception();
            }
        });
    }

    for (std::thread& worker : workers) worker.join();
    for (const std::exception_ptr& ep : errors) {
        if (ep) std::rethrow_exception(ep);
    }
}

}  // namespace

int main() {
    return seppia::test::run("models_muse_glimmer", [] {
        test_arch_defaults_and_validation();
        test_json_and_gguf_probe();
        test_hf_canonical_legacy_and_gguf_names();
        test_jinja_sameas_and_unique();
        test_verbatim_chat_template_and_prompt_metadata();
        test_concurrent_probe_and_chat_tsan();
    });
}

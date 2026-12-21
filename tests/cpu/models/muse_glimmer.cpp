#include "models/common/registry.h"
#include "models/muse_glimmer/arch.h"
#include "models/muse_glimmer/names.h"
#include "models/muse_glimmer/probe.h"
#include "models/muse_glimmer/prompt.h"
#include "test_support.h"

namespace {

using namespace seppia;

void test_family_probe_and_names() {
    const models::Family& fam = models::muse_glimmer::family();
    SEPPIA_TEST_CHECK(fam.name == "muse_glimmer");
    SEPPIA_TEST_CHECK(fam.matches_arch("muse_glimmer"));
    const ModelConfig cfg = fam.default_config();
    SEPPIA_TEST_EQ(cfg.hidden, models::muse_glimmer::k_default_hidden);
    const models::muse_glimmer::ArchParams params{};
    SEPPIA_TEST_CHECK(models::muse_glimmer::map_key("model.embed_tokens.weight", params).has_value());
    SEPPIA_TEST_CHECK(models::muse_glimmer::chat_dialect().name == "muse_glimmer");
}

}  // namespace

int main() {
    return seppia::test::run("models_muse_glimmer", [] {
        test_family_probe_and_names();
    });
}

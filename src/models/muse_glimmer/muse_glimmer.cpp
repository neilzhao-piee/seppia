#include "models/muse_glimmer/muse_glimmer.h"

#include "models/common/registry.h"
#include "models/muse_glimmer/internal.h"

#include <memory>
#include <utility>

namespace seppia::models::muse_glimmer {

Runtime::Runtime(const RuntimeConfig& cfg, edit::Plan edit_plan)
    : cfg_(cfg), edit_plan_(std::move(edit_plan)), stream_(cuda::OwnedStream::create()) {
    load_weights();
    init_state();
}

void register_family() {
    register_factory(ArchFamily::muse_glimmer,
                     [](const RuntimeConfig& cfg, edit::Plan edit_plan)
                         -> std::unique_ptr<ModelRuntime> {
                         return std::make_unique<Runtime>(cfg, std::move(edit_plan));
                     });
}

}  // namespace seppia::models::muse_glimmer

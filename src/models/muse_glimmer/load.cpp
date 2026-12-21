#include "models/muse_glimmer/internal.h"
#include "models/muse_glimmer/names.h"
#include "core/check.h"

namespace seppia::models::muse_glimmer {

void Runtime::load_weights() {
    SEPPIA_CHECK(!cfg_.model_path.empty(), "muse_glimmer: empty model_path");
    weights_.params.hidden = cfg_.model.hidden > 0 ? cfg_.model.hidden : k_default_hidden;
    weights_.params.num_layers =
        cfg_.model.num_layers > 0 ? cfg_.model.num_layers : k_default_layers;
    weights_.blocks.resize(static_cast<std::size_t>(weights_.params.num_layers));
}

}  // namespace seppia::models::muse_glimmer

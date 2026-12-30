// gqamoe adapter: registers the architecture, validates and describes the file from its `step35.*` metadata, and loads
// the pack into a GqaMoeModel.
//
// The text-level answers are Step 3.7 Flash's own, read from its tokenizer and chat_template.jinja:
//   - the turn is `<|im_start|>` ROLE, closed by `<|im_end|>`; the model's own turn opens with `assistant` and `<think>`;
//   - the template tells the model to call a tool as `<tool_call>\n<function=NAME>\n<parameter=P>\nVALUE\n</parameter>\n
//     </function>\n</tool_call>`, the form the Qwen family writes (program/qwen_forms.hpp);
//   - the tokenizer is the deepseek-v3 split (the joyai-llm one, program/tokenizer/pretok_joyai.cpp).
#include "models/gqamoe/adapter.hpp"

#include "basalt/model/flags.hpp"
#include "basalt/program/options.hpp"
#include "basalt/program/qwen_forms.hpp"
#include "basalt/program/tokenizer.hpp"
#include "pretok_cased.hpp"
#include "models/gqamoe/meta.hpp"
#include "models/gqamoe/model.hpp"

#include <memory>

namespace basalt::models::gqamoe {
namespace {

class Adapter : public model::ModelAdapter {
public:
    const char* arch() const override { return kArch; }
    std::string validate(const GgufFile& g) const override { return validate_meta(g); }
    model::ModelDesc describe(const GgufFile& g) const override { return describe_meta(g); }
    std::unique_ptr<model::LoadedModel> make_model() const override { return std::make_unique<GqaMoeModel>(); }

    int max_slots() const override { return 1; }   // one conversation's caches, and no batch window

    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens", "gqamoe"}; }

    // The main card alone: the experts the card does not hold are computed by the CPU pool from pinned RAM.
    program::GpuModes gpu_modes() const override { return {0, 0, 0, false}; }

    PreTokenizer pretokenizer() const override { return {"deepseek-v3", program::tokenizer::pretok_joyai}; }

    model::TokenNames token_names() const override { return {{"<|im_end|>"}, "<|im_start|>", "", "", "assistant", "system"}; }

    program::grammar::ToolForm tool_form() const override { return program::qwen_tool_form(); }
};

// MiniMax M3 splits text as o200k does (llama.cpp's minimax-m2 pre type).
void pretok_minimax(const char* text, size_t size, std::vector<size_t>& ends) {
    program::tokenizer::pretok_cased(text, size, ends, {true, false});
}

// MiniMax M3.1: the turn is `]~b]` ROLE, closed by `[e~[`; the model's own role is `ai`. Its calls close each
// parameter with a tag of the parameter's name, which the tool grammar cannot write, so calls are not constrained.
class MiniMaxAdapter final : public Adapter {
public:
    std::string validate(const GgufFile& g) const override { return validate_minimax(g); }
    model::ModelDesc describe(const GgufFile& g) const override { return describe_minimax(g); }
    PreTokenizer pretokenizer() const override { return {"minimax-m2", pretok_minimax}; }
    model::TokenNames token_names() const override { return {{"[e~["}, "]~b]", "", "", "ai", "system"}; }
    program::grammar::ToolForm tool_form() const override { return {}; }
};

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() {
    // a pack keeps the GGUF's own `general.architecture` in its gguf_kv, which is what the registry looks an adapter up by
    if (model::find_adapter(kGgufArch) == nullptr) model::register_adapter(std::make_unique<Adapter>(), kGgufArch);
    if (model::find_adapter(kMiniMaxArch) == nullptr) model::register_adapter(std::make_unique<MiniMaxAdapter>(), kMiniMaxArch);
    return std::make_unique<Adapter>();
}

}  // namespace basalt::models::gqamoe

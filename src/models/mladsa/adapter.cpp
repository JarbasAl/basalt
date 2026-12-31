// MLA-DSA adapter (DeepSeek V3.2 style, as Xing4.1 Flash and GLM-5.4): registers the architecture, validates and
// describes the file from its own metadata, and loads the pack into a MlaDsaModel.
//
// The text-level answers are each release's own, read from its tokenizer and chat_template.jinja. Xing4.1:
//   - a turn opens with its role's token (`<_system>`, `<_user>`, `<_bot>`, `<_observation>`), a reply ends with
//     `<_end>` (the eos_token of tokenizer_config.json);
//   - a tool call is `<tool_call>NAME<param_key>P</param_key><param_value>V</param_value></tool_call>`;
//   - its thinking is a `<think> .. </think>` block;
//   - the tokenizer.json split is Llama 3's expression, which llama.cpp names `llama-bpe`; its BPE ignores merges for a
//     piece that is a vocabulary entry.
// GLM-5.4's are GLM-5.3's: the glm4 split, `<|assistant|>` turns that `<|endoftext|>` ends, and `<arg_key>` calls.
// The server renders the conversation from the pack's own chat template.
#include "models/mladsa/adapter.hpp"

#include "basalt/model/flags.hpp"
#include "basalt/program/glm_forms.hpp"   // the Llama 3 expression is also glm4's
#include "basalt/program/options.hpp"
#include "models/mladsa/meta.hpp"
#include "models/mladsa/model.hpp"

#include <memory>

namespace basalt::models::mladsa {
namespace {

class Adapter : public model::ModelAdapter {
public:
    const char* arch() const override { return kArch; }
    std::string validate(const GgufFile& g) const override { return validate_meta(g); }
    model::ModelDesc describe(const GgufFile& g) const override { return describe_meta(g); }
    std::unique_ptr<model::LoadedModel> make_model() const override { return std::make_unique<MlaDsaModel>(); }

    // One sequence: the pass has no batch window.
    int max_slots() const override { return 1; }

    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens", "mladsa"}; }

    // The main card alone: the experts the card does not hold are computed by the CPU pool from pinned RAM.
    program::GpuModes gpu_modes() const override { return {0, 0, 0, false}; }

    PreTokenizer pretokenizer() const override { return {"llama-bpe", program::tokenizer::pretok_glm4, true}; }

    model::TokenNames token_names() const override {
        return {{"<_end>", "<_user>", "<_observation>"}, "<_bot>", "", "", "", ""};
    }

    program::grammar::ToolForm tool_form() const override {
        program::grammar::ToolForm f;
        f.call_open = "<tool_call>";
        f.call_close = "</tool_call>";
        f.fn_open = "";
        f.fn_mid = "";
        f.fn_close = "";
        f.param_open = "<param_key>";
        f.param_mid_text = f.param_mid_value = "</param_key><param_value>";
        f.param_close = "</param_value>";
        f.text_end = "</param_value>";
        f.trigger = "<tool_call>";
        return f;
    }
};

// The same model code under a `glm-loop` file's text forms.
class LoopAdapter final : public Adapter {
public:
    PreTokenizer pretokenizer() const override { return {"glm4", program::tokenizer::pretok_glm4, true}; }

    model::TokenNames token_names() const override {
        return {{"<|endoftext|>", "<|user|>", "<|observation|>"}, "<|assistant|>", "", "", "", ""};
    }

    program::grammar::ToolForm tool_form() const override {
        program::grammar::ToolForm f = Adapter::tool_form();
        f.param_open = "<arg_key>";
        f.param_mid_text = f.param_mid_value = "</arg_key><arg_value>";
        f.param_close = f.text_end = "</arg_value>";
        return f;
    }
};

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() {
    // A pack keeps the GGUF's own `general.architecture` in its gguf_kv, which is what the registry looks an adapter up
    // by: an adapter of this model answers to each.
    if (model::find_adapter(kGgufArch) == nullptr) model::register_adapter(std::make_unique<Adapter>(), kGgufArch);
    if (model::find_adapter(kGgufLoopArch) == nullptr) model::register_adapter(std::make_unique<LoopAdapter>(), kGgufLoopArch);
    return std::make_unique<Adapter>();
}

}  // namespace basalt::models::mladsa

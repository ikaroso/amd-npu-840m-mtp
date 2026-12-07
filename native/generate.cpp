#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifdef ONWX_MTP
#include "models/qwen3_8mtp/qwen3_8mtp_npu.hpp"
#include "onwx_mtp_build.hpp"
using ModelEngine = qwen3_8mtp_npu;
#else
#include "models/qwen3_5vl/qwen3_5vl_npu.hpp"
using ModelEngine = qwen3_5vl_npu;
#endif

using Seconds = std::chrono::duration<double>;
namespace fs = std::filesystem;

#ifdef ONWX_MTP
static int mtp_depth() {
    const char* value = std::getenv("ONWX_MTP_DRAFT");
    if (!value) {
        return 0;
    }
    constexpr int max_draft = onwx_mtp_verify_rows - 1;
    if (value[0] < '0' || value[0] > '0' + max_draft || value[1] != '\0') {
        throw std::invalid_argument("ONWX_MTP_DRAFT must be an integer from 0 to " + std::to_string(max_draft));
    }
    return value[0] - '0';
}
#endif

static nlohmann::json load_json(const fs::path& path) {
    std::ifstream file(path);
    if (!file) {
        throw std::runtime_error("cannot read " + path.string());
    }
    return nlohmann::json::parse(file);
}

static int next_token(const buffer<bf16>& logits) {
    if (logits.size() == 0) {
        throw std::runtime_error("engine returned no logits");
    }
    const bf16* begin = logits.data();
    const bf16* end = begin + logits.size();
    const auto best = std::max_element(begin, end, [](bf16 a, bf16 b) {
        return static_cast<float>(a) < static_cast<float>(b);
    });
    return static_cast<int>(best - begin);
}

static nlohmann::json read_weight_header(const fs::path& path) {
    std::ifstream file(path, std::ios::binary);
    std::uint64_t size = 0;
    if (!file.read(reinterpret_cast<char*>(&size), sizeof(size)) || size < 2 || size > 64 * 1024 * 1024) {
        throw std::runtime_error(path.string() + " is missing or has an invalid tensor header");
    }
    std::string header(static_cast<std::size_t>(size), '\0');
    if (!file.read(header.data(), static_cast<std::streamsize>(size))) {
        throw std::runtime_error("model.q4nx has a truncated tensor header");
    }
    auto tensors = nlohmann::json::parse(header);
    if (!tensors.is_object()) {
        throw std::runtime_error("model.q4nx has an invalid tensor header");
    }
    const auto payload_bytes = fs::file_size(path) - sizeof(size) - size;
    for (const auto& [name, tensor] : tensors.items()) {
        if (name == "__metadata__") {
            continue;
        }
        const auto& offsets = tensor.at("data_offsets");
        if (!offsets.is_array() || offsets.size() != 2 || !offsets[0].is_number_unsigned() ||
            !offsets[1].is_number_unsigned() || offsets[0].get<std::uint64_t>() > offsets[1].get<std::uint64_t>() ||
            offsets[1].get<std::uint64_t>() > payload_bytes) {
            throw std::runtime_error("model.q4nx has invalid data offsets for " + name);
        }
    }
    return tensors;
}

static void check_q4nx_weights(const LM_Config& config) {
    const auto model_dir = fs::path(config.model_path);
    const auto tensors = read_weight_header(model_dir / "model.q4nx");
    if (config.get<int>("hidden_size", 0) != 4096 || config.get<int>("num_hidden_layers", 0) != 32) {
#ifdef ONWX_MTP
        throw std::runtime_error("the MTP runner requires a Qwen3.5 9B text checkpoint");
#else
        return;
#endif
    }
    const auto require = [](const nlohmann::json& index, const std::string& name,
                            const char* dtype, int packed_columns = 0) -> const nlohmann::json& {
        const auto it = index.find(name);
        if (it == index.end() || it->value("dtype", std::string{}) != dtype) {
            throw std::runtime_error("model.q4nx missing the required tensor format for " + name);
        }
        const auto& shape = it->at("shape");
        if (packed_columns && (!shape.is_array() || shape.size() != 3 || shape.back() != packed_columns)) {
            throw std::runtime_error("model.q4nx requires Q4_K projections for " + name);
        }
        return shape;
    };
    const int interval = config.get<int>("full_attention_interval", 4);
    if (interval < 1) {
        throw std::runtime_error("invalid Qwen3.5 attention interval");
    }
    // A 32x256 Q4_K tile occupies 4736 bytes and a Q8_0 tile occupies 8704.
    // DeltaNet uses Q8_0 for NPU decode and BF16 for CPU prefill projections.
    for (int layer = 0; layer < 32; ++layer) {
        const auto prefix = "model.layers." + std::to_string(layer) + ".";
        for (const char* suffix : {"mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight"}) {
            require(tensors, prefix + suffix, "I8", 4736);
        }
        if ((layer + 1) % interval) {
            require(tensors, prefix + "linear_attn.qkv_proj.weight", "I8", 4736);
            require(tensors, prefix + "linear_attn.ssm_out_proj.weight", "I8", 4736);
            require(tensors, prefix + "self_attn.gate_proj.weight", "I8", 4736);
            for (const char* name : {"ssm_alpha_proj", "ssm_beta_proj"}) {
                const auto projection = prefix + "linear_attn." + name;
                if (require(tensors, projection + ".weight", "I8") != nlohmann::json::array({1, 16, 8704})) {
                    throw std::runtime_error("model.q4nx requires a Q8_0 decode tensor for " + projection);
                }
                if (require(tensors, projection + ".bf16.weight", "BF16") != nlohmann::json::array({32, 4096})) {
                    throw std::runtime_error("model.q4nx requires a 32x4096 BF16 prefill tensor for " + projection);
                }
            }
        } else {
            for (const char* suffix : {"q_proj.weight", "k_proj.weight", "v_proj.weight", "o_proj.weight"}) {
                require(tensors, prefix + "self_attn." + suffix, "I8", 4736);
            }
        }
    }
#ifdef ONWX_MTP
    if (mtp_depth() > 0) {
        const auto draft = read_weight_header(model_dir / "model.mtp.q4nx");
        const auto projection = [&](const char* suffix, int row_blocks, int column_blocks) {
            const auto name = std::string("model.mtp.") + suffix + ".weight";
            if (require(draft, name, "I8", 4736) != nlohmann::json::array({row_blocks, column_blocks, 4736})) {
                throw std::runtime_error("invalid packed MTP projection shape for " + name);
            }
        };
        projection("fc", 128, 32);
        projection("layers.0.self_attn.q_proj", 256, 16);
        projection("layers.0.self_attn.k_proj", 32, 16);
        projection("layers.0.self_attn.v_proj", 32, 16);
        projection("layers.0.self_attn.o_proj", 128, 16);
        projection("layers.0.mlp.gate_proj", 384, 16);
        projection("layers.0.mlp.up_proj", 384, 16);
        projection("layers.0.mlp.down_proj", 128, 48);
        const auto require_norm = [&](const std::string& name, int size) {
            const auto it = draft.find(name);
            const auto dtype = it != draft.end() ? it->value("dtype", std::string{}) : std::string{};
            if (it == draft.end() || (dtype != "BF16" && dtype != "F32")) {
                throw std::runtime_error("model.mtp.q4nx missing BF16/F32 norm tensor for " + name);
            }
            if (it->at("shape") != nlohmann::json::array({size})) {
                throw std::runtime_error("invalid 9B MTP norm shape for " + name);
            }
        };
        for (const char* name : {"norm", "pre_fc_norm_embedding", "pre_fc_norm_hidden", "layers.0.input_layernorm",
                                 "layers.0.post_attention_layernorm"}) {
            require_norm(std::string("model.mtp.") + name + ".weight", 4096);
        }
        for (const char* name : {"model.mtp.layers.0.self_attn.q_norm.weight", "model.mtp.layers.0.self_attn.k_norm.weight"}) {
            require_norm(name, 256);
        }
    }
#endif
}

static LM_Config read_model_config(const fs::path& model_dir) {
    LM_Config config;
    config.model_path = model_dir.string();
    config._json_config = load_json(model_dir / "config.json");
    if (config._json_config.contains("text_config")) {
        const auto text_config = config._json_config.at("text_config");
        if (!text_config.is_object()) {
            throw std::invalid_argument("text_config must be a JSON object");
        }
        config._json_config.update(text_config);
    }
    if (config.get<int>("hidden_size", 0) == 4096 && config.get<int>("num_hidden_layers", 0) == 32) {
        // RTP offsets of the pinned Qwen3.5 9B decoding graph.
        config._json_config["addr_qk"] = config.get<int>("addr_qk", 53248);
        config._json_config["addr_kv"] = config.get<int>("addr_kv", 53536);
    }
    config._json_config["is_vlm"] = false;
    check_q4nx_weights(config);
    return config;
}

static LM_Config make_config(const fs::path& model_dir, const fs::path& program_root,
                             const std::string& model_name) {
    if (model_name.empty() || model_name != fs::path(model_name).filename() || model_name == "." || model_name == "..") {
        throw std::invalid_argument("MODEL_NAME must be a directory name");
    }
    const fs::path programs = program_root / "xclbins" / model_name;
#ifdef ONWX_MTP
    std::vector<const char*> required_programs;
    if constexpr (onwx_mtp_verify_rows == 4) {
        required_programs = {"attention_prefill.xclbin", "conv.xclbin", "dequant_mm.xclbin",
            "GateDeltaNet_prefill.xclbin", "MTP_layer_fast.xclbin", "attention_layer_4.xclbin",
            "deltanet_layer_4.xclbin", "lm_head_q4k_4.xclbin", "qwen3_5_mtp.switches"};
    } else {
        constexpr bool paired = onwx_mtp_verify_rows == 2;
        required_programs = {"attention_prefill.xclbin", "conv.xclbin", "dequant_mm.xclbin",
            "GateDeltaNet_prefill.xclbin", "MTP_layer.xclbin", "lm_head.xclbin",
            paired ? "attention_layer_2.xclbin" : "attention_layer.xclbin",
            paired ? "deltanet_layer_2.xclbin" : "deltanet_layer.xclbin",
            paired ? "lm_head_2.xclbin" : "lm_head_8.xclbin"};
    }
#else
    const auto required_programs = {"attn.xclbin", "conv.xclbin", "GateDeltaNet_prefill.xclbin", "layer.xclbin",
        "lm_head.xclbin", "mm.xclbin"};
#endif
    for (const char* file : required_programs) {
        if (!fs::is_regular_file(programs / file)) {
            throw std::runtime_error("missing NPU program " + (programs / file).string());
        }
    }
    auto config = read_model_config(model_dir);
    config.model_name = model_name;
    config.exec_path = program_root.string();
    return config;
}

static int check_context(const LM_Config& config, int context) {
    if (context < 4096 || context > config.get<int>("max_position_embeddings", 0)) {
        throw std::invalid_argument("context is outside the supported model limits");
    }
    return context;
}

class TextEngine {
public:
    TextEngine(LM_Config config, int context)
        : context_(check_context(config, context)), vocab_(config.get<int>("vocab_size", 0)),
          device_(0), programs_(device_npu2, &device_), engine_(config, &programs_, context_),
          weights_(config.model_path) {
        const auto eos = config._json_config.value("eos_token_id", nlohmann::json());
        if (eos.is_array()) {
            eos_ = eos.get<std::vector<int>>();
        } else if (eos.is_number_integer()) {
            eos_.push_back(eos.get<int>());
        }
        engine_.load_weights(weights_);
#ifdef ONWX_MTP
        draft_depth_ = mtp_depth();
        if (draft_depth_ > 0 && !engine_.supports_speculation()) {
            throw std::runtime_error("the selected model does not provide an active MTP draft head");
        }
#endif
    }

    nlohmann::json generate(std::vector<int> ids, int requested, bool stop_at_eos,
                            const std::function<void(int)>& emit = {}, bool reuse_prefix = false) {
        if (vocab_ < 1 || requested < 1 || requested > context_ || ids.empty() ||
            ids.size() > static_cast<size_t>(context_ - requested) ||
            std::any_of(ids.begin(), ids.end(), [this](int id) { return id < 0 || id >= vocab_; })) {
            throw std::invalid_argument("token IDs, generation length or context are outside model limits");
        }
        const auto stopped = [&](int id) {
            return stop_at_eos && std::find(eos_.begin(), eos_.end(), id) != eos_.end();
        };
#ifdef ONWX_MTP
        engine_.reset_speculation_stats();
        engine_.set_stop_tokens(stop_at_eos ? eos_ : std::vector<int>{});
#endif
        const bool reuse = reuse_prefix && cached_next_id_ >= 0 && cached_ids_.size() <= ids.size() &&
            std::equal(cached_ids_.begin(), cached_ids_.end(), ids.begin());
        const auto cached_count = reuse ? cached_ids_.size() : 0;
        int first_id = std::exchange(cached_next_id_, -1);
        cached_ids_.clear();
        if (!reuse) {
            engine_.clear_context();
        }
        const auto prefill_started = std::chrono::steady_clock::now();
        if (cached_count < ids.size()) {
            std::vector<int> suffix(ids.begin() + cached_count, ids.end());
            first_id = next_token(engine_.prefill(suffix));
        }
        const auto prefill_ended = std::chrono::steady_clock::now();
        int id = first_id;
        std::vector<int> output{first_id};
        output.reserve(requested);
        if (emit) {
            emit(first_id);
        }
        while (output.size() < static_cast<size_t>(requested) && !stopped(id)) {
#ifdef ONWX_MTP
            const int remaining = requested - static_cast<int>(output.size());
            if (draft_depth_ > 0 && remaining > 1) {
                auto next = engine_.speculate(id, std::min(draft_depth_, remaining - 1));
                if (!next.empty()) {
                    if (next.size() > static_cast<size_t>(remaining)) {
                        throw std::runtime_error("MTP committed more tokens than requested");
                    }
                    for (int token : next) {
                        output.push_back(token);
                        if (emit) {
                            emit(token);
                        }
                    }
                    id = next.back();
                    continue;
                }
            }
#endif
            id = next_token(engine_.forward(id));
            output.push_back(id);
            if (emit) {
                emit(id);
            }
        }
        const auto ended = std::chrono::steady_clock::now();
        if (reuse_prefix) {
            // The last sampled token has not been passed to forward().
            cached_ids_ = ids;
            cached_ids_.insert(cached_ids_.end(), output.begin(), output.end() - 1);
            cached_next_id_ = output.back();
        }
        const double decode_s = Seconds(ended - prefill_ended).count();
        nlohmann::json report = {
            {"engine", "ONWX-OPEN-SOURCE/qwen3.5-xrt"}, {"prompt_tokens", ids.size()},
            {"cached_prompt_tokens", cached_count},
            {"prefill_s", Seconds(prefill_ended - prefill_started).count()},
            {"decode_s", decode_s}, {"decode_tps", decode_s > 0 ? (output.size() - 1) / decode_s : 0},
            {"completion_tokens", output.size()}, {"token_ids", output},
            {"wall_s", Seconds(ended - prefill_started).count()},
            {"finish_reason", stopped(id) ? "stop" : "length"},
        };
#ifdef ONWX_MTP
        report["engine"] = "ONWX-OPEN-SOURCE/qwen3.5-xrt-mtp";
        report["mtp_verify_rows"] = onwx_mtp_verify_rows;
        report["mtp_draft_depth"] = draft_depth_;
        report["mtp_cycles"] = engine_.speculation_cycles();
        report["mtp_acceptance"] = engine_.draft_hit_rate();
        if (engine_.speculation_cycles() > 0) {
            report["mtp_timing"] = engine_.speculation_timing();
        }
#endif
        return report;
    }

private:
    int context_;
    int vocab_;
    std::vector<int> eos_;
    std::vector<int> cached_ids_;
    int cached_next_id_ = -1;
    xrt::device device_;
    npu_xclbin_manager programs_;
    ModelEngine engine_;
    Q4NX weights_;
#ifdef ONWX_MTP
    int draft_depth_ = 0;
#endif
};

static void worker_event(const nlohmann::json& event) {
    std::cerr << "@onwx " << event.dump() << std::endl;
}

static void run_worker(TextEngine& engine) {
    worker_event({{"ready", true}});
    for (std::string line; std::getline(std::cin, line);) {
        try {
            const auto request = nlohmann::json::parse(line);
            const auto result = engine.generate(request.at("token_ids").get<std::vector<int>>(),
                request.at("steps").get<int>(), request.value("stop_at_eos", true),
                [](int id) { worker_event({{"token", id}}); }, request.value("reuse_prefix", true));
            worker_event({{"result", result}});
        } catch (const std::invalid_argument& error) {
            worker_event({{"error", error.what()}});
        }
    }
}

int main(int argc, char** argv) {
    const bool validate_weights = argc == 3 && std::string(argv[1]) == "--check-weights";
    const bool worker = argc == 6 && std::string(argv[4]) == "--worker";
    if (!validate_weights && !worker && (argc < 7 || argc > 9 || (argc == 9 && std::string(argv[8]) != "--stop-at-eos"))) {
        std::cerr << "usage: onwx-npu MODEL_DIR PROGRAM_ROOT MODEL_NAME TOKEN_IDS_JSON STEPS CONTEXT [REPORT [--stop-at-eos]]\n"
                  << "       onwx-npu MODEL_DIR PROGRAM_ROOT MODEL_NAME --worker CONTEXT\n"
                  << "       onwx-npu --check-weights MODEL_DIR\n";
        return 2;
    }
    try {
        if (validate_weights) {
            const auto config = read_model_config(fs::absolute(argv[2]));
            nlohmann::json receipt = {{"status", "ok"}, {"format", "Q4NX"},
                                      {"hidden_size", config.get<int>("hidden_size", 0)}};
#ifdef ONWX_MTP
            receipt["mtp_verify_rows"] = onwx_mtp_verify_rows;
#endif
            std::cout << receipt.dump() << '\n';
            return 0;
        }
        const auto config = make_config(fs::absolute(argv[1]), fs::absolute(argv[2]), argv[3]);
        const auto load_started = std::chrono::steady_clock::now();
        TextEngine engine(config, std::stoi(argv[worker ? 5 : 6]));
        if (worker) {
            run_worker(engine);
            return 0;
        }
        const double load_s = Seconds(std::chrono::steady_clock::now() - load_started).count();
        auto result = engine.generate(load_json(argv[4]).get<std::vector<int>>(), std::stoi(argv[5]), argc == 9);
        result["load_s"] = load_s;
        if (argc >= 8) {
            std::ofstream file(argv[7]);
            if (!(file << result.dump() << '\n')) {
                throw std::runtime_error("could not write the generation report");
            }
        } else {
            std::cout << '\n' << result.dump() << std::endl;
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

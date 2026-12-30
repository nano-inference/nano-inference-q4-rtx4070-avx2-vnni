#include "arg.h"
#include "common.h"
#include "log.h"
#include "nano.h"
#include "chat.h"

#include "server-common.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <random>
#include <set>
#include <sstream>
#include <limits>
#include <cstring>
#include <atomic>
#include <chrono>
#include <iostream>
#include <thread>

#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <unistd.h>

json format_error_response(const std::string & message, const enum error_type type) {
    std::string type_str;
    int code = 500;
    switch (type) {
        case ERROR_TYPE_INVALID_REQUEST:
            type_str = "invalid_request_error";
            code = 400;
            break;
        case ERROR_TYPE_SERVER:
            type_str = "server_error";
            code = 500;
            break;
        case ERROR_TYPE_NOT_SUPPORTED:
            type_str = "not_supported_error";
            code = 501;
            break;
        case ERROR_TYPE_UNAVAILABLE:
            type_str = "unavailable_error";
            code = 503;
            break;
        case ERROR_TYPE_EXCEED_CONTEXT_SIZE:
            type_str = "exceed_context_size_error";
            code = 400;
            break;
    }
    return json {
        {"code", code},
        {"message", message},
        {"type", type_str},
    };
}

//
// server_slot_stats
//

json server_slot_stats::to_json() const {
    json base = {
        {"cache_n",                n_prompt_cached},

        {"prompt_n",               n_prompt_processed},
        {"prompt_ms",              t_prompt_ms()},
        {"prompt_per_token_ms",    t_prompt_per_token_ms()},
        {"prompt_per_second",      n_prompt_tps()},

        {"predicted_n",            n_gen},
        {"predicted_ms",           t_gen_ms()},
        {"predicted_per_token_ms", t_gen_per_token_ms()},
        {"predicted_per_second",   n_gen_tps()},
    };

    if (n_draft_tokens > 0) {
        base["draft_n"]          = n_draft_tokens;
        base["draft_n_accepted"] = n_draft_accepted;
    }

    return base;
}

//
// random string / id
//

std::string random_string() {
    static const std::string str("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz");

    std::random_device rd;
    std::mt19937 generator(rd());

    std::string result(32, ' ');

    for (int i = 0; i < 32; ++i) {
        result[i] = str[generator() % str.size()];
    }

    return result;
}

std::string gen_chatcmplid() {
    return "chatcmpl-" + random_string();
}

std::string gen_tool_call_id() {
    return random_string();
}

json server_model_architecture_json() {
    return {
        {"input_modalities",  json::array({"text"})},
        {"output_modalities", json::array({"text"})},
    };
}

//
// server_tokens implementation
//

server_tokens::server_tokens(const nano_tokens & tokens) : tokens(tokens) {
}

nano_pos server_tokens::pos_next(int64_t n_tokens) const {
    if (n_tokens < 0) {
        return tokens.size();
    }
    return n_tokens;
}

size_t server_tokens::size_up_to_pos(nano_pos max_pos) const {
    return std::min((size_t) max_pos, tokens.size());
}

void server_tokens::push_back(nano_token tok) {
    if (tok == NANO_TOKEN_NULL) {
        throw std::runtime_error("Invalid token");
    }
    tokens.emplace_back(tok);
}

void server_tokens::push_back(const server_tokens & other) {
    for (size_t i = 0; i < other.size(); i++) {
        push_back(other[i]);
    }
}

void server_tokens::insert(const nano_tokens & inp_tokens) {
    tokens.insert(tokens.end(), inp_tokens.begin(), inp_tokens.end());
}

const nano_tokens & server_tokens::get_tokens() const {
    return tokens;
}

nano_tokens server_tokens::get_text_tokens() const {
    return tokens;
}

void server_tokens::set_token(nano_pos pos, nano_token id) {
    tokens[pos] = id;
}

void server_tokens::keep_first(size_t n) {
    GGML_ASSERT(n <= tokens.size());
    tokens.resize(n);
}

size_t server_tokens::get_common_prefix(const server_tokens & b) const {
    const size_t max_idx = std::min(tokens.size(), b.tokens.size());
    for (size_t i = 0; i < max_idx; ++i) {
        if (tokens[i] != b.tokens[i]) {
            return i;
        }
    }
    return max_idx;
}

common_chat_msg_spans server_tokens::find_message_spans(const common_chat_msg_delimiters & delims) const {
    return delims.split(tokens, {});
}

bool server_tokens::validate(const struct nano_context * ctx) const {
    const nano_model * model = nano_get_model(ctx);
    const nano_vocab * vocab = nano_model_get_vocab(model);
    const int32_t n_vocab = nano_vocab_n_tokens(vocab);

    for (nano_token t : tokens) {
        if (t < 0 || t >= n_vocab) {
            return false;
        }
    }
    return true;
}

server_tokens server_tokens::clone() const {
    return server_tokens(tokens);
}

//
// tokenizer and input processing utils
//

size_t validate_utf8(const std::string& text) {
    size_t len = text.size();
    if (len == 0) return 0;

    // Check the last few bytes to see if a multi-byte character is cut off
    for (size_t i = 1; i <= 4 && i <= len; ++i) {
        unsigned char c = text[len - i];
        // Check for start of a multi-byte sequence from the end
        if ((c & 0xE0) == 0xC0) {
            // 2-byte character start: 110xxxxx
            // Needs at least 2 bytes
            if (i < 2) return len - i;
        } else if ((c & 0xF0) == 0xE0) {
            // 3-byte character start: 1110xxxx
            // Needs at least 3 bytes
            if (i < 3) return len - i;
        } else if ((c & 0xF8) == 0xF0) {
            // 4-byte character start: 11110xxx
            // Needs at least 4 bytes
            if (i < 4) return len - i;
        }
    }

    // If no cut-off multi-byte character is found, return full length
    return len;
}

server_tokens tokenize_chat_prompt(
        const nano_vocab * vocab,
        const common_chat_session & session,
        bool chat_input_special) {
    // with chat_input_special, the whole prompt is one template part
    const common_chat_prompt prompt = chat_input_special ? common_chat_prompt(session.prompt().str()) : session.prompt().split_at_special(vocab);

    nano_tokens tokens;
    if (nano_vocab_get_add_bos(vocab)) {
        tokens.push_back(nano_vocab_bos(vocab));
    }
    for (const auto & part : prompt.parts) {
        auto tmp = common_tokenize(vocab, part.text, /* add_special */ false, /* parse_special */ !part.is_input());
        tokens.insert(tokens.end(), tmp.begin(), tmp.end());
    }
    if (nano_vocab_get_add_eos(vocab)) {
        tokens.push_back(nano_vocab_eos(vocab));
    }
    return server_tokens(tokens);
}

//
// OAI utils
//

static void oaicompat_content_validate_text(const json & content) {
    for (const auto & p : content) {
        std::string type = json_value(p, "type", std::string());
        if (type == "image_url" || type == "input_video" || type == "video_url") {
            throw std::runtime_error("multimodal input is not supported");
        }
        if (type != "text" && type != "tool_reference") {
            throw std::invalid_argument("unsupported content[].type");
        }
    }
}

// used by /chat/completions endpoint
json oaicompat_chat_params_parse(
    const nano_vocab * vocab,
    json & body, /* openai api json semantics */
    const server_chat_params & opt,
    common_chat_session & out_session)
{
    json nano_params;

    auto tools = json_value(body, "tools", json());
    auto has_tools = tools.is_array() && !tools.empty();
    auto stream = json_value(body, "stream", false);
    auto tool_choice = json_value(body, "tool_choice", json("auto"));

    if (!opt.use_jinja) {
        if (has_tools) {
            throw std::runtime_error("tools param requires --jinja flag");
        }
        if (tool_choice != "auto") {
            throw std::runtime_error("tool_choice param requires --jinja flag");
        }
    }

    // Handle "stop" field
    if (body.contains("stop") && body.at("stop").is_string()) {
        nano_params["stop"] = json::array({body.at("stop").get<std::string>()});
    } else {
        nano_params["stop"] = json_value(body, "stop", json::array());
    }

    auto json_schema = json_value(body, "json_schema", json());
    auto grammar = json_value(body, "grammar", std::string());
    if (!json_schema.is_null() && !grammar.empty()) {
        throw std::runtime_error("Cannot use both json_schema and grammar");
    }

    // Handle "response_format" field
    if (body.contains("response_format")) {
        json response_format      = json_value(body, "response_format", json::object());
        std::string response_type = json_value(response_format, "type", std::string());
        if (response_type == "json_object") {
            if (response_format.contains("schema") || json_schema.empty()) {
                json_schema = json_value(response_format, "schema", json::object());
            }
        } else if (response_type == "json_schema") {
            if (response_format.contains("json_schema")) {
                auto schema_wrapper = json_value(response_format, "json_schema", json::object());
                json_schema = json_value(schema_wrapper, "schema", json::object());
            } else {
                json_schema = json_value(response_format, "schema", json::object());
            }
        } else if (!response_type.empty() && response_type != "text") {
            throw std::invalid_argument("response_format type must be one of \"text\", \"json_object\" or \"json_schema\", but got: " + response_type);
        }
    }

    // fall back to --json-schema if the request doesn't overwrite it
    bool use_tools = has_tools && tool_choice != "none";
    if (!opt.json_schema.empty() && !use_tools && json_schema.is_null() && grammar.empty() && !body.contains("response_format")) {
        json_schema = json::parse(opt.json_schema);
    }

    // an absent or empty schema means any object
    if (json_schema.is_object() && json_schema.empty()) {
        json_schema["type"] = "object";
    }

    // validate messages
    if (!body.contains("messages")) {
        throw std::invalid_argument("'messages' is required");
    }
    json & messages = body.at("messages");
    if (!messages.is_array()) {
        throw std::invalid_argument("Expected 'messages' to be an array");
    }
    for (auto & msg : messages) {
        std::string role = json_value(msg, "role", std::string());
        if (role != "assistant" && !msg.contains("content")) {
            throw std::invalid_argument("All non-assistant messages must contain 'content'");
        }
        if (role == "assistant") {
            if (!msg.contains("content") && !msg.contains("tool_calls")) {
                throw std::invalid_argument("Assistant message must contain either 'content' or 'tool_calls'!");
            }
            if (!msg.contains("content")) {
                continue; // avoid errors with no content
            }
        }
        json & content = msg.at("content");
        if (content.is_string() || content.is_null()) {
            continue;
        }

        if (!content.is_array()) {
            throw std::invalid_argument("Expected 'content' to be a string or an array");
        }

        oaicompat_content_validate_text(content);
    }

    auto caps = common_chat_templates_get_caps(opt.tmpls.get());

    common_chat_templates_inputs inputs;
    inputs.messages               = common_chat_msgs_parse_oaicompat(messages);
    inputs.tools                  = common_chat_tools_parse_oaicompat(tools);
    inputs.tool_choice            = common_chat_tool_choice_parse_oaicompat(tool_choice, inputs.tools);
    inputs.prompt_hints           = json_value(body, "prompt_hints", opt.prompt_hints);
    inputs.json_schema            = json_schema.is_null() ? "" : json_schema.dump();
    inputs.grammar                = grammar;
    inputs.use_jinja              = opt.use_jinja;
    inputs.parallel_tool_calls    = json_value(body, "parallel_tool_calls", caps.at("supports_parallel_tool_calls").get<bool>());
    inputs.add_generation_prompt  = json_value(body, "add_generation_prompt", true);
    inputs.continue_final_message = body.contains("continue_final_message") ?
        common_chat_continuation_parse(body.at("continue_final_message")) :
        COMMON_CHAT_CONTINUATION_NONE;
    if (inputs.continue_final_message == COMMON_CHAT_CONTINUATION_NONE && opt.prefill_assistant
        && !inputs.messages.empty() && inputs.messages.back().role == "assistant") {
        if (inputs.messages.size() >= 2 && inputs.messages[inputs.messages.size() - 2].role == "assistant") {
            throw std::invalid_argument("Cannot have 2 or more assistant messages at the end of the list.");
        }
        inputs.continue_final_message = COMMON_CHAT_CONTINUATION_AUTO;
        inputs.add_generation_prompt  = false;
    }
    if (inputs.continue_final_message != COMMON_CHAT_CONTINUATION_NONE && inputs.add_generation_prompt) {
        throw std::invalid_argument("Cannot set both add_generation_prompt and continue_final_message to true.");
    }
    if (inputs.continue_final_message != COMMON_CHAT_CONTINUATION_NONE
        && !inputs.messages.empty()
        && inputs.messages.back().role == "assistant"
        && !inputs.messages.back().tool_calls.empty()) {
        throw std::invalid_argument("Cannot continue an assistant message that contains tool calls.");
    }
    inputs.reasoning_format = opt.reasoning_format;
    if (body.contains("reasoning_format")) {
        inputs.reasoning_format = common_reasoning_format_from_name(body.at("reasoning_format").get<std::string>());
    }
    inputs.enable_thinking = opt.enable_thinking;
    if (!inputs.tools.empty() && inputs.tool_choice != COMMON_CHAT_TOOL_CHOICE_NONE) {
        if (body.contains("grammar")) {
            throw std::invalid_argument("Cannot use custom grammar constraints with tools.");
        }
        if (!json_schema.is_null()) {
            // only a few models natively support response_format and tools, but none have support yet
            throw std::invalid_argument("Cannot use response_format or json_schema with tools.");
        }
    }

    // merge the template args provided from command line with the args provided in the user request
    auto chat_template_kwargs_object = json_value(body, "chat_template_kwargs", json::object());
    inputs.chat_template_kwargs = opt.chat_template_kwargs;
    for (const auto & item : chat_template_kwargs_object.items()) {
        inputs.chat_template_kwargs[item.key()] = item.value().dump();
    }

    // parse the "enable_thinking" kwarg to override the default value
    auto enable_thinking_kwarg = json_value(inputs.chat_template_kwargs, "enable_thinking", std::string(""));
    if (enable_thinking_kwarg == "true") {
        inputs.enable_thinking = true;
    } else if (enable_thinking_kwarg == "false") {
        inputs.enable_thinking = false;
    } else if (!enable_thinking_kwarg.empty() && enable_thinking_kwarg[0] == '"') {
        throw std::invalid_argument("invalid type for \"enable_thinking\" (expected boolean, got string)");
    }

    // Parse the OAI "reasoning_effort" field; "none" (or "off") disables reasoning.
    if (body.contains("reasoning_effort")) {
        auto reasoning_effort = json_value(body, "reasoning_effort", std::string(""));
        const auto levels = caps.at("reasoning_effort_levels").get<std::vector<std::string>>();
        if (reasoning_effort == "none" || reasoning_effort == "off") {
            inputs.enable_thinking = false;
            // Some models use reasoning_effort = none and some throw an exception, so check the model's list of effort levels first
            if (std::find(levels.begin(), levels.end(), reasoning_effort) != levels.end()) {
                inputs.chat_template_kwargs["reasoning_effort"] = json(reasoning_effort).dump();
            } else {
                inputs.chat_template_kwargs.erase("reasoning_effort");
            }
        } else if (!reasoning_effort.empty()) {
            const auto rejected = caps.at("reasoning_effort_rejected").get<std::vector<std::string>>();
            if (std::find(rejected.begin(), rejected.end(), reasoning_effort) != rejected.end()) {
                throw std::invalid_argument("reasoning_effort \"" + reasoning_effort + "\" is not supported by the chat template, supported levels: " + string_join(levels, ", "));
            }
            inputs.chat_template_kwargs["reasoning_effort"] = json(reasoning_effort).dump();
        }
    }

    inputs.force_pure_content = opt.force_pure_content;

    // Apply chat template to the list of messages
    common_chat_session_params session_params;
    session_params.echo = json_value(body, "echo", false);
    out_session = common_chat_session(opt.tmpls.get(), vocab, inputs, session_params);

    // Reasoning budget: pass parameters through to sampling layer
    {
        int reasoning_budget = json_value(body, "reasoning_budget_tokens",
                               json_value(body, "thinking_budget_tokens", -1));
        if (reasoning_budget == -1) {
            reasoning_budget = opt.reasoning_budget;
        }

        if (!out_session.thinking_end_tags().empty()) {
            nano_params["reasoning_budget_tokens"] = reasoning_budget;
            nano_params["reasoning_budget_start_tag"] = out_session.thinking_start_tag();
            nano_params["reasoning_budget_end_tags"] = out_session.thinking_end_tags();
            nano_params["reasoning_budget_message"] = json_value(body, "reasoning_budget_message", opt.reasoning_budget_message);
            nano_params["reasoning_control"] = json_value(body, "reasoning_control", false);
        }
    }

    // Handle "logprobs" field
    // TODO: The response format of this option is not yet OAI-compatible, but seems like no one really using it; We may need to fix it in the future
    if (json_value(body, "logprobs", false)) {
        if (has_tools && stream) {
            throw std::invalid_argument("logprobs is not supported with tools + stream");
        }
        nano_params["n_probs"] = json_value(body, "top_logprobs", 20);
    } else if (body.contains("top_logprobs") && !body.at("top_logprobs").is_null()) {
        throw std::invalid_argument("top_logprobs requires logprobs to be set to true");
    }

    // Copy remaining properties to nano_params
    // This allows user to use Nano Inference-specific params like "mirostat", ... via OAI endpoint.
    // See "launch_slot_with_task()" for a complete list of params supported by Nano Inference
    for (const auto & item : body.items()) {
        // Exception: if "n_predict" is present, we overwrite the value specified earlier by "max_tokens"
        if (!nano_params.contains(item.key()) || item.key() == "n_predict") {
            nano_params[item.key()] = item.value();
        }
    }

    // the session owns these, the server applies them with server_task::apply_chat_session()
    for (const char * key : { "grammar_lazy", "grammar_triggers", "preserved_tokens" }) {
        nano_params.erase(key);
    }
    if (!out_session.grammar().empty()) {
        nano_params.erase("grammar");
        nano_params.erase("json_schema");
    }

    return nano_params;
}

//
// other utils
//

std::vector<nano_token_data> get_token_probabilities(nano_context * ctx, int idx, size_t n_top) {
    std::vector<nano_token_data> cur;

    const auto * logits = nano_get_logits_ith(ctx, idx);
    const nano_token * sampled_ids = nano_get_sampled_candidates_ith(ctx, idx);

    const int n_logits = nano_get_sampled_logits_count_ith(ctx, idx);

    cur.resize(n_logits);
    if (sampled_ids) {
        for (int i = 0; i < n_logits; i++) {
            cur[i] = nano_token_data{sampled_ids[i], logits[i], 0.0f};
        }
    } else {
        for (nano_token token_id = 0; token_id < n_logits; token_id++) {
            cur[token_id] = nano_token_data{token_id, logits[token_id], 0.0f};
        }
    }

    // sort tokens by logits (partial: only the leading `n_top` need ordering)
    if (n_top > cur.size()) {
        n_top = cur.size();
    }
    if (n_top > 0) {
        std::partial_sort(cur.begin(), cur.begin() + n_top, cur.end(),
            [](const nano_token_data & a, const nano_token_data & b) {
                return a.logit > b.logit;
            });
    }

    // apply softmax
    float max_l = -std::numeric_limits<float>::infinity();
    if (n_top > 0) {
        max_l = cur[0].logit; // partial_sort guarantees the absolute maximum is at index 0
    } else {
        for (const auto & t : cur) {
            max_l = std::max(max_l, t.logit);
        }
    }
    float cum_sum = 0.0f;
    for (auto & t : cur) {
        float p = expf(t.logit - max_l);
        t.p = p;
        cum_sum += p;
    }
    for (auto & t : cur) {
        t.p /= cum_sum;
    }

    return cur;
}

std::string safe_json_to_str(const json & data) {
    return data.dump_safe();
}

// format server-sent event (SSE), return the formatted string to send
// note: if data is a json array, it will be sent as multiple events, one per item
std::string format_oai_sse(const json & data) {
    std::ostringstream ss;
    auto send_single = [&ss](const json & data) {
        ss << "data: " <<
            safe_json_to_str(data) <<
            "\n\n"; // required by RFC 8895 - A message is terminated by a blank line (two line terminators in a row).
    };

    if (data.is_array()) {
        for (const auto & item : data) {
            send_single(item);
        }
    } else {
        send_single(data);
    }

    return ss.str();
}

std::string server_get_model_name(const common_params & params) {
    if (!params.model_alias.empty()) {
        // backward compat: use first alias as model name
        return *params.model_alias.begin();
    }
    if (!params.model.get_name().empty()) {
        return params.model.get_name();
    }
    // fallback: derive model name from file name
    return std::filesystem::path(params.model.path).filename().string();
}

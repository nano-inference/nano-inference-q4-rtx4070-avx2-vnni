#include "nano-vocab.h"

#include "ggml.h"
#include "gguf.h"
#include "nano-impl.h"
#include "nano-model-loader.h"
#include "unicode.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <forward_list>
#include <limits>
#include <queue>
#include <set>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <unordered_map>

//
// BPE tokenizer (Qwen3.5 / Qwen4 byte-level)
//

struct llm_symbol {
    using index = int;
    index prev;
    index next;
    const char * text;
    size_t n;
};

static_assert(std::is_trivially_copyable<llm_symbol>::value, "llm_symbol is not trivially copyable");

template<typename T, typename Container = std::vector<T>, typename Compare = std::less<typename Container::value_type>>
class nano_priority_queue : public std::priority_queue<T, Container, Compare> {
public:
    using std::priority_queue<T, Container, Compare>::priority_queue;

    T pop_move() {
        T item = std::move(this->c.front());
        std::pop_heap(this->c.begin(), this->c.end(), this->comp);
        this->c.pop_back();
        return item;
    }

    void pop() = delete;
};

struct llm_bigram_bpe {
    struct comparator {
        bool operator()(const llm_bigram_bpe & l, const llm_bigram_bpe & r) const {
            return l.rank > r.rank || (l.rank == r.rank && l.left > r.left);
        }
    };

    using queue_storage = std::vector<llm_bigram_bpe>;
    using queue = nano_priority_queue<llm_bigram_bpe, queue_storage, comparator>;
    llm_symbol::index left;
    llm_symbol::index right;
    int rank;
    size_t size;
};

static std::vector<std::string> split_qwen35_bytes(const std::string & text) {
    if (text.empty()) {
        return {};
    }

    const auto cpts = unicode_cpts_from_utf8(text);
    const std::vector<size_t> bpe_offsets = unicode_split_qwen35(cpts, { cpts.size() });

    std::vector<std::string> bpe_encoded_words;
    bpe_encoded_words.reserve(bpe_offsets.size());

    std::string word;
    size_t start = 0;
    for (const size_t offset : bpe_offsets) {
        word.clear();
        for (size_t i = start; i < start + offset; ++i) {
            unicode_cpt_to_utf8(cpts[i], word);
        }
        auto & encoded_token = bpe_encoded_words.emplace_back();
        encoded_token.reserve(word.size() * 2);
        for (const char c : word) {
            encoded_token += unicode_byte_to_utf8(static_cast<uint8_t>(c));
        }
        start += offset;
    }

    return bpe_encoded_words;
}

struct llm_tokenizer_bpe_session {
    explicit llm_tokenizer_bpe_session(const nano_vocab & vocab) : vocab(vocab) {}

    static void append(const nano_token token_id, std::vector<nano_token> & output) {
        output.push_back(token_id);
    }

    bool append_bos(std::vector<nano_token> & output) const {
        if (vocab.get_add_bos()) {
            GGML_ASSERT(vocab.token_bos() != NANO_TOKEN_NULL);
            output.push_back(vocab.token_bos());
            return true;
        }
        return false;
    }

    bool append_eos(std::vector<nano_token> & output) const {
        if (vocab.get_add_eos()) {
            GGML_ASSERT(vocab.token_eos() != NANO_TOKEN_NULL);
            output.push_back(vocab.token_eos());
            return true;
        }
        return false;
    }

    void check_double_bos_eos(const std::vector<nano_token> & output) const {
        if (vocab.get_add_bos() && output.size() >= 2 && output[1] == vocab.token_bos()) {
            NANO_LOG_WARN(
                "%s: Added a BOS token to the prompt as specified by the model but the prompt "
                "also starts with a BOS token. So now the final prompt starts with 2 BOS tokens. "
                "Are you sure this is what you want?\n", __FUNCTION__);
        }
        if (vocab.get_add_eos() && output.size() >= 2 && *(output.end() - 2) == vocab.token_eos()) {
            NANO_LOG_WARN(
                "%s: Added a EOS token to the prompt as specified by the model but the prompt "
                "also ends with a EOS token. So now the final prompt ends with 2 EOS tokens. "
                "Are you sure this is what you want?\n", __FUNCTION__);
        }
    }

    void tokenize(const std::string & text, std::vector<nano_token> & output) {
        std::vector<std::string> word_collection = split_qwen35_bytes(text);

        int final_prev_index = -1;
        symbols_final.clear();

        for (const auto & word : word_collection) {
            work_queue = llm_bigram_bpe::queue();
            symbols.clear();

            int index = 0;
            size_t offset = 0;

            if (vocab.get_ignore_merges() && vocab.text_to_token(word) != NANO_TOKEN_NULL) {
                symbols.emplace_back(llm_symbol{-1, -1, word.c_str(), word.size()});
                offset = word.size();
            }

            while (offset < word.size()) {
                llm_symbol sym;
                size_t char_len = std::min(word.size() - offset, (size_t) unicode_len_utf8(word[offset]));
                sym.text = word.c_str() + offset;
                sym.n = char_len;
                offset += sym.n;
                sym.prev = index - 1;
                sym.next = offset == word.size() ? -1 : index + 1;
                index++;
                symbols.emplace_back(sym);
            }
            for (int i = 1; i < (int) symbols.size(); ++i) {
                add_new_bigram(i - 1, i);
            }

            while (!work_queue.empty()) {
                auto bigram = work_queue.pop_move();

                auto & left_symbol = symbols[bigram.left];
                auto & right_symbol = symbols[bigram.right];

                if (left_symbol.n == 0 || right_symbol.n == 0 ||
                    left_symbol.n + right_symbol.n != bigram.size) {
                    continue;
                }

                left_symbol.n += right_symbol.n;
                right_symbol.n = 0;

                left_symbol.next = right_symbol.next;
                if (right_symbol.next >= 0) {
                    symbols[right_symbol.next].prev = bigram.left;
                }

                add_new_bigram(left_symbol.prev, bigram.left);
                add_new_bigram(bigram.left, left_symbol.next);
            }

            for (auto & sym : symbols) {
                if (sym.n > 0) {
                    sym.prev = final_prev_index;
                    sym.next = -1;
                    if (final_prev_index != -1) {
                        symbols_final[final_prev_index].next = symbols_final.size();
                    }
                    symbols_final.emplace_back(sym);
                    final_prev_index = symbols_final.size() - 1;
                }
            }
        }

        symbols = symbols_final;

        if (!symbols.empty()) {
            for (int i = 0; i != -1; i = symbols[i].next) {
                auto & symbol = symbols[i];
                if (symbol.n == 0) {
                    continue;
                }

                const std::string str(symbol.text, symbol.n);
                const auto token = vocab.text_to_token(str);

                if (token == NANO_TOKEN_NULL) {
                    for (char ch : str) {
                        const std::string byte_str(1, ch);
                        const nano_token token_multibyte = vocab.text_to_token(byte_str);
                        if (token_multibyte != NANO_TOKEN_NULL) {
                            output.push_back(token_multibyte);
                        }
                    }
                } else {
                    output.push_back(token);
                }
            }
        }
    }

private:
    void add_new_bigram(int left, int right) {
        if (left == -1 || right == -1) {
            return;
        }
        int rank_found = vocab.find_bpe_rank(
                std::string_view(symbols[left].text,  symbols[left].n),
                std::string_view(symbols[right].text, symbols[right].n));

        if (rank_found < 0) {
            return;
        }

        llm_bigram_bpe bigram;
        bigram.left  = left;
        bigram.right = right;
        bigram.size  = symbols[left].n + symbols[right].n;
        bigram.rank  = rank_found;

        work_queue.push(bigram);
    }

    const nano_vocab & vocab;

    std::vector<llm_symbol> symbols;
    std::vector<llm_symbol> symbols_final;
    llm_bigram_bpe::queue work_queue;
};

//
// impl
//

typedef enum FRAGMENT_BUFFER_VARIANT_TYPE {
    FRAGMENT_BUFFER_VARIANT_TYPE_TOKEN,
    FRAGMENT_BUFFER_VARIANT_TYPE_RAW_TEXT
} FRAGMENT_BUFFER_VARIANT_TYPE;

struct fragment_buffer_variant {
    fragment_buffer_variant(nano_token _token)
    :
        type(FRAGMENT_BUFFER_VARIANT_TYPE_TOKEN),
        token(_token),
        raw_text(_dummy),
        offset(0),
        length(0) {}

    fragment_buffer_variant(const std::string & _raw_text, int64_t _offset, int64_t _length)
    :
        type(FRAGMENT_BUFFER_VARIANT_TYPE_RAW_TEXT),
        token((nano_token) -1),
        raw_text(_raw_text),
        offset(_offset),
        length(_length) {
        GGML_ASSERT(_offset >= 0);
        GGML_ASSERT(_length >= 1);
        GGML_ASSERT(offset + length <= raw_text.length());
    }

    const FRAGMENT_BUFFER_VARIANT_TYPE type;
    const nano_token token;
    const std::string _dummy;
    const std::string & raw_text;
    const uint64_t offset;
    const uint64_t length;
};

struct nano_vocab::impl {
    uint32_t n_token_types = 0;

    std::string tokenizer_model;
    std::string tokenizer_pre;

    enum nano_vocab_type     type     = NANO_VOCAB_TYPE_NONE;
    enum nano_vocab_pre_type pre_type = NANO_VOCAB_PRE_TYPE_DEFAULT;

    int max_token_len = 0;

    nano_token special_bos_id  = NANO_TOKEN_NULL;
    nano_token special_eos_id  = NANO_TOKEN_NULL;
    nano_token special_eot_id  = NANO_TOKEN_NULL;
    nano_token special_eom_id  = NANO_TOKEN_NULL;
    nano_token special_unk_id  = NANO_TOKEN_NULL;
    nano_token special_sep_id  = NANO_TOKEN_NULL;
    nano_token special_pad_id  = NANO_TOKEN_NULL;
    nano_token special_mask_id = NANO_TOKEN_NULL;

    nano_token linefeed_id = 13;

    nano_token special_fim_pre_id = NANO_TOKEN_NULL;
    nano_token special_fim_suf_id = NANO_TOKEN_NULL;
    nano_token special_fim_mid_id = NANO_TOKEN_NULL;
    nano_token special_fim_pad_id = NANO_TOKEN_NULL;
    nano_token special_fim_rep_id = NANO_TOKEN_NULL;
    nano_token special_fim_sep_id = NANO_TOKEN_NULL;

    bool add_bos       = false;
    bool add_eos       = false;
    bool ignore_merges = false;
    bool clean_spaces  = false;

    std::unordered_map<std::string, nano_token> token_to_id;
    std::vector<token_data>                     id_to_token;

    std::vector<nano_token>  cache_special_tokens;
    std::vector<std::string> cache_token_to_piece;

    using bpe_rank_key = std::pair<std::string_view, std::string_view>;
    struct pair_hash {
        size_t operator()(const bpe_rank_key & p) const {
            return std::hash<std::string_view>{}(p.first) ^
                   (std::hash<std::string_view>{}(p.second) << 1);
        }
    };
    std::deque<std::string> bpe_rank_strs;
    std::unordered_map<bpe_rank_key, int, pair_hash> bpe_ranks;

    std::set<nano_token> special_eog_ids;
    std::vector<nano_token> suppress_tokens;

    explicit impl(const nano_vocab & vocab) : vocab(vocab) {}

    impl(const impl &) = delete;

    ~impl() = default;

    void load(nano_model_loader & ml, const LLM_KV & kv);

    enum nano_vocab_type get_type() const;
    std::string type_name() const;

    bool is_normal      (nano_token id) const;
    bool is_unknown     (nano_token id) const;
    bool is_control     (nano_token id) const;
    bool is_byte        (nano_token id) const;
    bool is_user_defined(nano_token id) const;
    bool is_unused      (nano_token id) const;
    bool is_eog         (nano_token id) const;

    uint8_t token_to_byte(nano_token id) const;
    nano_token_attr token_get_attr(nano_token id) const;

    void tokenizer_st_partition(std::forward_list<fragment_buffer_variant> & buffer, bool parse_special) const;

    std::string token_to_piece_for_cache(nano_token token, bool special) const;

    std::vector<nano_token> tokenize(
            const std::string & raw_text,
                         bool   add_special,
                         bool   parse_special = false) const;

    int32_t token_to_piece(
                  nano_token   token,
                        char * buf,
                     int32_t   length,
                     int32_t   lstrip,
                        bool   special) const;

    const std::string & token_to_piece(nano_token token) const;

    int32_t detokenize(
            const nano_token * tokens,
                      int32_t   n_tokens,
                         char * text,
                      int32_t   text_len_max,
                         bool   remove_special,
                         bool   unparse_special) const;

    void print_info() const;

private:
    bool load_bpe_ranks(const gguf_context * ctx, const LLM_KV & kv);

    const nano_vocab & vocab;
};

bool nano_vocab::impl::load_bpe_ranks(const gguf_context * ctx, const LLM_KV & kv) {
    const int merges_keyidx = gguf_find_key(ctx, kv(LLM_KV_TOKENIZER_MERGES).c_str());
    if (merges_keyidx == -1) {
        return false;
    }

    if (gguf_get_kv_type(ctx, merges_keyidx) != GGUF_TYPE_ARRAY ||
        gguf_get_arr_type(ctx, merges_keyidx) != GGUF_TYPE_STRING) {
        throw std::runtime_error(format("invalid gguf type for %s", kv(LLM_KV_TOKENIZER_MERGES).c_str()));
    }

    const int n_merges = gguf_get_arr_n(ctx, merges_keyidx);
    bpe_ranks.reserve(n_merges);
    for (int i = 0; i < n_merges; i++) {
        const char * word = gguf_get_arr_str(ctx, merges_keyidx, i);
        const char * sep = *word ? strchr(word + 1, ' ') : nullptr;

        auto & left  = bpe_rank_strs.emplace_back(word, sep ? sep - word : 0);
        auto & right = bpe_rank_strs.emplace_back(sep ? sep + 1 : "");
        bpe_ranks.emplace(bpe_rank_key(left, right), i);
    }
    return true;
}

void nano_vocab::impl::load(nano_model_loader & ml, const LLM_KV & kv) {
    struct gguf_context * ctx = ml.metadata;

    // determine vocab type
    {
        ml.get_key(LLM_KV_TOKENIZER_MODEL, tokenizer_model);
        ml.get_key(LLM_KV_TOKENIZER_PRE,   tokenizer_pre, false);
        ml.get_key(LLM_KV_TOKENIZER_TOKEN_TYPE_COUNT, n_token_types, false);

        if (tokenizer_model == "no_vocab" || tokenizer_model == "none") {
            type = NANO_VOCAB_TYPE_NONE;

            special_bos_id  = NANO_TOKEN_NULL;
            special_eos_id  = NANO_TOKEN_NULL;
            special_unk_id  = NANO_TOKEN_NULL;
            special_sep_id  = NANO_TOKEN_NULL;
            special_pad_id  = NANO_TOKEN_NULL;
            special_mask_id = NANO_TOKEN_NULL;
            linefeed_id     = NANO_TOKEN_NULL;

            uint32_t n_tokens = 0;
            if (ml.get_key(LLM_KV_VOCAB_SIZE, n_tokens, false)) {
                NANO_LOG_WARN("%s: adding %u dummy tokens\n", __func__, n_tokens);
                id_to_token.resize(n_tokens);
            }

            return;
        }

        if (tokenizer_model != "gpt2") {
            throw std::runtime_error(format("unknown tokenizer: '%s'", tokenizer_model.c_str()));
        }

        type = NANO_VOCAB_TYPE_BPE;

        if (!load_bpe_ranks(ctx, kv)) {
            throw std::runtime_error("cannot find tokenizer merges in model file\n");
        }

        special_bos_id  = 11;
        special_eos_id  = 11;
        special_unk_id  = NANO_TOKEN_NULL;
        special_sep_id  = NANO_TOKEN_NULL;
        special_pad_id  = NANO_TOKEN_NULL;
        special_mask_id = NANO_TOKEN_NULL;

        if (tokenizer_pre == "qwen35") {
            pre_type = NANO_VOCAB_PRE_TYPE_QWEN35;
            clean_spaces = false;
        } else if (tokenizer_pre == "qwen4") {
            pre_type = NANO_VOCAB_PRE_TYPE_QWEN35;
            ignore_merges = true;
            clean_spaces = false;
        } else {
            throw std::runtime_error(format("unknown pre-tokenizer type: '%s'", tokenizer_pre.c_str()));
        }

        ml.get_key(LLM_KV_TOKENIZER_CLEAN_SPACES, clean_spaces, false);
    }

    const int token_idx = gguf_find_key(ctx, kv(LLM_KV_TOKENIZER_LIST).c_str());
    if (token_idx == -1) {
        throw std::runtime_error("cannot find tokenizer vocab in model file\n");
    }

    if (gguf_get_kv_type(ctx, token_idx) != GGUF_TYPE_ARRAY ||
        gguf_get_arr_type(ctx, token_idx) != GGUF_TYPE_STRING) {
        throw std::runtime_error(format("invalid gguf type for %s", kv(LLM_KV_TOKENIZER_LIST).c_str()));
    }

    const uint32_t n_tokens = gguf_get_arr_n(ctx, token_idx);

    const float * scores = nullptr;
    const int * iscores = nullptr;
    const int score_idx = gguf_find_key(ctx, kv(LLM_KV_TOKENIZER_SCORES).c_str());
    if (score_idx != -1) {
        const gguf_type kv_type = gguf_get_kv_type(ctx, score_idx);
        const gguf_type arr_type = kv_type == GGUF_TYPE_ARRAY ? gguf_get_arr_type(ctx, score_idx) : GGUF_TYPE_COUNT;
        if (arr_type != GGUF_TYPE_INT32 && arr_type != GGUF_TYPE_FLOAT32) {
            throw std::runtime_error(format("invalid gguf type for %s", kv(LLM_KV_TOKENIZER_SCORES).c_str()));
        }
        const uint32_t n_scores = gguf_get_arr_n(ctx, score_idx);
        if (n_scores < n_tokens) {
            throw std::runtime_error("Index out of array bounds for scores (" + std::to_string(n_scores) + " < " + std::to_string(n_tokens) + ")\n");
        }
        if (arr_type == GGUF_TYPE_INT32) {
            iscores = (const int *) gguf_get_arr_data(ctx, score_idx);
        } else {
            scores = (const float *) gguf_get_arr_data(ctx, score_idx);
        }
    }

    const int * toktypes = nullptr;
    const int toktype_idx = gguf_find_key(ctx, kv(LLM_KV_TOKENIZER_TOKEN_TYPE).c_str());
    if (toktype_idx != -1) {
        if (gguf_get_kv_type(ctx, toktype_idx) != GGUF_TYPE_ARRAY ||
            gguf_get_arr_type(ctx, toktype_idx) != GGUF_TYPE_INT32) {
            throw std::runtime_error(format("invalid gguf type for %s", kv(LLM_KV_TOKENIZER_TOKEN_TYPE).c_str()));
        }
        const uint32_t n_toktypes = gguf_get_arr_n(ctx, toktype_idx);
        if (n_toktypes < n_tokens) {
            throw std::runtime_error("Index out of array bounds for toktypes (" + std::to_string(n_toktypes) + " < " + std::to_string(n_tokens) + ")\n");
        }
        toktypes = (const int *) gguf_get_arr_data(ctx, toktype_idx);
    }

    id_to_token.resize(n_tokens);
    token_to_id.reserve(n_tokens);

    for (uint32_t i = 0; i < n_tokens; i++) {
        std::string word = gguf_get_arr_str(ctx, token_idx, i);
        if (word.empty()) {
            NANO_LOG_WARN("%s: empty token at index %u\n", __func__, i);
            word = "[EMPTY_" + std::to_string(i) + "]";
        }

        token_to_id[word] = i;
        max_token_len = std::max(max_token_len, (int) word.size());

        auto & token_data = id_to_token[i];
        token_data.text  = std::move(word);
        if (scores) {
            token_data.score = scores[i];
        } else if (iscores) {
            token_data.score = static_cast<float>(iscores[i]);
        } else {
            token_data.score = 0.0f;
        }
        token_data.attr = NANO_TOKEN_ATTR_NORMAL;

        if (toktypes) {
            switch (toktypes[i]) {
                case NANO_TOKEN_TYPE_UNKNOWN:      token_data.attr = NANO_TOKEN_ATTR_UNKNOWN;      break;
                case NANO_TOKEN_TYPE_UNUSED:       token_data.attr = NANO_TOKEN_ATTR_UNUSED;       break;
                case NANO_TOKEN_TYPE_NORMAL:       token_data.attr = NANO_TOKEN_ATTR_NORMAL;       break;
                case NANO_TOKEN_TYPE_CONTROL:      token_data.attr = NANO_TOKEN_ATTR_CONTROL;      break;
                case NANO_TOKEN_TYPE_USER_DEFINED: token_data.attr = NANO_TOKEN_ATTR_USER_DEFINED; break;
                case NANO_TOKEN_TYPE_BYTE:         token_data.attr = NANO_TOKEN_ATTR_BYTE;         break;
                case NANO_TOKEN_TYPE_UNDEFINED:    token_data.attr = NANO_TOKEN_ATTR_UNDEFINED;    break;
                default:                           token_data.attr = NANO_TOKEN_ATTR_UNDEFINED;    break;
            }
        }
    }
    GGML_ASSERT(id_to_token.size() == token_to_id.size());

    // determine the newline token
    {
        const std::vector<int> ids = tokenize("\n", false);
        if (ids.empty()) {
            NANO_LOG_WARN("%s: model vocab missing newline token, using special_pad_id instead\n", __func__);
            linefeed_id = special_pad_id;
        } else {
            linefeed_id = ids[0];
        }
    }

    // special tokens
    {
        const std::vector<std::pair<enum llm_kv, int32_t &>> special_token_types = {
            { LLM_KV_TOKENIZER_BOS_ID,     special_bos_id     },
            { LLM_KV_TOKENIZER_EOS_ID,     special_eos_id     },
            { LLM_KV_TOKENIZER_EOT_ID,     special_eot_id     },
            { LLM_KV_TOKENIZER_EOM_ID,     special_eom_id     },
            { LLM_KV_TOKENIZER_UNK_ID,     special_unk_id     },
            { LLM_KV_TOKENIZER_SEP_ID,     special_sep_id     },
            { LLM_KV_TOKENIZER_PAD_ID,     special_pad_id     },
            { LLM_KV_TOKENIZER_MASK_ID,    special_mask_id    },
            { LLM_KV_TOKENIZER_FIM_PRE_ID, special_fim_pre_id },
            { LLM_KV_TOKENIZER_FIM_SUF_ID, special_fim_suf_id },
            { LLM_KV_TOKENIZER_FIM_MID_ID, special_fim_mid_id },
            { LLM_KV_TOKENIZER_FIM_PAD_ID, special_fim_pad_id },
            { LLM_KV_TOKENIZER_FIM_REP_ID, special_fim_rep_id },
            { LLM_KV_TOKENIZER_FIM_SEP_ID, special_fim_sep_id },

            // deprecated
            { LLM_KV_TOKENIZER_PREFIX_ID, special_fim_pre_id },
            { LLM_KV_TOKENIZER_SUFFIX_ID, special_fim_suf_id },
            { LLM_KV_TOKENIZER_MIDDLE_ID, special_fim_mid_id },
        };

        for (const auto & it : special_token_types) {
            const std::string & key = kv(std::get<0>(it));
            int32_t & id = std::get<1>(it);

            if (id >= 0 && static_cast<size_t>(id) >= id_to_token.size()) {
                NANO_LOG_WARN("%s: default special token '%s' = %d out of vocab range, disabling\n",
                    __func__, key.c_str(), id);
                id = NANO_TOKEN_NULL;
            }

            uint32_t new_id;
            if (!ml.get_key(std::get<0>(it), new_id, false)) {
                continue;
            }
            if (new_id >= id_to_token.size()) {
                NANO_LOG_WARN("%s: bad special token: '%s' = %u, using default id %d\n",
                    __func__, key.c_str(), new_id, id);
            } else {
                id = new_id;
            }
        }

        // Handle add_bos and add_eos
        {
            bool temp = true;

            if (ml.get_key(LLM_KV_TOKENIZER_ADD_BOS, temp, false)) {
                add_bos = temp;
            }
            if (ml.get_key(LLM_KV_TOKENIZER_ADD_EOS, temp, false)) {
                add_eos = temp;
            }
        }

        // suppress tokens
        {
            const int suppress_idx = gguf_find_key(ctx, kv(LLM_KV_TOKENIZER_SUPPRESS_TOKENS).c_str());
            if (suppress_idx != -1) {
                if (gguf_get_kv_type(ctx, suppress_idx) != GGUF_TYPE_ARRAY ||
                    gguf_get_arr_type(ctx, suppress_idx) != GGUF_TYPE_INT32) {
                    throw std::runtime_error(format("invalid gguf type for %s", kv(LLM_KV_TOKENIZER_SUPPRESS_TOKENS).c_str()));
                }
                const int n = gguf_get_arr_n(ctx, suppress_idx);
                const int32_t * data = (const int32_t *) gguf_get_arr_data(ctx, suppress_idx);
                suppress_tokens.reserve(n);
                for (int i = 0; i < n; ++i) {
                    const int32_t id = data[i];
                    if (id >= 0 && id < (int) id_to_token.size()) {
                        suppress_tokens.push_back(id);
                    }
                }
            }
        }

        // auto-detect special tokens by text
        for (const auto & t : token_to_id) {
            auto & attr = id_to_token[t.second].attr;

            if (special_eot_id == NANO_TOKEN_NULL) {
                if (t.first == "<|eot_id|>"
                        || t.first == "<|im_end|>"
                        || t.first == "<|end|>"
                        || t.first == "<end_of_turn>"
                        || t.first == "<|endoftext|>"
                        || t.first == "<|end_of_text|>"
                        || t.first == "<EOT>"
                        || t.first == "_<EOT>"
                        || t.first == "[EOT]"
                        || t.first == "<\xef\xbd\x9c" "end\xe2\x96\x81" "of\xe2\x96\x81" "sentence\xef\xbd\x9c>"
                        || t.first == "<end_of_utterance>") {
                    special_eot_id = t.second;
                    if ((attr & NANO_TOKEN_ATTR_CONTROL) == 0) {
                        NANO_LOG_WARN("%s: control-looking token: %6d '%s' was not control-type; this is probably a bug in the model. its type will be overridden\n",
                                __func__, t.second, t.first.c_str());
                        attr = (nano_token_attr) (attr | NANO_TOKEN_ATTR_CONTROL);
                    }
                }
            }

            if (special_eom_id == NANO_TOKEN_NULL) {
                if (t.first == "<|eom_id|>") {
                    special_eom_id = t.second;
                    if ((attr & NANO_TOKEN_ATTR_CONTROL) == 0) {
                        NANO_LOG_WARN("%s: control-looking token: %6d '%s' was not control-type; this is probably a bug in the model. its type will be overridden\n",
                                __func__, t.second, t.first.c_str());
                        attr = (nano_token_attr) (attr | NANO_TOKEN_ATTR_CONTROL);
                    }
                }
            }

            if (special_fim_pre_id == NANO_TOKEN_NULL) {
                if (t.first == "<|fim_prefix|>"
                        || t.first == "<fim-prefix>"
                        || t.first == "<fim_prefix>"
                        || t.first == "<\xef\xbd\x9c" "fim\xe2\x96\x81" "begin\xef\xbd\x9c>"
                        || t.first == "<PRE>"
                        || t.first == "\xe2\x96\x81<PRE>"
                        || t.first == "<|code_prefix|>"
                        || t.first == "<|prefix|>"
                        || t.first == "<|plamo:fim_prefix|>") {
                    special_fim_pre_id = t.second;
                    if ((attr & NANO_TOKEN_ATTR_CONTROL) == 0) {
                        NANO_LOG_WARN("%s: control-looking token: %6d '%s' was not control-type; this is probably a bug in the model. its type will be overridden\n",
                                __func__, t.second, t.first.c_str());
                        attr = (nano_token_attr) (attr | NANO_TOKEN_ATTR_CONTROL);
                    }
                }
            }

            if (special_fim_suf_id == NANO_TOKEN_NULL) {
                if (t.first == "<|fim_suffix|>"
                        || t.first == "<fim-suffix>"
                        || t.first == "<fim_suffix>"
                        || t.first == "<\xef\xbd\x9c" "fim\xe2\x96\x81" "hole\xef\xbd\x9c>"
                        || t.first == "<SUF>"
                        || t.first == "\xe2\x96\x81<SUF>"
                        || t.first == "<|code_suffix|>"
                        || t.first == "<|suffix|>"
                        || t.first == "<|plamo:fim_suffix|>") {
                    special_fim_suf_id = t.second;
                    if ((attr & NANO_TOKEN_ATTR_CONTROL) == 0) {
                        NANO_LOG_WARN("%s: control-looking token: %6d '%s' was not control-type; this is probably a bug in the model. its type will be overridden\n",
                                __func__, t.second, t.first.c_str());
                        attr = (nano_token_attr) (attr | NANO_TOKEN_ATTR_CONTROL);
                    }
                }
            }

            if (special_fim_mid_id == NANO_TOKEN_NULL) {
                if (t.first == "<|fim_middle|>"
                        || t.first == "<fim-middle>"
                        || t.first == "<fim_middle>"
                        || t.first == "<\xef\xbd\x9c" "fim\xe2\x96\x81" "end\xef\xbd\x9c>"
                        || t.first == "<MID>"
                        || t.first == "\xe2\x96\x81<MID>"
                        || t.first == "<|code_middle|>"
                        || t.first == "<|middle|>"
                        || t.first == "<|plamo:fim_middle|>") {
                    special_fim_mid_id = t.second;
                    if ((attr & NANO_TOKEN_ATTR_CONTROL) == 0) {
                        NANO_LOG_WARN("%s: control-looking token: %6d '%s' was not control-type; this is probably a bug in the model. its type will be overridden\n",
                                __func__, t.second, t.first.c_str());
                        attr = (nano_token_attr) (attr | NANO_TOKEN_ATTR_CONTROL);
                    }
                }
            }

            if (special_fim_pad_id == NANO_TOKEN_NULL) {
                if (t.first == "<|fim_pad|>"
                        || t.first == "<fim-pad>"
                        || t.first == "<fim_pad>"
                        || t.first == "<PAD>"
                        || t.first == "[PAD]") {
                    special_fim_pad_id = t.second;
                    if ((attr & NANO_TOKEN_ATTR_CONTROL) == 0) {
                        NANO_LOG_WARN("%s: control-looking token: %6d '%s' was not control-type; this is probably a bug in the model. its type will be overridden\n",
                                __func__, t.second, t.first.c_str());
                        attr = (nano_token_attr) (attr | NANO_TOKEN_ATTR_CONTROL);
                    }
                }
            }

            if (special_fim_rep_id == NANO_TOKEN_NULL) {
                if (t.first == "<|fim_repo|>"
                        || t.first == "<|repo_name|>"
                        || t.first == "<fim-repo>"
                        || t.first == "<REPO>"
                        || t.first == "<reponame>") {
                    special_fim_rep_id = t.second;
                    if ((attr & NANO_TOKEN_ATTR_CONTROL) == 0) {
                        NANO_LOG_WARN("%s: control-looking token: %6d '%s' was not control-type; this is probably a bug in the model. its type will be overridden\n",
                                __func__, t.second, t.first.c_str());
                        attr = (nano_token_attr) (attr | NANO_TOKEN_ATTR_CONTROL);
                    }
                }
            }

            if (special_fim_sep_id == NANO_TOKEN_NULL) {
                if (t.first == "<|file_sep|>"
                        || t.first == "<|plamo:file_separator|>") {
                    special_fim_sep_id = t.second;
                    if ((attr & NANO_TOKEN_ATTR_CONTROL) == 0) {
                        NANO_LOG_WARN("%s: control-looking token: %6d '%s' was not control-type; this is probably a bug in the model. its type will be overridden\n",
                                __func__, t.second, t.first.c_str());
                        attr = (nano_token_attr) (attr | NANO_TOKEN_ATTR_CONTROL);
                    }
                }
            }
        }

        // auto-detect unused tokens
        {
            uint32_t n_unused = 0;

            for (const auto & t : token_to_id) {
                auto & attr = id_to_token[t.second].attr;

                if ((attr & NANO_TOKEN_ATTR_CONTROL) == 0) {
                    continue;
                }

                if ((attr & NANO_TOKEN_ATTR_UNUSED) == 0) {
                    if (strstr(t.first.c_str(), "unused") != NULL) {
                        attr = (nano_token_attr) (attr | NANO_TOKEN_ATTR_UNUSED);
                    }
                }

                if (attr & NANO_TOKEN_ATTR_UNUSED) {
                    n_unused++;
                }
            }

            NANO_LOG_INFO("%s: %u unused tokens\n", __func__, n_unused);
        }

        // maintain a list of tokens that cause end-of-generation
        special_eog_ids.clear();
        if (special_fim_pad_id != NANO_TOKEN_NULL) {
            special_eog_ids.insert(special_fim_pad_id);
        }
        if (special_fim_rep_id != NANO_TOKEN_NULL) {
            special_eog_ids.insert(special_fim_rep_id);
        }
        if (special_fim_sep_id != NANO_TOKEN_NULL) {
            special_eog_ids.insert(special_fim_sep_id);
        }

        for (const auto & t : token_to_id) {
            auto & attr = id_to_token[t.second].attr;

            if (t.first == "<|eot_id|>"
                    || t.first == "<|eot|>"
                    || t.first == "<|im_end|>"
                    || t.first == "<|end|>"
                    || t.first == "<|return|>"
                    || t.first == "<|call|>"
                    || t.first == "<|flush|>"
                    || t.first == "<|calls|>"
                    || t.first == "<end_of_turn>"
                    || t.first == "<|endoftext|>"
                    || t.first == "</s>"
                    || t.first == "<|eom_id|>"
                    || t.first == "<EOT>"
                    || t.first == "_<EOT>"
                    || t.first == "[EOT]"
                    || t.first == "[EOS]"
                    || t.first == "<|end_of_text|>"
                    || t.first == "<end_of_utterance>"
                    || t.first == "<eos>"
                    || t.first == "<turn|>"
                    || t.first == "<|tool_response>"
                    || t.first == "<\xef\xbd\x9c" "end\xe2\x96\x81" "of\xe2\x96\x81" "sentence\xef\xbd\x9c>"
                    || t.first == "[e~["
                    || t.first == "<|ifm|im_end|>") {
                special_eog_ids.insert(t.second);
                if ((attr & NANO_TOKEN_ATTR_CONTROL) == 0) {
                    NANO_LOG_WARN("%s: control-looking token: %6d '%s' was not control-type; this is probably a bug in the model. its type will be overridden\n",
                            __func__, t.second, t.first.c_str());
                    attr = (nano_token_attr) (attr | NANO_TOKEN_ATTR_CONTROL);
                }
            } else if (attr & NANO_TOKEN_ATTR_CONTROL && !(attr & NANO_TOKEN_ATTR_UNUSED)) {
                if (special_eog_ids.count(t.second) == 0) {
                    NANO_LOG_DEBUG("%s: control token: %6d '%s' is not marked as EOG\n",
                            __func__, t.second, t.first.c_str());
                }
            }
        }

        for (const auto & t : token_to_id) {
            auto & attr = id_to_token[t.second].attr;
            if (t.first == "<|channel|>" || t.first == "<|message|>" || t.first == "<|start|>" || t.first == "<|constrain|>") {
                NANO_LOG_WARN("%s: setting token '%s' (%d) attribute to USER_DEFINED (%u), old attributes: %u\n",
                        __func__, t.first.c_str(), t.second, NANO_TOKEN_ATTR_USER_DEFINED, attr);
                attr = NANO_TOKEN_ATTR_USER_DEFINED;
            }
        }

        if (special_eos_id != NANO_TOKEN_NULL && special_eog_ids.count(special_eos_id) == 0) {
            special_eog_ids.insert(special_eos_id);
            NANO_LOG_WARN("%s: special_eos_id is not in special_eog_ids - the tokenizer config may be incorrect\n", __func__);
        }
        if (special_eot_id != NANO_TOKEN_NULL && special_eog_ids.count(special_eot_id) == 0) {
            special_eog_ids.insert(special_eot_id);
            NANO_LOG_WARN("%s: special_eot_id is not in special_eog_ids - the tokenizer config may be incorrect\n", __func__);
        }
        if (special_eom_id != NANO_TOKEN_NULL && special_eog_ids.count(special_eom_id) == 0) {
            special_eog_ids.insert(special_eom_id);
            NANO_LOG_WARN("%s: special_eom_id is not in special_eog_ids - the tokenizer config may be incorrect\n", __func__);
        }

        {
            bool has_return = false;
            bool has_call   = false;
            bool has_end    = false;
            bool has_flush  = false;
            nano_token end_id = NANO_TOKEN_NULL;

            NANO_LOG_INFO("%s: printing all EOG tokens:\n", __func__);
            for (auto tid : special_eog_ids) {
                if (tid < 0 || tid >= (nano_token) id_to_token.size()) {
                    NANO_LOG_WARN("%s: EOG token id %d is out of range (vocab size %zu), skipping\n",
                            __func__, tid, id_to_token.size());
                    continue;
                }
                const auto & text = id_to_token[tid].text;
                NANO_LOG_INFO("%s:   - %d ('%s')\n", __func__, tid, text.c_str());

                if (text == "<|return|>") {
                    has_return = true;
                } else if (text == "<|call|>" || text == "<|calls|>") {
                    has_call = true;
                } else if (text == "<|flush|>") {
                    has_flush = true;
                } else if (text == "<|end|>") {
                    has_end = true;
                    end_id = tid;
                }
            }

            if ((has_return && has_call && has_end) || (has_call && has_flush && has_end)) {
                special_eog_ids.erase(end_id);
                id_to_token[end_id].attr = NANO_TOKEN_ATTR_USER_DEFINED;
                NANO_LOG_WARN("%s: special_eog_ids contains both '<|return|>' and '<|call|>', or '<|calls|>' and '<|flush|>' tokens, removing '<|end|>' token from EOG list\n", __func__);
            }
        }

        {
            bool has_normal_s_marker = token_to_id.count("<rfl:parameter name=\"") > 0;
            bool has_s = false;
            nano_token s_id = NANO_TOKEN_NULL;

            for (auto tid : special_eog_ids) {
                if (tid < 0 || tid >= (nano_token) id_to_token.size()) {
                    continue;
                }
                const auto & text = id_to_token[tid].text;
                if (text == "<|tool_response>" || text == "<|plamo:eos|>") {
                    has_normal_s_marker = true;
                } else if (text == "</s>") {
                    has_s = true;
                    s_id = tid;
                }
            }

            if (has_normal_s_marker && has_s) {
                special_eog_ids.erase(s_id);
                id_to_token[s_id].attr = NANO_TOKEN_ATTR_NORMAL;
                NANO_LOG_WARN("%s: '</s>' is a normal token here, removing it from EOG list\n", __func__);
            }
        }
    }

    // build special tokens cache
    {
        for (nano_token id = 0; id < (nano_token) n_tokens; ++id) {
            if (id_to_token[id].attr & (NANO_TOKEN_ATTR_CONTROL | NANO_TOKEN_ATTR_USER_DEFINED | NANO_TOKEN_ATTR_UNKNOWN)) {
                cache_special_tokens.push_back(id);
            }
        }

        std::sort(cache_special_tokens.begin(), cache_special_tokens.end(),
            [&] (const nano_token a, const nano_token b) {
                return id_to_token[a].text.size() > id_to_token[b].text.size();
            }
        );

        NANO_LOG_INFO("%s: special tokens cache size = %u\n", __func__, (uint32_t) cache_special_tokens.size());
    }

    // build token to piece cache
    {
        size_t size_cache = 0;
        std::vector<std::string> cache(n_tokens);

        for (uint32_t id = 0; id < n_tokens; ++id) {
            cache[id] = token_to_piece_for_cache(id, true);
            size_cache += cache[id].size();
        }

        std::swap(cache_token_to_piece, cache);
        NANO_LOG_INFO("%s: token to piece cache size = %.4f MB\n", __func__, size_cache / 1024.0 / 1024.0);
    }
}

enum nano_vocab_type nano_vocab::impl::get_type() const {
    return type;
}

std::string nano_vocab::impl::type_name() const {
    switch (type) {
        case NANO_VOCAB_TYPE_NONE: return "no vocab";
        case NANO_VOCAB_TYPE_BPE:  return "BPE";
        default:                   return "unknown";
    }
}

bool nano_vocab::impl::is_normal(nano_token id) const {
    GGML_ASSERT(type != NANO_VOCAB_TYPE_NONE);
    return id_to_token[id].attr & NANO_TOKEN_ATTR_NORMAL;
}

bool nano_vocab::impl::is_unknown(nano_token id) const {
    GGML_ASSERT(type != NANO_VOCAB_TYPE_NONE);
    return id_to_token[id].attr & NANO_TOKEN_ATTR_UNKNOWN;
}

bool nano_vocab::impl::is_control(nano_token id) const {
    GGML_ASSERT(type != NANO_VOCAB_TYPE_NONE);
    return id_to_token[id].attr & NANO_TOKEN_ATTR_CONTROL;
}

bool nano_vocab::impl::is_byte(nano_token id) const {
    GGML_ASSERT(type != NANO_VOCAB_TYPE_NONE);
    return id_to_token[id].attr & NANO_TOKEN_ATTR_BYTE;
}

bool nano_vocab::impl::is_user_defined(nano_token id) const {
    GGML_ASSERT(type != NANO_VOCAB_TYPE_NONE);
    return id_to_token[id].attr & NANO_TOKEN_ATTR_USER_DEFINED;
}

bool nano_vocab::impl::is_unused(nano_token id) const {
    GGML_ASSERT(type != NANO_VOCAB_TYPE_NONE);
    return id_to_token[id].attr & NANO_TOKEN_ATTR_UNUSED;
}

bool nano_vocab::impl::is_eog(nano_token id) const {
    return id != NANO_TOKEN_NULL && special_eog_ids.count(id) > 0;
}

uint8_t nano_vocab::impl::token_to_byte(nano_token id) const {
    GGML_ASSERT(get_type() == NANO_VOCAB_TYPE_BPE);
    GGML_ASSERT(is_byte(id));
    const auto & token_data = id_to_token.at(id);
    auto buf = token_data.text.substr(3, 2);
    return strtol(buf.c_str(), NULL, 16);
}

nano_token_attr nano_vocab::impl::token_get_attr(nano_token id) const {
    GGML_ASSERT(type != NANO_VOCAB_TYPE_NONE);
    return id_to_token.at(id).attr;
}

void nano_vocab::impl::tokenizer_st_partition(std::forward_list<fragment_buffer_variant> & buffer, bool parse_special) const {
    for (const nano_token special_id : cache_special_tokens) {
        const auto & data = vocab.get_token_data(special_id);
        const auto & text = data.text;

        if (!parse_special && (data.attr & (NANO_TOKEN_ATTR_CONTROL | NANO_TOKEN_ATTR_UNKNOWN))) {
            continue;
        }

        std::forward_list<fragment_buffer_variant>::iterator it = buffer.begin();
        while (it != buffer.end()) {
            auto & fragment = (*it);

            if (fragment.type == FRAGMENT_BUFFER_VARIANT_TYPE_RAW_TEXT) {
                const auto & raw_text = fragment.raw_text;
                auto raw_text_base_offset = fragment.offset;
                auto raw_text_base_length = fragment.length;

                while (true) {
                    auto match = std::string_view(raw_text.data(), raw_text_base_offset + raw_text_base_length).find(text, raw_text_base_offset);
                    if (match == std::string::npos) {
                        break;
                    }

                    auto source = std::distance(buffer.begin(), it);

                    if (match > raw_text_base_offset) {
                        const int64_t left_reminder_offset = raw_text_base_offset;
                        int64_t left_reminder_length = match - raw_text_base_offset;

                        if (data.attr & NANO_TOKEN_ATTR_LSTRIP) {
                            while (left_reminder_length > 0 && isspace(raw_text[left_reminder_offset + left_reminder_length - 1])) {
                                left_reminder_length--;
                            }
                        }

                        if (left_reminder_length > 0) {
                            buffer.emplace_after(it, raw_text, left_reminder_offset, left_reminder_length);
                            it++;
                        }
                    }

                    buffer.emplace_after(it, special_id);
                    it++;

                    if (match + text.length() < raw_text_base_offset + raw_text_base_length) {
                        int64_t right_reminder_offset = match + text.length();
                        int64_t right_reminder_length = raw_text_base_length - ((match - raw_text_base_offset) + text.length());

                        if (data.attr & NANO_TOKEN_ATTR_RSTRIP) {
                            while (right_reminder_length > 0 && isspace(raw_text[right_reminder_offset])) {
                                right_reminder_offset++;
                                right_reminder_length--;
                            }
                        }

                        if (right_reminder_length > 0) {
                            buffer.emplace_after(it, raw_text, right_reminder_offset, right_reminder_length);
                            it++;
                        }

                        if (source == 0) {
                            buffer.erase_after(buffer.before_begin());
                        } else {
                            buffer.erase_after(std::next(buffer.begin(), (source - 1)));
                        }

                        raw_text_base_offset = right_reminder_offset;
                        raw_text_base_length = right_reminder_length;
                    } else {
                        if (source == 0) {
                            buffer.erase_after(buffer.before_begin());
                        } else {
                            buffer.erase_after(std::next(buffer.begin(), (source - 1)));
                        }
                        break;
                    }
                }
            }
            it++;
        }
    }
}

std::string nano_vocab::impl::token_to_piece_for_cache(nano_token token, bool special) const {
    std::string piece;
    piece.resize(piece.capacity());
    const int n_chars = vocab.token_to_piece(token, &piece[0], piece.size(), 0, special);
    if (n_chars < 0) {
        piece.resize(-n_chars);
        int check = vocab.token_to_piece(token, &piece[0], piece.size(), 0, special);
        GGML_ASSERT(check == -n_chars);
    } else {
        piece.resize(n_chars);
    }

    return piece;
}

static std::string nano_decode_text(const std::string & text) {
    std::string decoded_text;
    decoded_text.reserve(text.size());

    const auto cpts = unicode_cpts_from_utf8(text);
    for (const auto cpt : cpts) {
        try {
            decoded_text += unicode_cpt_to_byte(cpt);
        } catch (const std::out_of_range & /*e*/) {
            const auto utf8 = unicode_cpt_to_utf8(cpt);
            decoded_text += "[UNK_BYTE_0x";
            for (const auto c : utf8) {
                decoded_text += format("%02x", (uint8_t) c);
            }
            decoded_text += text + "]";
        }
    }

    return decoded_text;
}

std::vector<nano_token> nano_vocab::impl::tokenize(
        const std::string & raw_text,
        bool add_special,
        bool parse_special) const {
    GGML_ASSERT(type == NANO_VOCAB_TYPE_BPE && "Tokenizer not initialized.");

    std::vector<nano_token> output;
    std::forward_list<fragment_buffer_variant> fragment_buffer;

    if (!raw_text.empty()) {
        fragment_buffer.emplace_front(raw_text, 0, raw_text.length());
        tokenizer_st_partition(fragment_buffer, parse_special);
    }

    llm_tokenizer_bpe_session session(vocab);

    if (add_special) {
        session.append_bos(output);
    }
    for (const auto & fragment : fragment_buffer) {
        if (fragment.type == FRAGMENT_BUFFER_VARIANT_TYPE_RAW_TEXT) {
            std::string text = fragment.raw_text.substr(fragment.offset, fragment.length);
            session.tokenize(text, output);
        } else {
            session.append(fragment.token, output);
        }
    }

    if (add_special) {
        session.append_eos(output);
        session.check_double_bos_eos(output);
    }

    return output;
}

int32_t nano_vocab::impl::token_to_piece(nano_token token, char * buf, int32_t length, int32_t lstrip, bool special) const {
    static const int attr_special = NANO_TOKEN_ATTR_UNKNOWN | NANO_TOKEN_ATTR_CONTROL;
    const nano_token_attr attr = token_get_attr(token);
    if (!special && (attr & attr_special)) {
        return 0;
    }

    auto _try_copy = [=] (const char * token_str, size_t size) -> int32_t {
        if (size >= static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
            GGML_ABORT("invalid token size: %zu exceeds int32_t limit", size);
        }

        for (int32_t i = 0; i < lstrip && size && *token_str == ' '; ++i) {
            token_str++;
            size--;
        }
        if (length < (int32_t) size) {
            return -(int32_t) size;
        }
        memcpy(buf, token_str, size);
        return (int32_t) size;
    };

    if (!cache_token_to_piece.empty()) {
        const auto & result = cache_token_to_piece.at(token);
        return _try_copy(result.data(), result.size());
    }

    if (0 <= token && token < (int32_t) id_to_token.size()) {
        const std::string & token_text = id_to_token[token].text;
        GGML_ASSERT(type == NANO_VOCAB_TYPE_BPE);
        if (attr & (attr_special | NANO_TOKEN_ATTR_USER_DEFINED)) {
            return _try_copy(token_text.data(), token_text.size());
        }
        if (attr & NANO_TOKEN_ATTR_NORMAL) {
            std::string result = nano_decode_text(token_text);
            return _try_copy(result.data(), result.size());
        }
        if (attr & NANO_TOKEN_ATTR_BYTE) {
            char byte = (char) token_to_byte(token);
            return _try_copy(&byte, 1);
        }
    }

    return 0;
}

const std::string & nano_vocab::impl::token_to_piece(nano_token token) const {
    return cache_token_to_piece.at(token);
}

int32_t nano_vocab::impl::detokenize(
               const nano_token * tokens,
                         int32_t   n_tokens,
                            char * text,
                         int32_t   text_len_max,
                            bool   remove_special,
                            bool   unparse_special) const {
    if (type == NANO_VOCAB_TYPE_NONE) {
        return 0;
    }

    GGML_ASSERT(type == NANO_VOCAB_TYPE_BPE && "Tokenizer not initialized.");

    int32_t avail = text_len_max;
    int64_t total = 0;

    if (remove_special && add_bos) {
        if (n_tokens > 0 && tokens[0] == special_bos_id) {
            n_tokens--;
            tokens++;
        }
    }

    if (remove_special && add_eos) {
        if (n_tokens > 0 && tokens[n_tokens - 1] == special_eos_id) {
            n_tokens--;
        }
    }

    for (int32_t i = 0; i < n_tokens; ++i) {
        GGML_ASSERT(avail >= 0);
        int32_t n_chars = token_to_piece(tokens[i], text, avail, 0, unparse_special);
        if (n_chars < 0) {
            avail = 0;
            total -= n_chars;
        } else if (n_chars > 0) {
            avail -= n_chars;
            text  += n_chars;
            total += n_chars;
        }
    }

    if (total > text_len_max) {
        return total > std::numeric_limits<int32_t>::max() ? std::numeric_limits<int32_t>::min() : -(int32_t) total;
    }

    if (clean_spaces) {
        text -= total;

        const int64_t total1 = total;
        total = total ? 1 : 0;
        for (int32_t i = 1; i < total1; ++i) {
            const char x = text[i];
            if (text[i - 1] == ' ') {
                if (x == '?' || x == '!' || x == '.' || x == ',') {
                    total--;
                }
            }
            text[total++] = x;
        }

        const int64_t total2 = total;
        total = total ? 1 : 0;
        for (int32_t i = 1; i < total2; ++i) {
            const char x = text[i];
            if (x == '\'' && i + 1 < total2 && text[i - 1] == ' ' && text[i + 1] == ' ') {
                total--;
                text[++i] = '\0';
            }
            text[total++] = x;
        }

        const int64_t total3 = total;
        total = total ? 1 : 0;
        for (int32_t i = 1; i < total3; ++i) {
            const char x = text[i];
            if (text[i - 1] == ' ') {
                if (x == '\'' && i + 1 < total3) {
                    const char x1 = text[i + 1];
                    if (x1 == 's' || x1 == 'm') {
                        total--;
                    } else if (i + 2 < total3) {
                        const char x2 = text[i + 2];
                        if ((x1 == 'r' && x2 == 'e') || (x1 == 'v' && x2 == 'e')) {
                            total--;
                        }
                    }
                }
            }
            text[total++] = x;
        }
    }

    return (int32_t) total;
}

void nano_vocab::impl::print_info() const {
    NANO_LOG_INFO("%s: vocab type            = %s\n", __func__, type_name().c_str());
    NANO_LOG_INFO("%s: n_vocab               = %u\n", __func__, vocab.n_tokens());
    NANO_LOG_INFO("%s: n_merges              = %u\n", __func__, (uint32_t) bpe_ranks.size());

    if (special_bos_id  != NANO_TOKEN_NULL)    { NANO_LOG_INFO("%s: BOS token             = %d '%s'\n", __func__, special_bos_id,     id_to_token.at(special_bos_id).text.c_str()); }
    if (special_eos_id  != NANO_TOKEN_NULL)    { NANO_LOG_INFO("%s: EOS token             = %d '%s'\n", __func__, special_eos_id,     id_to_token.at(special_eos_id).text.c_str()); }
    if (special_eot_id  != NANO_TOKEN_NULL)    { NANO_LOG_INFO("%s: EOT token             = %d '%s'\n", __func__, special_eot_id,     id_to_token.at(special_eot_id).text.c_str()); }
    if (special_eom_id  != NANO_TOKEN_NULL)    { NANO_LOG_INFO("%s: EOM token             = %d '%s'\n", __func__, special_eom_id,     id_to_token.at(special_eom_id).text.c_str()); }
    if (special_unk_id  != NANO_TOKEN_NULL)    { NANO_LOG_INFO("%s: UNK token             = %d '%s'\n", __func__, special_unk_id,     id_to_token.at(special_unk_id).text.c_str()); }
    if (special_sep_id  != NANO_TOKEN_NULL)    { NANO_LOG_INFO("%s: SEP token             = %d '%s'\n", __func__, special_sep_id,     id_to_token.at(special_sep_id).text.c_str()); }
    if (special_pad_id  != NANO_TOKEN_NULL)    { NANO_LOG_INFO("%s: PAD token             = %d '%s'\n", __func__, special_pad_id,     id_to_token.at(special_pad_id).text.c_str()); }
    if (special_mask_id != NANO_TOKEN_NULL)    { NANO_LOG_INFO("%s: MASK token            = %d '%s'\n", __func__, special_mask_id,    id_to_token.at(special_mask_id).text.c_str()); }

    if (linefeed_id != NANO_TOKEN_NULL)        { NANO_LOG_INFO("%s: LF token              = %d '%s'\n", __func__, linefeed_id,        id_to_token.at(linefeed_id).text.c_str()); }

    if (special_fim_pre_id != NANO_TOKEN_NULL) { NANO_LOG_INFO("%s: FIM PRE token         = %d '%s'\n", __func__, special_fim_pre_id, id_to_token.at(special_fim_pre_id).text.c_str()); }
    if (special_fim_suf_id != NANO_TOKEN_NULL) { NANO_LOG_INFO("%s: FIM SUF token         = %d '%s'\n", __func__, special_fim_suf_id, id_to_token.at(special_fim_suf_id).text.c_str()); }
    if (special_fim_mid_id != NANO_TOKEN_NULL) { NANO_LOG_INFO("%s: FIM MID token         = %d '%s'\n", __func__, special_fim_mid_id, id_to_token.at(special_fim_mid_id).text.c_str()); }
    if (special_fim_pad_id != NANO_TOKEN_NULL) { NANO_LOG_INFO("%s: FIM PAD token         = %d '%s'\n", __func__, special_fim_pad_id, id_to_token.at(special_fim_pad_id).text.c_str()); }
    if (special_fim_rep_id != NANO_TOKEN_NULL) { NANO_LOG_INFO("%s: FIM REP token         = %d '%s'\n", __func__, special_fim_rep_id, id_to_token.at(special_fim_rep_id).text.c_str()); }
    if (special_fim_sep_id != NANO_TOKEN_NULL) { NANO_LOG_INFO("%s: FIM SEP token         = %d '%s'\n", __func__, special_fim_sep_id, id_to_token.at(special_fim_sep_id).text.c_str()); }

    for (const auto & id : special_eog_ids) {
        NANO_LOG_INFO("%s: EOG token             = %d '%s'\n", __func__, id, id_to_token.at(id).text.c_str());
    }

    NANO_LOG_INFO("%s: max token length      = %d\n", __func__, max_token_len);
}

nano_vocab::nano_vocab() : pimpl(new impl(*this)) {}

nano_vocab::~nano_vocab() = default;

void nano_vocab::load(nano_model_loader & ml, const LLM_KV & kv) {
    pimpl->load(ml, kv);
}

enum nano_vocab_type nano_vocab::get_type() const {
    return pimpl->type;
}

enum nano_vocab_pre_type nano_vocab::get_pre_type() const {
    return pimpl->pre_type;
}

uint32_t nano_vocab::n_tokens() const {
    return (uint32_t) pimpl->id_to_token.size();
}

uint32_t nano_vocab::n_token_types() const {
    return (uint32_t) pimpl->n_token_types;
}

std::string nano_vocab::type_name() const {
    return pimpl->type_name();
}

bool nano_vocab::is_normal(nano_token id) const {
    return pimpl->is_normal(id);
}

bool nano_vocab::is_unknown(nano_token id) const {
    return pimpl->is_unknown(id);
}

bool nano_vocab::is_control(nano_token id) const {
    return pimpl->is_control(id);
}

bool nano_vocab::is_byte(nano_token id) const {
    return pimpl->is_byte(id);
}

bool nano_vocab::is_user_defined(nano_token id) const {
    return pimpl->is_user_defined(id);
}

bool nano_vocab::is_unused(nano_token id) const {
    return pimpl->is_unused(id);
}

bool nano_vocab::is_eog(nano_token id) const {
    return pimpl->is_eog(id);
}

uint8_t nano_vocab::token_to_byte(nano_token id) const {
    return pimpl->token_to_byte(id);
}

nano_token nano_vocab::byte_to_token(uint8_t ch) const {
    GGML_ASSERT(get_type() == NANO_VOCAB_TYPE_BPE);
    return pimpl->token_to_id.at(unicode_byte_to_utf8(ch));
}

nano_token nano_vocab::text_to_token(const std::string & text) const {
    GGML_ASSERT(pimpl->type != NANO_VOCAB_TYPE_NONE);
    auto it = pimpl->token_to_id.find(text);
    if (it != pimpl->token_to_id.end()) {
        return it->second;
    }
    return NANO_TOKEN_NULL;
}

const nano_vocab::token_data & nano_vocab::get_token_data(nano_token id) const {
    GGML_ASSERT(pimpl->type != NANO_VOCAB_TYPE_NONE);
    return pimpl->id_to_token.at(id);
}

const char * nano_vocab::token_get_text(nano_token id) const {
    GGML_ASSERT(pimpl->type != NANO_VOCAB_TYPE_NONE);
    return pimpl->id_to_token.at(id).text.c_str();
}

float nano_vocab::token_get_score(nano_token id) const {
    GGML_ASSERT(pimpl->type != NANO_VOCAB_TYPE_NONE);
    return pimpl->id_to_token.at(id).score;
}

nano_token_attr nano_vocab::token_get_attr(nano_token id) const {
    return pimpl->token_get_attr(id);
}

nano_token nano_vocab::token_bos() const {
    return pimpl->special_bos_id;
}

nano_token nano_vocab::token_eos() const {
    return pimpl->special_eos_id;
}

nano_token nano_vocab::token_eot() const {
    return pimpl->special_eot_id;
}

nano_token nano_vocab::token_eom() const {
    return pimpl->special_eom_id;
}

nano_token nano_vocab::token_unk() const {
    return pimpl->special_unk_id;
}

nano_token nano_vocab::token_sep() const {
    return pimpl->special_sep_id;
}

nano_token nano_vocab::token_nl() const {
    return pimpl->linefeed_id;
}

nano_token nano_vocab::token_pad() const {
    return pimpl->special_pad_id;
}

nano_token nano_vocab::token_prefix() const {
    return pimpl->special_fim_pre_id;
}

nano_token nano_vocab::token_middle() const {
    return pimpl->special_fim_mid_id;
}

nano_token nano_vocab::token_suffix() const {
    return pimpl->special_fim_suf_id;
}

nano_token nano_vocab::token_fim_pre() const {
    return pimpl->special_fim_pre_id;
}

nano_token nano_vocab::token_fim_suf() const {
    return pimpl->special_fim_suf_id;
}

nano_token nano_vocab::token_fim_mid() const {
    return pimpl->special_fim_mid_id;
}

nano_token nano_vocab::token_fim_pad() const {
    return pimpl->special_fim_pad_id;
}

nano_token nano_vocab::token_fim_rep() const {
    return pimpl->special_fim_rep_id;
}

nano_token nano_vocab::token_fim_sep() const {
    return pimpl->special_fim_sep_id;
}

nano_token nano_vocab::token_mask() const {
    return pimpl->special_mask_id;
}

bool nano_vocab::get_add_bos() const {
    return pimpl->add_bos;
}

bool nano_vocab::get_add_eos() const {
    return pimpl->add_eos;
}

bool nano_vocab::get_ignore_merges() const {
    return pimpl->ignore_merges;
}

bool nano_vocab::get_clean_spaces() const {
    return pimpl->clean_spaces;
}

const std::vector<nano_token> & nano_vocab::get_suppress_tokens() const {
    return pimpl->suppress_tokens;
}

int nano_vocab::max_token_len() const {
    return pimpl->max_token_len;
}

int nano_vocab::find_bpe_rank(std::string_view token_left, std::string_view token_right) const {
    GGML_ASSERT(token_left.find(' ')  == std::string_view::npos);
    GGML_ASSERT(token_right.find(' ') == std::string_view::npos);

    auto it = pimpl->bpe_ranks.find(std::make_pair(token_left, token_right));
    if (it == pimpl->bpe_ranks.end()) {
        return -1;
    }

    return it->second;
}

int32_t nano_vocab::tokenize(
                  const char * text,
                     int32_t   text_len,
                 nano_token * tokens,
                     int32_t   n_tokens_max,
                        bool   add_special,
                        bool   parse_special) const {
    auto res = tokenize(std::string(text, text_len), add_special, parse_special);
    if (res.size() >= static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
        NANO_LOG_ERROR("%s: tokenization result size %zu exceeds int32_t limit\n", __func__, res.size());
        return std::numeric_limits<int32_t>::min();
    }

    if (n_tokens_max < (int) res.size()) {
        return -((int) res.size());
    }

    for (size_t i = 0; i < res.size(); i++) {
        tokens[i] = res[i];
    }

    return res.size();
}

std::vector<nano_token> nano_vocab::tokenize(
        const std::string & raw_text,
        bool add_special,
        bool parse_special) const {
    return pimpl->tokenize(raw_text, add_special, parse_special);
}

const std::string & nano_vocab::token_to_piece(nano_token token) const {
    return pimpl->token_to_piece(token);
}

int32_t nano_vocab::token_to_piece(nano_token token, char * buf, int32_t length, int32_t lstrip, bool special) const {
    return pimpl->token_to_piece(token, buf, length, lstrip, special);
}

int32_t nano_vocab::detokenize(
               const nano_token * tokens,
                         int32_t   n_tokens,
                            char * text,
                         int32_t   text_len_max,
                            bool   remove_special,
                            bool   unparse_special) const {
    return pimpl->detokenize(tokens, n_tokens, text, text_len_max, remove_special, unparse_special);
}

std::string nano_vocab::detokenize(const std::vector<nano_token> & tokens, bool special) const {
    std::string text;
    text.resize(std::max(text.capacity(), tokens.size()));
    int32_t n_chars = detokenize(tokens.data(), (int32_t) tokens.size(), &text[0], (int32_t) text.size(), false, special);
    if (n_chars == std::numeric_limits<int32_t>::min()) {
        throw std::runtime_error("detokenize: output text too large, result exceeds int32_t limit");
    }
    if (n_chars < 0) {
        text.resize(-n_chars);
        n_chars = detokenize(tokens.data(), (int32_t) tokens.size(), &text[0], (int32_t) text.size(), false, special);
        GGML_ASSERT(n_chars <= (int32_t) text.size());
    }

    text.resize(n_chars);
    return text;
}

void nano_vocab::print_info() const {
    pimpl->print_info();
}

//
// interface implementation
//

int32_t nano_vocab_n_tokens(const struct nano_vocab * vocab) {
    return vocab->n_tokens();
}

enum nano_vocab_type nano_vocab_type(const struct nano_vocab * vocab) {
    return vocab->get_type();
}

const char * nano_vocab_get_text(const struct nano_vocab * vocab, nano_token token) {
    return vocab->token_get_text(token);
}

enum nano_token_attr nano_vocab_get_attr(const struct nano_vocab * vocab, nano_token token) {
    return vocab->token_get_attr(token);
}

bool nano_vocab_is_eog(const struct nano_vocab * vocab, nano_token token) {
    return vocab->is_eog(token);
}

nano_token nano_vocab_bos(const struct nano_vocab * vocab) {
    return vocab->token_bos();
}

nano_token nano_vocab_eos(const struct nano_vocab * vocab) {
    return vocab->token_eos();
}

bool nano_vocab_get_add_bos(const struct nano_vocab * vocab) {
    return vocab->get_add_bos();
}

bool nano_vocab_get_add_eos(const struct nano_vocab * vocab) {
    return vocab->get_add_eos();
}

const nano_token * nano_vocab_get_suppress_tokens(const struct nano_vocab * vocab, int32_t * n_suppress_tokens) {
    const std::vector<nano_token> & tokens = vocab->get_suppress_tokens();
    if (n_suppress_tokens) {
        *n_suppress_tokens = (int32_t) tokens.size();
    }
    return tokens.data();
}

nano_token nano_vocab_mask(const struct nano_vocab * vocab) {
    return vocab->token_mask();
}

//
// tokenization
//

int32_t nano_tokenize(
    const struct nano_vocab * vocab,
                  const char * text,
                     int32_t   text_len,
                 nano_token * tokens,
                     int32_t   n_tokens_max,
                        bool   add_special,
                        bool   parse_special) {
    return vocab->tokenize(text, text_len, tokens, n_tokens_max, add_special, parse_special);
}

int32_t nano_token_to_piece(
    const struct nano_vocab * vocab,
                 nano_token   token,
                        char * buf,
                     int32_t   length,
                     int32_t   lstrip,
                        bool   special) {
    return vocab->token_to_piece(token, buf, length, lstrip, special);
}

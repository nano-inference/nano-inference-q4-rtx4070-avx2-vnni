#pragma once

#include "nano.h"

#include <memory>
#include <string>
#include <string_view>
#include <vector>

// pre-tokenization types
enum nano_vocab_pre_type {
    NANO_VOCAB_PRE_TYPE_DEFAULT = 0,
    NANO_VOCAB_PRE_TYPE_QWEN35  = 46,
};

struct LLM_KV;
struct nano_model_loader;

struct nano_vocab {
    struct token_data {
        std::string     text;
        float           score;
        nano_token_attr attr;
    };

    nano_vocab();
    ~nano_vocab();

    void load(nano_model_loader & ml, const LLM_KV & kv);

    enum nano_vocab_type     get_type()     const;
    enum nano_vocab_pre_type get_pre_type() const;

    uint32_t n_tokens() const;
    uint32_t n_token_types() const;

    std::string type_name() const;

    bool is_normal      (nano_token id) const;
    bool is_unknown     (nano_token id) const;
    bool is_control     (nano_token id) const;
    bool is_byte        (nano_token id) const;
    bool is_user_defined(nano_token id) const;
    bool is_unused      (nano_token id) const;
    bool is_eog         (nano_token id) const;

    uint8_t    token_to_byte(nano_token id) const;
    nano_token byte_to_token(uint8_t ch)    const;

    nano_token text_to_token(const std::string & text) const;

    const token_data & get_token_data(nano_token id) const;

    const char *    token_get_text (nano_token id) const;
    float           token_get_score(nano_token id) const;
    nano_token_attr token_get_attr (nano_token id) const;

    nano_token token_bos() const;
    nano_token token_eos() const;
    nano_token token_eot() const;
    nano_token token_eom() const;
    nano_token token_unk() const;
    nano_token token_sep() const;
    nano_token token_nl () const;
    nano_token token_pad() const;
    nano_token token_mask() const;

    nano_token token_prefix() const;
    nano_token token_middle() const;
    nano_token token_suffix() const;

    nano_token token_fim_pre() const;
    nano_token token_fim_suf() const;
    nano_token token_fim_mid() const;
    nano_token token_fim_pad() const;
    nano_token token_fim_rep() const;
    nano_token token_fim_sep() const;

    bool get_add_bos      () const;
    bool get_add_eos      () const;
    bool get_ignore_merges() const;
    bool get_clean_spaces () const;

    const std::vector<nano_token> & get_suppress_tokens() const;

    int max_token_len() const;

    int find_bpe_rank(std::string_view token_left, std::string_view token_right) const;

    int32_t tokenize(
                  const char * text,
                     int32_t   text_len,
                  nano_token * tokens,
                     int32_t   n_tokens_max,
                        bool   add_special,
                        bool   parse_special) const;

    std::vector<nano_token> tokenize(
            const std::string & raw_text,
                         bool   add_special,
                         bool   parse_special = false) const;

    // does not write null-terminator to buf
    int32_t token_to_piece(
                  nano_token   token,
                        char * buf,
                     int32_t   length,
                     int32_t   lstrip,
                        bool   special) const;

    // use cached data
    const std::string & token_to_piece(nano_token token) const;

    int32_t detokenize(
            const nano_token * tokens,
                      int32_t   n_tokens,
                         char * text,
                      int32_t   text_len_max,
                         bool   remove_special,
                         bool   unparse_special) const;

    std::string detokenize(
            const std::vector<nano_token> & tokens,
                                     bool   special) const;

    void print_info() const;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

#pragma once

#include "nano.h"

#include <map>
#include <memory>
#include <regex>
#include <string>
#include <vector>

struct nano_vocab;

// grammar element type
enum nano_gretype {
    // end of rule definition
    NANO_GRETYPE_END            = 0,

    // start of alternate definition for rule
    NANO_GRETYPE_ALT            = 1,

    // non-terminal element: reference to rule
    NANO_GRETYPE_RULE_REF       = 2,

    // terminal element: character (code point)
    NANO_GRETYPE_CHAR           = 3,

    // inverse char(s) ([^a], [^a-b] [^abc])
    NANO_GRETYPE_CHAR_NOT       = 4,

    // modifies a preceding NANO_GRETYPE_CHAR or NANO_GRETYPE_CHAR_ALT to
    // be an inclusive range ([a-z])
    NANO_GRETYPE_CHAR_RNG_UPPER = 5,

    // modifies a preceding NANO_GRETYPE_CHAR or
    // NANO_GRETYPE_CHAR_RNG_UPPER to add an alternate char to match ([ab], [a-zA])
    NANO_GRETYPE_CHAR_ALT       = 6,

    // any character (.)
    NANO_GRETYPE_CHAR_ANY       = 7,

    // terminal element: token (<[token-id]>, <[token-id,token-id-token-id]>)
    NANO_GRETYPE_TOKEN          = 8,

    // inverse token (!<[token-id]>, !<[token-id,token-id-token-id]>)
    NANO_GRETYPE_TOKEN_NOT      = 9,

    // modifies a preceding NANO_GRETYPE_TOKEN, NANO_GRETYPE_TOKEN_NOT, or NANO_GRETYPE_TOKEN_ALT to be an inclusive range (<[1-5]>)
    NANO_GRETYPE_TOKEN_RNG_UPPER = 10,

    // modifies a preceding NANO_GRETYPE_TOKEN, NANO_GRETYPE_TOKEN_NOT, or NANO_GRETYPE_TOKEN_RNG_UPPER to add an alternate token to match (<[1,5]>, <[1-5,9]>)
    NANO_GRETYPE_TOKEN_ALT       = 11,
};

typedef struct nano_grammar_element {
    enum nano_gretype type;
    uint32_t           value; // Unicode code point, rule ID, or token ID
} nano_grammar_element;

struct nano_partial_utf8 {
    uint32_t value;    // bit value so far (unshifted)
    int      n_remain; // num bytes remaining; -1 indicates invalid sequence
};

struct nano_grammar_candidate {
    size_t               index;
    const uint32_t     * code_points;
    nano_partial_utf8   partial_utf8;
    nano_token          id;
    bool                 opaque;
};

using nano_grammar_rule  = std::vector<      nano_grammar_element>;
using nano_grammar_stack = std::vector<const nano_grammar_element *>;

using nano_grammar_rules      = std::vector<nano_grammar_rule>;
using nano_grammar_stacks     = std::vector<nano_grammar_stack>;
using nano_grammar_candidates = std::vector<nano_grammar_candidate>;

// TODO: remove, needed for tests atm
// be positioned at a character range (see `nano_grammar_advance_stack`), and
// produces the N possible stacks if the given char is accepted at those
// positions
void nano_grammar_accept(struct nano_grammar * grammar, uint32_t chr);

std::vector<nano_grammar_candidate> nano_grammar_reject_candidates_for_stack(
        const nano_grammar_rules      & rules,
        const nano_grammar_stack      & stack,
        const nano_grammar_candidates & candidates);

std::pair<std::vector<uint32_t>, nano_partial_utf8> nano_grammar_decode_utf8(
        const std::string  & src,
        nano_partial_utf8   partial_start);

struct nano_grammar_parser {
    const nano_vocab * vocab;
    std::map<std::string, uint32_t> symbol_ids;

    nano_grammar_rules rules;

    nano_grammar_parser(const struct nano_vocab * vocab = nullptr) : vocab(vocab) {}

    nano_grammar_stack c_rules() const;

    uint32_t get_symbol_id(const char * src, size_t len);
    uint32_t generate_symbol_id(const std::string & base_name);

    void add_rule(uint32_t rule_id, const nano_grammar_rule & rule);

    const char * parse_alternates(
            const char        * src,
            const std::string & rule_name,
            uint32_t            rule_id,
            bool                is_nested,
            uint32_t            depth = 0);

    const char * parse_sequence(
            const char         * src,
            const std::string  & rule_name,
            nano_grammar_rule & rule,
            bool               is_nested,
            uint32_t           depth = 0);

    const char * parse_rule(const char * src);

    bool parse(const char * src);
    void print(FILE * file);
};

struct nano_grammar_trigger_pattern {
    std::string pattern;
    std::regex  regex;

    size_t find(const std::string & input) const;
};

struct nano_grammar_decoded_vocab {
    std::vector<uint32_t>          code_points; // concatenated null-terminated UTF-8 codepoint sequences per token id
    std::vector<uint32_t>          offsets;     // start offset into code_points per token id (UINT32_MAX if empty/eog/nul)
    std::vector<nano_partial_utf8> partials;    // trailing partial_utf8 state per token id
};

struct nano_grammar {
    // maintain a list of nano_tokens and their positions in the trigger_buffer
    using token_pos = std::pair<nano_token, std::pair<size_t, size_t>>;

    // note: allow null vocab for testing (not great)
    const nano_vocab * vocab;

    const std::shared_ptr<const nano_grammar_rules> rules;
    nano_grammar_stacks stacks;

    // buffer for partially generated UTF-8 sequence from accepted tokens
    nano_partial_utf8 partial_utf8;

    // lazy grammars wait for trigger words or tokens before constraining the sampling.
    // we still have trigger_tokens for non-lazy grammars to force printing of special trigger tokens.
    // (useful e.g. for tool_choice=required)
    bool                     lazy             = false;
    bool                     awaiting_trigger = false; // Initialized to true for lazy grammars only
    std::string              trigger_buffer;           // Output buffered by lazy grammar. Will be cleared once trigger is found.
    std::vector<token_pos>   trigger_buffer_positions; // Tokens buffered by lazy grammar. Used to replay when a trigger is found.
    std::vector<nano_token> trigger_tokens;           // Tokens that trigger a lazy grammar, or tokens to force printing of (even if special).
    std::vector<nano_grammar_trigger_pattern>
                             trigger_patterns;         // Regular expressions that trigger a lazy grammar. Must be a full match of the entire generated
                                                       // string, and the grammar will be given the string from the first match group onwards.

    // token ids named by token rules, as sorted inclusive ranges. char rules never match these tokens.
    std::vector<std::pair<uint32_t, uint32_t>> opaque_tokens;

    // lazily populated flat UTF-8 decode cache for partial_utf8.n_remain == 0 full-vocab masking (shared across clones).
    mutable std::shared_ptr<const nano_grammar_decoded_vocab> decoded_vocab_cache;
};

//
// internal API
//

// note: needed for tests (not great)
struct nano_grammar * nano_grammar_init_impl(
        const struct nano_vocab * vocab,
        const nano_grammar_element ** rules,
        size_t n_rules,
        size_t start_rule_index);

struct nano_grammar * nano_grammar_init_impl(
        const struct nano_vocab * vocab,
                      const char * grammar_str,
                      const char * grammar_root,
                              bool lazy,
                     const char ** trigger_patterns,
                            size_t num_trigger_patterns,
               const nano_token * trigger_tokens,
                            size_t num_trigger_tokens);

void nano_grammar_free_impl(struct nano_grammar * grammar);

struct nano_grammar * nano_grammar_clone_impl(const struct nano_grammar & grammar);

// TODO: move the API below as member functions of nano_grammar
void nano_grammar_apply_impl(
        const struct nano_grammar & grammar,
            nano_token_data_array * cur_p);

void nano_grammar_accept_impl(
              struct nano_grammar & grammar,
                       nano_token   token);

void nano_grammar_accept_str(
              struct nano_grammar & grammar,
                 const std::string & piece);

void nano_grammar_accept_token(
              struct nano_grammar & grammar,
                       nano_token   token,
                 const std::string & piece);

// true if a token rule names the token, char rules do not match it
bool nano_grammar_is_opaque(const nano_grammar & grammar, nano_token token);

#pragma once

#include <cstdint>
#include <initializer_list>
#include <unordered_set>
#include <utility>

static const uint32_t MAX_CODEPOINTS = 0x110000;

extern const std::initializer_list<std::pair<uint32_t, uint16_t>> unicode_ranges_flags;
extern const std::unordered_set<uint32_t> unicode_set_whitespace;

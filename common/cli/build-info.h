#pragma once

#include <cstdio>

int nano_build_number(void);

const char * nano_commit(void);
const char * nano_compiler(void);

const char * nano_build_target(void);
const char * nano_build_info(void);

void nano_print_build_info(const char *, FILE * = stderr);

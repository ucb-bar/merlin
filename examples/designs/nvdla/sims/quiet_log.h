// Takes the place of cmod/include/log.h in NVDLA's C model, whose guard it uses: build.sh includes it before every source file.
//
// The original formats a message for every atom that moves, also if nobody reads it, which takes 99 % of the time of a layer. Here only
// the messages of an error are left, with the same text.

#ifndef __LOG_H__
#define __LOG_H__

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <sstream>

#include <systemc.h>

#define cslDebug(args)
#define cslInfo(args)
#define cslAssert(expr) sc_assert(expr)
#define FAIL(args) FAILInternal args
#define Fail(...) FAILInternal(__VA_ARGS__)
#define FAILInternal(...)                                                                                              \
    do {                                                                                                               \
        char text[2048];                                                                                               \
        const int start = snprintf(text, sizeof text, "%d:", __LINE__);                                                \
        snprintf(text + start, sizeof text - start, __VA_ARGS__);                                                      \
        SC_REPORT_FATAL(strrchr(__FILE__, '/') + 1, text);                                                             \
    } while (0)

#endif

/* Conversions to bf16 that LLVM calls and the RV64 GCC runtime lacks. The psABI returns a bf16
 * in the low half of a floating register, with ones above it. */
#include <stdint.h>
#include <string.h>

static float bf16_from_bits(uint32_t bits) {
    uint32_t word;
    if ((bits & 0x7fffffff) > 0x7f800000)
        word = (bits >> 16 & 0x8000) | 0x7fc0;
    else
        word = (bits + 0x7fff + (bits >> 16 & 1)) >> 16; /* half to even */
    word |= 0xffff0000;
    float result;
    memcpy(&result, &word, sizeof(result));
    return result;
}

float __truncsfbf2(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    return bf16_from_bits(bits);
}

float __truncdfbf2(double value) {
    float near = (float)value;
    uint32_t bits;
    memcpy(&bits, &near, sizeof(bits));
    /* Round to odd first, so that the second rounding sees on which side of a tie the value was. */
    if (value == value && (double)near != value) {
        double wide = near;
        bits -= value < 0 ? wide < value : wide > value;
        bits |= 1;
    }
    return bf16_from_bits(bits);
}

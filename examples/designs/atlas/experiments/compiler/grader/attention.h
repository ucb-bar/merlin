/* Run the outlined FP32 region once, between two verified matrix images. */
static float scores[ROWS][COLS] __attribute__((aligned(64)));
static float probabilities[ROWS][COLS] __attribute__((aligned(64)));
static uint8_t scratch[TEMPORARY_BYTES] __attribute__((aligned(64)));

/* Newlib libm's single-threaded errno hook for the bare-metal driver. */
int *__errno(void) {
    static int value;
    return &value;
}

extern float __real_expf(float);
struct entry { uint32_t key; float result; };

/* Keep the libm call and its stack frame off the hit path. */
static __attribute__((noinline)) float fill(struct entry *slot, uint32_t bits, float x) {
    *slot = (struct entry){bits, __real_expf(x)};
    return slot->result;
}

/* Cache only bit-identical arguments to libm. Start cold on every inference. */
float __wrap_expf(float x) {
    static struct entry table[4096];
    uint32_t bits;
    memcpy(&bits, &x, sizeof(bits));
    if (!bits) return 1.0f;
    struct entry *slot = table + ((bits * 2654435761u) >> 20);
    return bits == slot->key ? slot->result : fill(slot, bits, x);
}

/* BF16 readouts are stored as two column halves per tile. */
static void unpack(const uint32_t *source) {
    for (unsigned i = 0; i < ROWS; ++i) {
        for (unsigned j = 0; j < COLS; j += TILE / 2) {
            unsigned tile = (i / TILE) * TILES_PER_ROW + j / TILE;
            unsigned plane = tile * 2 + (j % TILE) / (TILE / 2);
            const uint32_t *row = source + (plane * TILE + i % TILE) * (TILE / 4);
            unsigned width = COLS - j < TILE / 2 ? COLS - j : TILE / 2;
            for (unsigned k = 0; k < width; ++k) {
                uint16_t bf;
                memcpy(&bf, (const uint8_t *)row + k * sizeof(bf), sizeof(bf));
                uint32_t bits = (uint32_t)bf << 16;
                memcpy(&scores[i][j + k], &bits, sizeof(bits));
            }
        }
    }
}

/* Observe BF16 first, then round E4M3 before flushing subnormals. */
static uint16_t bf16(float x) {
    uint32_t bits;
    memcpy(&bits, &x, sizeof(bits));
    if ((bits & 0x7f800000) == 0x7f800000) return 0x7f80;
    return (bits + 0x7fff + ((bits >> 16) & 1)) >> 16;
}

static uint8_t fp8(float x, int exponent) {
    uint16_t bf = bf16(x);
    int mag = bf & 0x7fff;
    if (mag >= 0x7f80) return 0x7f;  /* fails the finite-input frame check */
    int code = ((mag + 7 + ((mag >> 4) & 1)) >> 4) - (127 - 7 + exponent) * 8;
    if (mag < 128 || code < 8) return 0;
    return ((bf >> 8) & 128) | (code > 126 ? 126 : code);
}

static int probability_exponent(void) {
#ifdef FIXED_EXPONENT
    return FIXED_EXPONENT;
#else
    unsigned peak = 0;
    for (unsigned i = 0; i < ROWS; ++i)
        for (unsigned j = 0; j < COLS; ++j) {
            unsigned value = bf16(probabilities[i][j]) & 0x7fff;
            if (value > peak) peak = value;
        }
    if (!peak) return 0;
    /* 448 = 1.75 * 2^8. A BF16 significand above 1.75 would clip. */
    return (int)(peak >> 7) - 127 - 8 + (NEVER_CLIP && (peak & 127) > 96);
#endif
}

static int pack(void) {
    int exponent = probability_exponent();
    int shift = exponent + VALUE_EXPONENT;
    if (exponent < -127 || exponent > 127 || shift < -126 || shift > 0) return 0;
    /* One broadcast BF16 multiplier shared by all PV readouts. */
    uint32_t scale = ((127 + shift) << 7) * 0x10001u;
    for (unsigned i = 0; i < TILE * TILE / 2; ++i) frame[SCALE_POSITION + i] = scale;
    for (unsigned t = 0; t < sizeof(positions) / sizeof(*positions); ++t) {
        uint8_t *dst = (uint8_t *)(frame + positions[t]);
        unsigned row = t / TILES_PER_ROW * TILE, col = t % TILES_PER_ROW * TILE;
        if (row + TILE > ROWS || col + TILE > COLS) memset(dst, 0, TILE * TILE);
        unsigned width = COLS - col < TILE ? COLS - col : TILE;
        for (unsigned i = 0; i < TILE && row + i < ROWS; ++i)
            for (unsigned j = 0; j < width; ++j)
                dst[i * TILE + j] = fp8(probabilities[row + i][col + j], exponent);
    }
    return 1;
}

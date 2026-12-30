"""Emit a C11 prefill, cache update and decode example using Merlin's static driver.

Run with the Merlin environment:
    python tests/fixtures/runtime/emit_static_session.py > session.c
    cc -std=c11 -O2 session.c -o session && ./session
"""

from merlin.runtime import link_calls
from merlin.runtime.abi import Param
from merlin.runtime.static import static_driver


def session():
    inputs = ("prompt", "initial", "position", "token")
    returns = ("updated", "score")
    shapes = {"prompt": (2,), "initial": (4, 2), "position": (), "token": (),
              "keys": (2,), "values": (2,), "updated": (4, 2), "score": ()}
    types = {slot: Param(slot, "i32", shape) for slot, shape in shapes.items()}
    # Calls are lowered to the C symbols below; a Python executor is unnecessary.
    calls = [
        ("prefill", ("prompt",), ("keys", "values"), None),
        ("write_cache", ("initial", "position", "keys", "values"), ("updated",), None),
        ("decode", ("token", "updated"), ("score",), None),
    ]
    graph = link_calls(calls, inputs=inputs, returns=returns)
    entries = []
    for name, reads, writes, _ in calls:
        # The checked cache-update callback can refuse an out-of-bounds position.
        signature = None if name == "write_cache" else [
            *(types[slot] for slot in reads),
            *(Param(slot, "i32", shapes[slot], output=True) for slot in writes),
        ]
        entries.append((name, signature))
    return static_driver(graph, inputs=inputs, returns=returns, types=types, entries=entries)


# Each phase reads the pointers it receives at invocation. A backend can link
# real compiled prefill/decode objects exporting these same typed signatures.
IMPLEMENTATIONS = """
void prefill(const int32_t *prompt, int32_t *keys, int32_t *values) {
    for (unsigned i = 0; i < 2; ++i) {
        keys[i] = prompt[i];
        values[i] = prompt[i] + 10;
    }
}

int write_cache(void *context, const void *const *inputs, void *const *outputs) {
    (void)context;
    const int32_t *prior = inputs[0], *position = inputs[1];
    const int32_t *keys = inputs[2], *values = inputs[3];
    int32_t *next = outputs[0];
    if (*position < 0 || *position > 2) return 9;
    memcpy(next, prior, 8 * sizeof(*prior));
    for (int i = 0; i < 2; ++i) {
        next[2 * (*position + i)] = keys[i];
        next[2 * (*position + i) + 1] = values[i];
    }
    return 0;
}

void decode(const int32_t *token, const int32_t *cache, int32_t *score) {
    *score = *token;
    for (int i = 0; i < 4; ++i) *score += cache[2*i] + cache[2*i + 1];
}
"""

MAIN = """
int main(void) {
    int32_t prompt[] = {2, 4}, prior[] = {10, 20, 30, 40, 50, 60, 70, 80};
    int32_t position = 1, token = 7, score = -1, updated[8] = {0};
    const void *inputs[] = {prompt, prior, &position, &token};
    void *outputs[] = {updated, &score};
    _Alignas(16) unsigned char workspace[WORKSPACE_BYTES];
    if (merlin_forward(NULL, inputs, outputs, workspace, sizeof(workspace))) return 1;
    const int32_t expected[] = {10, 20, 2, 12, 4, 14, 70, 80};
    if (memcmp(updated, expected, sizeof(expected)) || score != 219) return 2;

    // A different prompt and insertion position change the live decode result.
    prompt[0] = -1;
    position = 2;
    if (merlin_forward(NULL, inputs, outputs, workspace, sizeof(workspace))) return 3;
    const int32_t second[] = {10, 20, 30, 40, -1, 9, 4, 14};
    if (memcmp(updated, second, sizeof(second)) || score != 133) return 4;
    const int32_t original[] = {10, 20, 30, 40, 50, 60, 70, 80};
    if (memcmp(prior, original, sizeof(original))) return 5;

    // Failure precedes decode and publication of either caller-owned result.
    position = 3;
    if (merlin_forward(NULL, inputs, outputs, workspace, sizeof(workspace)) != 9) return 6;
    if (memcmp(updated, second, sizeof(second)) || score != 133) return 7;
    return 0;
}
"""


if __name__ == "__main__":
    driver = session()
    print(f"#define WORKSPACE_BYTES {driver.workspace_bytes}")
    print(driver.source + IMPLEMENTATIONS + MAIN)

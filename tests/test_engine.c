/* Engine regression tests that need no model weights (only weights/tokenizer.bin).
 * Includes the sources directly to reach their static functions. */
#include "../src/gpt2.c"
#include "../src/tokenizer.c"

static int failures = 0;
#define CHECK(cond, ...) do { if (!(cond)) { failures++; printf("FAIL: " __VA_ARGS__); printf("\n"); } } while (0)

static void check_encode(const char *text, const int *want, int n)
{
    int ids[256], len = 0;
    gpt2_encode(text, ids, &len);
    CHECK(len == n && memcmp(ids, want, (size_t)n * sizeof(int)) == 0, "encode \"%s\"", text);
    char *back = gpt2_decode(ids, len);
    CHECK(strcmp(back, text) == 0, "decode(encode(\"%s\")) = \"%s\"", text, back);
    free(back);
}

int main(int argc, char **argv)
{
    /* softmax([0, ln 2, ln 5]) = [1/8, 2/8, 5/8] */
    float x[3] = { 0.0f, 0.69314718f, 1.60943791f };
    softmax_inplace(x, 3);
    CHECK(fabsf(x[0] - 0.125f) < 1e-5f && fabsf(x[1] - 0.25f) < 1e-5f && fabsf(x[2] - 0.625f) < 1e-5f,
          "softmax gave %f %f %f", x[0], x[1], x[2]);

    tokenizer_load(argc > 1 ? argv[1] : "weights/tokenizer.bin");
#include "tokenizer_cases.inc"
    tokenizer_free();

    printf("%s\n", failures ? "engine tests FAILED" : "engine tests passed");
    return failures != 0;
}

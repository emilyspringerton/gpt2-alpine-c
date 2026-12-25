#include "tokenizer.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

TokenStr decoder[GPT2_VOCAB_SIZE];

int num_merges;
Merge *merges;

/* Raw byte -> GPT-2 token ID, built from the 1-byte entries of the vocab. */
static int byte_to_id[256];

void tokenizer_load(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "Failed to open %s\n", path);
        exit(1);
    }
    
    int vs;
    if (fread(&vs, sizeof(int), 1, f) != 1 || vs != GPT2_VOCAB_SIZE) {
        fprintf(stderr, "Vocab size mismatch or read error\n");
        exit(1);
    }

    for (int i = 0; i < 256; i++) byte_to_id[i] = -1;

    for (int i = 0; i < GPT2_VOCAB_SIZE; i++) {
        if (fread(&decoder[i].len, sizeof(int), 1, f) != 1) {
            fprintf(stderr, "Failed to read token length at index %d\n", i);
            exit(1);
        }
        decoder[i].bytes = malloc(decoder[i].len);
        if (fread(decoder[i].bytes, 1, decoder[i].len, f) != (size_t)decoder[i].len) {
            fprintf(stderr, "Failed to read token bytes at index %d\n", i);
            exit(1);
        }
        if (decoder[i].len == 1)
            byte_to_id[(unsigned char)decoder[i].bytes[0]] = i;
    }

    for (int i = 0; i < 256; i++) {
        if (byte_to_id[i] < 0) {
            fprintf(stderr, "%s: no token for byte %d (rebuild with: make tokenizer)\n", path, i);
            exit(1);
        }
    }

    if (fread(&num_merges, sizeof(int), 1, f) != 1) {
        fprintf(stderr, "Failed to read num_merges\n");
        exit(1);
    }
    merges = malloc(num_merges * sizeof(Merge));
    if (fread(merges, sizeof(Merge), num_merges, f) != (size_t)num_merges) {
        fprintf(stderr, "Failed to read merge table\n");
        exit(1);
    }
    
    fclose(f);
}

void tokenizer_free() {
    for (int i = 0; i < GPT2_VOCAB_SIZE; i++) {
        free(decoder[i].bytes);
    }
    free(merges);
}

/* Byte classes for GPT-2's pre-tokenizer. Bytes >= 128 count as letters, which is
 * right for accented and CJK text but approximate for non-ASCII punctuation. */
static int is_space(unsigned char c)  { return c == ' ' || (c >= '\t' && c <= '\r'); }
static int is_digit(unsigned char c)  { return c >= '0' && c <= '9'; }
static int is_letter(unsigned char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c >= 128;
}
static int is_other(unsigned char c)  { return !is_space(c) && !is_digit(c) && !is_letter(c); }

/* Length of the next pre-token, following GPT-2's split pattern:
 *   's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+   */
static int next_piece(const char *text, int n) {
    static const char *suffix[] = { "'s", "'t", "'re", "'ve", "'m", "'ll", "'d" };
    const unsigned char *s = (const unsigned char *)text;
    for (size_t k = 0; k < sizeof(suffix) / sizeof(suffix[0]); k++) {
        int l = (int)strlen(suffix[k]);
        if (l <= n && memcmp(text, suffix[k], l) == 0) return l;
    }
    int i = (s[0] == ' ' && n > 1 && !is_space(s[1])) ? 1 : 0;
    if (!is_space(s[i])) {
        int (*same)(unsigned char) =
            is_letter(s[i]) ? is_letter : is_digit(s[i]) ? is_digit : is_other;
        while (i < n && same(s[i])) i++;
        return i;
    }
    /* whitespace run: leave the last one for the word that follows it */
    while (i < n && is_space(s[i])) i++;
    return (i < n && i > 1) ? i - 1 : i;
}

/* BPE-merge tokens[0..n) in place, lowest merge rank first. Returns the new length. */
static int bpe_merge(int *tokens, int n) {
    while (n > 1) {
        int best = num_merges, pos = -1;
        for (int i = 0; i < n - 1; i++) {
            for (int m = 0; m < best; m++) {
                if (merges[m].first == tokens[i] && merges[m].second == tokens[i + 1]) {
                    best = m;
                    pos = i;
                    break;
                }
            }
        }
        if (pos < 0) break;
        tokens[pos] = merges[best].replacement;
        memmove(tokens + pos + 1, tokens + pos + 2, (size_t)(n - pos - 2) * sizeof(int));
        n--;
    }
    return n;
}

void gpt2_encode(const char *text, int *ids, int *len) {
    int text_len = (int)strlen(text);
    int *tokens = malloc((size_t)(text_len + 1) * sizeof(int));
    int num_tokens = 0;
    for (int i = 0; i < text_len; ) {
        int l = next_piece(text + i, text_len - i);
        for (int k = 0; k < l; k++)
            tokens[num_tokens + k] = byte_to_id[(unsigned char)text[i + k]];
        num_tokens += bpe_merge(tokens + num_tokens, l);
        i += l;
    }

    memcpy(ids, tokens, (size_t)num_tokens * sizeof(int));
    *len = num_tokens;
    free(tokens);
}

char *gpt2_decode(const int *ids, int len) {
    int total_len = 0;
    for (int i = 0; i < len; i++) {
        total_len += decoder[ids[i]].len;
    }
    char *result = malloc(total_len + 1);
    int pos = 0;
    for (int i = 0; i < len; i++) {
        memcpy(result + pos, decoder[ids[i]].bytes, decoder[ids[i]].len);
        pos += decoder[ids[i]].len;
    }
    result[total_len] = '\0';
    return result;
}

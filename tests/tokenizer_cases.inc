/* Expected IDs from HuggingFace GPT2Tokenizer on checkpoint-emily-ft. */
    check_encode("Hello, world!", (const int[]){ 15496, 11, 995, 0 }, 4);
    check_encode("Emily Prime:", (const int[]){ 48640, 5537, 25 }, 3);
    check_encode("The capital of France is", (const int[]){ 464, 3139, 286, 4881, 318 }, 5);
    check_encode("don't we'll I'm", (const int[]){ 9099, 470, 356, 1183, 314, 1101 }, 6);
    check_encode("a\012\012b  c   d", (const int[]){ 64, 198, 198, 65, 220, 269, 220, 220, 288 }, 9);
    check_encode("x = 42; y[3] += 7.5", (const int[]){ 87, 796, 5433, 26, 331, 58, 18, 60, 15853, 767, 13, 20 }, 12);
    check_encode("  two leading, trailing  ", (const int[]){ 220, 734, 3756, 11, 25462, 220, 220 }, 7);
    check_encode("na\303\257ve caf\303\251", (const int[]){ 2616, 38776, 40304 }, 3);

/* MIT License. Original esp32-ai (c) 2026 Viacheslav Sierbov.
 * Kernels from msb-msb/esp32-ai (c) 2026 Mark Bartlett / InsiderLLM, branch int4-core:
 * llm_s3_dot96_s4 and llm_s3_dot128_s4 are their llm_head_dot96_s4 and llm_dot128_s4,
 * renamed. llm_s3_dot_s4 is new: the same arithmetic for any number of chunks.
 *
 * ESP32-S3 PIE int4 x int8 row dot products, used by llm_s3.h.
 *
 *   void llm_s3_dot96_s4 (const uint8_t *w, const int8_t *x, int32_t *out, uint32_t rows);
 *   void llm_s3_dot128_s4(const uint8_t *w, const int8_t *x, int32_t *out, uint32_t rows);
 *   void llm_s3_dot_s4   (const uint8_t *w, const int8_t *x, int32_t *out, uint32_t rows,
 *                         uint32_t chunks);
 *
 * out[r] = sum_j w[r][j] * x[j], exactly. A row is `chunks` 16-byte chunks (3 for dot96,
 * 4 for dot128) covering 32 columns each. In chunk c, byte k holds column 32c+k in its low
 * nibble and column 32c+16+k in its high nibble, both two's-complement int4. With M = 0xF0
 * in every byte:
 *   (w & M)         read as int8 = 16 * hi
 *   ((w << 4) & M)  read as int8 = 16 * lo   (32-bit lane shift; the mask drops the
 *                                             bits shifted in from the next byte)
 * so ACCX = 16 * dot exactly, and out[r] = ACCX >> 4. |16 * dot| <= 16*128*8*127 per
 * 128-column group, which fits the low 32 bits of the 40-bit ACCX.
 *
 * w and x must be 16-byte aligned: ee.vld.128 ignores the low four address bits. Rows
 * are whole chunks, so every row stays aligned. q0..q7, ACCX and SAR are scratch.
 */

/* dot96: x[0..95] stays in q0..q5 for every row, q6 = mask, q7 = work. Each chunk is
 * loaded twice; the second load hits the cache line the first one filled. */
.section .iram1,"ax"
.align 4
.global llm_s3_dot96_s4
.type llm_s3_dot96_s4,@function
llm_s3_dot96_s4:
    entry a1,16

    ee.vld.128.ip q0,a3,16
    ee.vld.128.ip q1,a3,16
    ee.vld.128.ip q2,a3,16
    ee.vld.128.ip q3,a3,16
    ee.vld.128.ip q4,a3,16
    ee.vld.128.ip q5,a3,16

    /* q6 = 0xF0 in all 16 bytes, built without a literal pool entry */
    movi a8,0xF0
    slli a9,a8,8
    or a8,a8,a9
    slli a9,a8,16
    or a8,a8,a9
    ee.movi.32.q q6,a8,0
    ee.movi.32.q q6,a8,1
    ee.movi.32.q q6,a8,2
    ee.movi.32.q q6,a8,3
    ssai 4                      /* ee.vsl.32 shifts left by SAR */

    loopnez a5,.Ldot96_rows_end
    ee.zero.accx
    /* chunk 0: columns 0..15 (lo) and 16..31 (hi) */
    ee.vld.128.ip q7,a2,0
    ee.andq q7,q7,q6
    ee.vmulas.s8.accx q1,q7
    ee.vld.128.ip q7,a2,16
    ee.vsl.32 q7,q7
    ee.andq q7,q7,q6
    ee.vmulas.s8.accx q0,q7
    /* chunk 1: 32..47 / 48..63 */
    ee.vld.128.ip q7,a2,0
    ee.andq q7,q7,q6
    ee.vmulas.s8.accx q3,q7
    ee.vld.128.ip q7,a2,16
    ee.vsl.32 q7,q7
    ee.andq q7,q7,q6
    ee.vmulas.s8.accx q2,q7
    /* chunk 2: 64..79 / 80..95 */
    ee.vld.128.ip q7,a2,0
    ee.andq q7,q7,q6
    ee.vmulas.s8.accx q5,q7
    ee.vld.128.ip q7,a2,16
    ee.vsl.32 q7,q7
    ee.andq q7,q7,q6
    ee.vmulas.s8.accx q4,q7
    rur.accx_0 a8
    srai a8,a8,4
    s32i a8,a4,0
    addi a4,a4,4
.Ldot96_rows_end:
    retw.n
.size llm_s3_dot96_s4,.-llm_s3_dot96_s4

/* dot128: x[0..95] in q0..q5. Chunk 3 needs x[96..127] and no register is free, so
 * chunk 2's two MACs use the .ld.ip form to load x[96..111] into q5 and x[112..127] into
 * q4 after reading them, and chunk 3's two MACs restore x[64..79] / x[80..95] the same
 * way for the next row. The extra loads are from x in SRAM. */
.section .iram1,"ax"
.align 4
.global llm_s3_dot128_s4
.type llm_s3_dot128_s4,@function
llm_s3_dot128_s4:
    entry a1,16
    ee.vld.128.ip q0,a3,16
    ee.vld.128.ip q1,a3,16
    ee.vld.128.ip q2,a3,16
    ee.vld.128.ip q3,a3,16
    ee.vld.128.ip q4,a3,16
    ee.vld.128.ip q5,a3,16      /* a3 now points at x[96] */
    addi a10,a3,-32             /* x[64] */

    movi a8,0xF0
    slli a9,a8,8
    or a8,a8,a9
    slli a9,a8,16
    or a8,a8,a9
    ee.movi.32.q q6,a8,0
    ee.movi.32.q q6,a8,1
    ee.movi.32.q q6,a8,2
    ee.movi.32.q q6,a8,3
    ssai 4

    loopnez a5,.Ldot128_rows_end
    ee.zero.accx
    mov a6,a10
    mov a7,a3
    /* chunk 0: 0..15 (lo) / 16..31 (hi) */
    ee.vld.128.ip q7,a2,0
    ee.andq q7,q7,q6
    ee.vmulas.s8.accx q1,q7
    ee.vld.128.ip q7,a2,16
    ee.vsl.32 q7,q7
    ee.andq q7,q7,q6
    ee.vmulas.s8.accx q0,q7
    /* chunk 1: 32..47 / 48..63 */
    ee.vld.128.ip q7,a2,0
    ee.andq q7,q7,q6
    ee.vmulas.s8.accx q3,q7
    ee.vld.128.ip q7,a2,16
    ee.vsl.32 q7,q7
    ee.andq q7,q7,q6
    ee.vmulas.s8.accx q2,q7
    /* chunk 2: 64..79 / 80..95; then q5 <- x[96..111], q4 <- x[112..127] */
    ee.vld.128.ip q7,a2,0
    ee.andq q7,q7,q6
    ee.vmulas.s8.accx.ld.ip q5,a7,16,q5,q7
    ee.vld.128.ip q7,a2,16
    ee.vsl.32 q7,q7
    ee.andq q7,q7,q6
    ee.vmulas.s8.accx.ld.ip q4,a7,16,q4,q7
    /* chunk 3: 96..111 (lo, q5) / 112..127 (hi, q4); then restore q4, q5 */
    ee.vld.128.ip q7,a2,0
    ee.andq q7,q7,q6
    ee.vmulas.s8.accx.ld.ip q4,a6,16,q4,q7
    ee.vld.128.ip q7,a2,16
    ee.vsl.32 q7,q7
    ee.andq q7,q7,q6
    ee.vmulas.s8.accx.ld.ip q5,a6,16,q5,q7
    rur.accx_0 a8
    srai a8,a8,4
    s32i a8,a4,0
    addi a4,a4,4
.Ldot128_rows_end:
    retw.n
.size llm_s3_dot128_s4,.-llm_s3_dot128_s4

/* Any number of chunks (at least 1): x is reloaded from SRAM for every chunk of every
 * row, q0/q1 = x lo/hi, q6 = mask, q7 = work. Rows are a plain branch loop around the
 * zero-overhead chunk loop, since loops cannot nest. */
.section .iram1,"ax"
.align 4
.global llm_s3_dot_s4
.type llm_s3_dot_s4,@function
llm_s3_dot_s4:
    entry a1,16
    beqz a5,.Ldot_done

    movi a8,0xF0
    slli a9,a8,8
    or a8,a8,a9
    slli a9,a8,16
    or a8,a8,a9
    ee.movi.32.q q6,a8,0
    ee.movi.32.q q6,a8,1
    ee.movi.32.q q6,a8,2
    ee.movi.32.q q6,a8,3
    ssai 4

.Ldot_row:
    ee.zero.accx
    mov a7,a3
    loopnez a6,.Ldot_chunks_end
    ee.vld.128.ip q0,a7,16      /* x[32c..32c+15] */
    ee.vld.128.ip q1,a7,16      /* x[32c+16..32c+31] */
    ee.vld.128.ip q7,a2,0
    ee.andq q7,q7,q6
    ee.vmulas.s8.accx q1,q7
    ee.vld.128.ip q7,a2,16
    ee.vsl.32 q7,q7
    ee.andq q7,q7,q6
    ee.vmulas.s8.accx q0,q7
.Ldot_chunks_end:
    rur.accx_0 a8
    srai a8,a8,4
    s32i a8,a4,0
    addi a4,a4,4
    addi a5,a5,-1
    bnez a5,.Ldot_row
.Ldot_done:
    retw.n
.size llm_s3_dot_s4,.-llm_s3_dot_s4

/* Attention-cache dot products for llm.h's LLM_KV_QUANT path (its LLM_DOT_S8V and
 * LLM_DOT_S16V), over whole 16-byte vectors, exact.
 *
 *   int32_t llm_s3_dot_s8v (const int8_t  *a, const int8_t  *b, uint32_t nvec);
 *   int64_t llm_s3_dot_s16v(const int16_t *a, const int16_t *b, uint32_t nvec);
 *
 * a and b 16-byte aligned. The s16 sum is read back from all 40 bits of ACCX and
 * sign-extended: exact while it fits, which llm_s3.h ensures by using it only for
 * nvec <= 64 (512 int16 pairs, |sum| < 2^39). */
.section .iram1,"ax"
.align 4
.global llm_s3_dot_s8v
.type llm_s3_dot_s8v,@function
llm_s3_dot_s8v:
    entry a1,16
    ee.zero.accx
    loopnez a4,.Ls8v_end
    ee.vld.128.ip q0,a2,16
    ee.vld.128.ip q1,a3,16
    ee.vmulas.s8.accx q0,q1
.Ls8v_end:
    rur.accx_0 a2
    retw.n
.size llm_s3_dot_s8v,.-llm_s3_dot_s8v

.section .iram1,"ax"
.align 4
.global llm_s3_dot_s16v
.type llm_s3_dot_s16v,@function
llm_s3_dot_s16v:
    entry a1,16
    ee.zero.accx
    loopnez a4,.Ls16v_end
    ee.vld.128.ip q0,a2,16
    ee.vld.128.ip q1,a3,16
    ee.vmulas.s16.accx q0,q1
.Ls16v_end:
    rur.accx_0 a2
    rur.accx_1 a3
    slli a3,a3,24               /* bits 32..39 -> sign-extended high word */
    srai a3,a3,24
    retw.n
.size llm_s3_dot_s16v,.-llm_s3_dot_s16v

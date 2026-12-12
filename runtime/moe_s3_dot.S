/* MIT License. esp32-ai (c) 2026.
 * ESP32-S3 PIE dot products for moe_s3.h, on moe.h's 4-bit, 3-bit and 2-bit layouts, one int32
 * per 32-column group (each group has its own scale, applied in C).
 *
 *   void moe_s3_dot4(const uint8_t *w, const int8_t *x, int32_t *out, uint32_t rows,
 *                    uint32_t chunks);
 *     out[r * chunks + c] = sum over the 32 columns of chunk c of w * x, exactly. A chunk is
 *     16 bytes, byte k holding column 32c + k (low nibble) and 32c + 16 + k (high nibble),
 *     two's-complement int4. With M = 0xF0 in every byte, (w & M) read as int8 is 16 * hi
 *     and ((w << 4) & M) is 16 * lo (a 32-bit lane shift; the mask drops the bits shifted
 *     in from the next byte), so ACCX = 16 * dot.
 *
 *   void moe_s3_dot3(const uint8_t *w, const int8_t *x, int32_t *out, uint32_t rows,
 *                    uint32_t blocks);
 *     out[r * 4 * blocks + g] = sum over the 32 columns of group g of d * x, exactly, for the
 *     3-bit codes d (-4..3). A block is 128 columns in 48 bytes, P0, P1, Q: column 16i + k
 *     has p (two's-complement 2-bit) in byte k of P0/P1 at bits 2(i % 4), and q in byte k
 *     of Q at bit i, d = 2p + q. Shifting P so p lands at bits 7..6 (mask 0xC0) and Q so q
 *     lands at bit 5 (mask 0x20), OR-ing, gives bytes that read as int8 are 64p + 32q =
 *     32d, so ACCX = 32 * dot. Bits shifted in from neighbouring bytes fall outside the
 *     masks for every shift used here (left by 0..6, right by 1..2).
 *
 *   void moe_s3_dot2(const uint8_t *w, const int8_t *x, int32_t *out, uint32_t rows,
 *                    uint32_t blocks);
 *     The same for the 2-bit codes p (-2..1): a block is 128 columns in 32 bytes, dot3's P0
 *     and P1 with no Q. Shifting p to bits 7..6 (mask 0xC0) gives bytes that read as int8
 *     are 64p, so ACCX = 64 * dot.
 *
 * w and x must be 16-byte aligned (ee.vld.128 ignores the low four address bits).
 * q0..q7, ACCX and SAR are scratch.
 */

.macro mask_q q, byte
    movi a8,\byte
    slli a9,a8,8
    or a8,a8,a9
    slli a9,a8,16
    or a8,a8,a9
    ee.movi.32.q \q,a8,0
    ee.movi.32.q \q,a8,1
    ee.movi.32.q \q,a8,2
    ee.movi.32.q \q,a8,3
.endm

.section .iram1,"ax"
.align 4
.global moe_s3_dot4
.type moe_s3_dot4,@function
moe_s3_dot4:
    entry a1,16
    beqz a5,.Ld4_done
    mask_q q6,0xF0
    ssai 4
.Ld4_row:
    mov a7,a3
    loopnez a6,.Ld4_chunks_end
    ee.zero.accx
    ee.vld.128.ip q0,a7,16      /* x[32c .. 32c + 15] */
    ee.vld.128.ip q1,a7,16      /* x[32c + 16 .. 32c + 31] */
    ee.vld.128.ip q7,a2,0
    ee.andq q7,q7,q6
    ee.vmulas.s8.accx q1,q7
    ee.vld.128.ip q7,a2,16
    ee.vsl.32 q7,q7
    ee.andq q7,q7,q6
    ee.vmulas.s8.accx q0,q7
    rur.accx_0 a8
    srai a8,a8,4
    s32i a8,a4,0
    addi a4,a4,4
.Ld4_chunks_end:
    addi a5,a5,-1
    bnez a5,.Ld4_row
.Ld4_done:
    retw.n
.size moe_s3_dot4,.-moe_s3_dot4

/* One 16-column step of dot3: p from \P shifted left by \ps, q from q2 shifted by \qs
 * (\dir: l or r; \qs 0: no shift), times the next 16 activations. */
.macro step3 P, ps, dir, qs
.if \ps
    ssai \ps
    ee.vsl.32 q3,\P
    ee.andq q3,q3,q6
.else
    ee.andq q3,\P,q6
.endif
.if \qs
    ssai \qs
.ifc \dir,l
    ee.vsl.32 q4,q2
.else
    ee.vsr.32 q4,q2
.endif
    ee.andq q4,q4,q7
.else
    ee.andq q4,q2,q7
.endif
    ee.orq q3,q3,q4
    ee.vld.128.ip q5,a7,16
    ee.vmulas.s8.accx q5,q3
.endm

.macro out3
    rur.accx_0 a8
    srai a8,a8,5
    s32i a8,a4,0
    addi a4,a4,4
.endm

.section .iram1,"ax"
.align 4
.global moe_s3_dot3
.type moe_s3_dot3,@function
moe_s3_dot3:
    entry a1,16
    beqz a5,.Ld3_done
    mask_q q6,0xC0
    mask_q q7,0x20
.Ld3_row:
    mov a7,a3
    loopnez a6,.Ld3_blocks_end
    ee.vld.128.ip q0,a2,16      /* P0 */
    ee.vld.128.ip q1,a2,16      /* P1 */
    ee.vld.128.ip q2,a2,16      /* Q */
    ee.zero.accx
    step3 q0,6,l,5              /* i = 0 */
    step3 q0,4,l,4              /* i = 1 */
    out3
    ee.zero.accx
    step3 q0,2,l,3              /* i = 2 */
    step3 q0,0,l,2              /* i = 3 */
    out3
    ee.zero.accx
    step3 q1,6,l,1              /* i = 4 */
    step3 q1,4,l,0              /* i = 5 */
    out3
    ee.zero.accx
    step3 q1,2,r,1              /* i = 6 */
    step3 q1,0,r,2              /* i = 7 */
    out3
.Ld3_blocks_end:
    addi a5,a5,-1
    bnez a5,.Ld3_row
.Ld3_done:
    retw.n
.size moe_s3_dot3,.-moe_s3_dot3

/* One 16-column step of dot2: p from \P shifted left by \ps, times the next 16 activations. */
.macro step2 P, ps
.if \ps
    ssai \ps
    ee.vsl.32 q3,\P
    ee.andq q3,q3,q6
.else
    ee.andq q3,\P,q6
.endif
    ee.vld.128.ip q5,a7,16
    ee.vmulas.s8.accx q5,q3
.endm

.macro out2
    rur.accx_0 a8
    srai a8,a8,6
    s32i a8,a4,0
    addi a4,a4,4
.endm

.section .iram1,"ax"
.align 4
.global moe_s3_dot2
.type moe_s3_dot2,@function
moe_s3_dot2:
    entry a1,16
    beqz a5,.Ld2_done
    mask_q q6,0xC0
.Ld2_row:
    mov a7,a3
    loopnez a6,.Ld2_blocks_end
    ee.vld.128.ip q0,a2,16      /* P0 */
    ee.vld.128.ip q1,a2,16      /* P1 */
    ee.zero.accx
    step2 q0,6                  /* i = 0 */
    step2 q0,4                  /* i = 1 */
    out2
    ee.zero.accx
    step2 q0,2                  /* i = 2 */
    step2 q0,0                  /* i = 3 */
    out2
    ee.zero.accx
    step2 q1,6                  /* i = 4 */
    step2 q1,4                  /* i = 5 */
    out2
    ee.zero.accx
    step2 q1,2                  /* i = 6 */
    step2 q1,0                  /* i = 7 */
    out2
.Ld2_blocks_end:
    addi a5,a5,-1
    bnez a5,.Ld2_row
.Ld2_done:
    retw.n
.size moe_s3_dot2,.-moe_s3_dot2

/*
 * InkFlow Native Fast Renderer Core (C11, zero external dependencies).
 *
 * Implements:
 *  - Procedural rag-paper & resolution-scaled notebook ruling shader
 *  - 64x64 tile dirty-rect incremental restorer (uint64_t bitmask)
 *  - Analytic tapered capsule SDF stroke rasterizer with max-coverage union (zero joint beads)
 *  - Multiply-blended organic chisel highlighter scanline rasterizer
 *  - Span-accelerated premultiplied BGRA sprite blitter for pre-baked nibs
 */

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32) || defined(__CYGWIN__)
#  define INKFLOW_API __declspec(dllexport)
#else
#  define INKFLOW_API __attribute__((visibility("default")))
#endif

#ifndef M_PI
#  define M_PI 3.14159265358979323846
#endif

#define TILE_SHIFT 6
#define TILE_SIZE  64

static inline float clampf(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static inline int32_t clampi(int32_t v, int32_t lo, int32_t hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static inline uint8_t clamp_u8(float v) {
    if (v <= 0.0f) return 0u;
    if (v >= 255.0f) return 255u;
    return (uint8_t)(v + 0.5f);
}

static inline float hash_noise(float i, int32_t seed) {
    double x = sin((double)i * 12.9898 + (double)seed * 78.233) * 43758.5453;
    return (float)((x - floor(x)) * 2.0 - 1.0);
}

static inline void mark_dirty_rect(
    uint64_t *dirty_bits,
    int32_t num_words,
    int32_t W,
    int32_t H,
    int32_t x0,
    int32_t y0,
    int32_t x1,
    int32_t y1
) {
    if (!dirty_bits || num_words <= 0 || W <= 0 || H <= 0) return;
    if (x1 <= 0 || y1 <= 0 || x0 >= W || y0 >= H) return;
    x0 = clampi(x0, 0, W - 1);
    y0 = clampi(y0, 0, H - 1);
    x1 = clampi(x1 - 1, 0, W - 1);
    y1 = clampi(y1 - 1, 0, H - 1);

    int32_t tiles_x = (W + TILE_SIZE - 1) >> TILE_SHIFT;
    int32_t tx0 = x0 >> TILE_SHIFT;
    int32_t tx1 = x1 >> TILE_SHIFT;
    int32_t ty0 = y0 >> TILE_SHIFT;
    int32_t ty1 = y1 >> TILE_SHIFT;

    for (int32_t ty = ty0; ty <= ty1; ++ty) {
        int32_t row_base = ty * tiles_x;
        for (int32_t tx = tx0; tx <= tx1; ++tx) {
            int32_t tid = row_base + tx;
            int32_t word = tid >> 6;
            if (word >= 0 && word < num_words) {
                dirty_bits[word] |= ((uint64_t)1u << (uint32_t)(tid & 63));
            }
        }
    }
}

/* SplitMix64 fast deterministic PRNG for rag-paper Gaussian grain */
static inline uint64_t splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline float prng_normal(uint64_t *state) {
    /* Fast Bates/CLT approximation (sum of 4 uniforms - 2) scaled to sigma=1.0 */
    uint64_t r = splitmix64(state);
    float u0 = (float)(r & 0xFFFFu) * (1.0f / 65536.0f);
    float u1 = (float)((r >> 16) & 0xFFFFu) * (1.0f / 65536.0f);
    float u2 = (float)((r >> 32) & 0xFFFFu) * (1.0f / 65536.0f);
    float u3 = (float)((r >> 48) & 0xFFFFu) * (1.0f / 65536.0f);
    return (u0 + u1 + u2 + u3 - 2.0f) * 1.7320508f;
}

static inline void blend_pixel_over(
    uint8_t *px,
    uint8_t sb,
    uint8_t sg,
    uint8_t sr,
    uint32_t a
) {
    if (a == 0u) return;
    if (a >= 255u) {
        px[0] = sb;
        px[1] = sg;
        px[2] = sr;
        px[3] = 255u;
        return;
    }
    uint32_t inv_a = 255u - a;
    px[0] = (uint8_t)((px[0] * inv_a + sb * a + 127u) / 255u);
    px[1] = (uint8_t)((px[1] * inv_a + sg * a + 127u) / 255u);
    px[2] = (uint8_t)((px[2] * inv_a + sr * a + 127u) / 255u);
    px[3] = 255u;
}

/* ============================================================================
 * 1. PROCEDURAL RAG-PAPER & SCALED NOTEBOOK RULING SHADER
 * ========================================================================== */
INKFLOW_API void inkflow_create_paper(
    uint8_t *bgra,
    int32_t W,
    int32_t H,
    int32_t ruled,
    uint64_t seed,
    int32_t margin_x,
    int32_t rule_spacing,
    int32_t top_margin
) {
    if (!bgra || W <= 0 || H <= 0) return;
    uint64_t rng = seed ? seed : 42ULL;
    float inv_hw = 2.0f / (float)(W > 1 ? W : 1);
    float inv_hh = 2.0f / (float)(H > 1 ? H : 1);

    for (int32_t y = 0; y < H; ++y) {
        float ny = (float)y * inv_hh - 1.0f;
        float ny2 = ny * ny;
        uint8_t *row = bgra + (size_t)y * (size_t)W * 4u;
        for (int32_t x = 0; x < W; ++x) {
            float nx = (float)x * inv_hw - 1.0f;
            float r2 = nx * nx + ny2;
            if (r2 > 2.0f) r2 = 2.0f;
            float vig = 1.0f - 0.055f * r2;
            float g = prng_normal(&rng) * 2.2f;
            uint8_t *px = row + (size_t)x * 4u;
            px[0] = clamp_u8((232.0f + g) * vig);
            px[1] = clamp_u8((241.0f + g) * vig);
            px[2] = clamp_u8((244.0f + g) * vig);
            px[3] = 255u;
        }
    }

    if (!ruled) return;

    float scale = (float)H / 1080.0f;
    int32_t mx = (margin_x >= 0) ? margin_x : (int32_t)(92.0f * scale + 0.5f);
    if (mx < 24 && margin_x < 0) mx = 24;
    int32_t step = (rule_spacing > 0) ? rule_spacing : (int32_t)(52.0f * scale + 0.5f);
    if (step < 18 && rule_spacing <= 0) step = 18;
    int32_t y0 = (top_margin >= 0) ? top_margin : (int32_t)(138.0f * scale + 0.5f);
    if (y0 < 24 && top_margin < 0) y0 = 24;
    int32_t bot_pad = (int32_t)(30.0f * scale + 0.5f);
    if (bot_pad < 10) bot_pad = 10;
    int32_t m_gap = (int32_t)(6.0f * scale + 0.5f);
    if (m_gap < 3) m_gap = 3;

    /* Blue horizontal notebook rules: rgba(0.35, 0.45, 0.62, 0.075) -> BGR(158, 115, 89), a=19 */
    for (int32_t ry = y0; ry < H - bot_pad; ry += step) {
        if (ry < 0 || ry >= H) continue;
        uint8_t *row = bgra + (size_t)ry * (size_t)W * 4u;
        for (int32_t x = 0; x < W; ++x) {
            blend_pixel_over(row + (size_t)x * 4u, 158u, 115u, 89u, 19u);
        }
    }

    /* Double crimson left margin lines: rgba(0.80, 0.26, 0.26, 0.14 / 0.09) -> BGR(66, 66, 204) */
    for (int32_t y = 0; y < H; ++y) {
        uint8_t *row = bgra + (size_t)y * (size_t)W * 4u;
        if (mx >= 0 && mx < W) {
            blend_pixel_over(row + (size_t)mx * 4u, 66u, 66u, 204u, 36u);
            if (mx + 1 < W) blend_pixel_over(row + (size_t)(mx + 1) * 4u, 66u, 66u, 204u, 18u);
        }
        int32_t mx2 = mx + m_gap;
        if (mx2 >= 0 && mx2 < W) {
            blend_pixel_over(row + (size_t)mx2 * 4u, 66u, 66u, 204u, 23u);
            if (mx2 + 1 < W) blend_pixel_over(row + (size_t)(mx2 + 1) * 4u, 66u, 66u, 204u, 11u);
        }
    }
}

/* ============================================================================
 * 2. 64x64 TILE DIRTY-RECT RESTORER (O(dirty_tiles) INSTEAD OF O(W*H))
 * ========================================================================== */
INKFLOW_API int32_t inkflow_tile_restore(
    uint8_t *dst_bgra,
    const uint8_t *src_bgra,
    int32_t W,
    int32_t H,
    uint64_t *dirty_bits,
    int32_t num_words
) {
    if (!dst_bgra || !src_bgra || !dirty_bits || W <= 0 || H <= 0 || num_words <= 0) return 0;
    int32_t tiles_x = (W + TILE_SIZE - 1) >> TILE_SHIFT;
    int32_t tiles_y = (H + TILE_SIZE - 1) >> TILE_SHIFT;
    int32_t max_tiles = tiles_x * tiles_y;
    int32_t restored = 0;
    size_t stride = (size_t)W * 4u;

    for (int32_t w = 0; w < num_words; ++w) {
        uint64_t bits = dirty_bits[w];
        if (!bits) continue;
        dirty_bits[w] = 0ULL;
        while (bits) {
#if defined(__GNUC__) || defined(__clang__)
            int32_t b = __builtin_ctzll(bits);
#else
            int32_t b = 0;
            while (((bits >> b) & 1ULL) == 0ULL) ++b;
#endif
            bits &= (bits - 1ULL);
            int32_t tid = (w << 6) + b;
            if (tid >= max_tiles) continue;
            int32_t ty = tid / tiles_x;
            int32_t tx = tid - ty * tiles_x;
            int32_t x0 = tx << TILE_SHIFT;
            int32_t y0 = ty << TILE_SHIFT;
            int32_t tw = (x0 + TILE_SIZE <= W) ? TILE_SIZE : (W - x0);
            int32_t th = (y0 + TILE_SIZE <= H) ? TILE_SIZE : (H - y0);
            size_t row_bytes = (size_t)tw * 4u;
            size_t col_off = (size_t)x0 * 4u;
            for (int32_t row = 0; row < th; ++row) {
                size_t off = (size_t)(y0 + row) * stride + col_off;
                memcpy(dst_bgra + off, src_bgra + off, row_bytes);
            }
            ++restored;
        }
    }
    return restored;
}

/* ============================================================================
 * 3. ANALYTIC TAPERED CAPSULE SDF RASTERIZER WITH MAX-COVERAGE UNION
 * ========================================================================== */
static void raster_capsule_to_cov(
    uint8_t *cov_buf,
    int32_t bx0,
    int32_t by0,
    int32_t bw,
    int32_t bh,
    float x0,
    float y0,
    float r0,
    float x1,
    float y1,
    float r1
) {
    float max_r = (r0 > r1) ? r0 : r1;
    float pad = max_r + 1.5f;
    float min_fx = (x0 < x1 ? x0 : x1) - pad;
    float max_fx = (x0 > x1 ? x0 : x1) + pad;
    float min_fy = (y0 < y1 ? y0 : y1) - pad;
    float max_fy = (y0 > y1 ? y0 : y1) + pad;

    int32_t sx0 = clampi((int32_t)floorf(min_fx) - bx0, 0, bw);
    int32_t sx1 = clampi((int32_t)ceilf(max_fx) - bx0, 0, bw);
    int32_t sy0 = clampi((int32_t)floorf(min_fy) - by0, 0, bh);
    int32_t sy1 = clampi((int32_t)ceilf(max_fy) - by0, 0, bh);
    if (sx0 >= sx1 || sy0 >= sy1) return;

    float vx = x1 - x0;
    float vy = y1 - y0;
    float len2 = vx * vx + vy * vy;
    float inv_len2 = (len2 > 1e-8f) ? (1.0f / len2) : 0.0f;
    float dr = r1 - r0;

    for (int32_t ly = sy0; ly < sy1; ++ly) {
        float py = (float)(by0 + ly) + 0.5f;
        float dy0 = py - y0;
        uint8_t *crow = cov_buf + (size_t)ly * (size_t)bw;
        for (int32_t lx = sx0; lx < sx1; ++lx) {
            float px = (float)(bx0 + lx) + 0.5f;
            float dx0 = px - x0;
            float t = (dx0 * vx + dy0 * vy) * inv_len2;
            if (t < 0.0f) t = 0.0f;
            else if (t > 1.0f) t = 1.0f;

            float ddx = dx0 - t * vx;
            float ddy = dy0 - t * vy;
            float dist2 = ddx * ddx + ddy * ddy;
            float rad = r0 + t * dr;
            float outer = rad + 0.65f;
            if (dist2 >= outer * outer) continue;

            float cov;
            float inner = rad - 0.55f;
            if (inner > 0.0f && dist2 <= inner * inner) {
                cov = 1.0f;
            } else {
                float dist = sqrtf(dist2);
                cov = clampf(0.55f + rad - dist, 0.0f, 1.0f);
            }
            uint8_t c8 = (uint8_t)(cov * 255.0f + 0.5f);
            if (c8 > crow[lx]) {
                crow[lx] = c8;
            }
        }
    }
}

INKFLOW_API void inkflow_draw_strokes(
    uint8_t *bgra,
    int32_t W,
    int32_t H,
    const float *pts_x,
    const float *pts_y,
    const float *pts_r,
    const float *prefix_len,
    const uint32_t *stroke_off,
    const uint32_t *stroke_rgba,
    const float *stroke_len,
    int32_t num_strokes,
    float progress,
    float offset_y,
    uint64_t *dirty_bits,
    int32_t num_words,
    float *out_tip_x,
    float *out_tip_y,
    uint32_t *out_tip_rgba,
    int32_t *out_has_tip
) {
    if (out_has_tip) *out_has_tip = 0;
    if (!bgra || !pts_x || !pts_y || !pts_r || !prefix_len || !stroke_off || !stroke_rgba || !stroke_len) return;
    if (W <= 0 || H <= 0 || num_strokes <= 0 || progress <= 0.0f) return;

    float total_len = 0.0f;
    for (int32_t s = 0; s < num_strokes; ++s) {
        total_len += (stroke_len[s] > 1.0f) ? stroke_len[s] : 1.0f;
    }
    float p_clamped = clampf(progress, 0.0f, 1.0f);
    float target_len = p_clamped * total_len;
    float acc = 0.0f;

    for (int32_t s = 0; s < num_strokes; ++s) {
        if (acc >= target_len) break;
        float slen = (stroke_len[s] > 1.0f) ? stroke_len[s] : 1.0f;
        uint32_t i0 = stroke_off[s];
        uint32_t i1 = stroke_off[s + 1];
        if (i1 < i0 + 2u) {
            acc += slen;
            continue;
        }

        int32_t is_partial = (acc + slen > target_len) ? 1 : 0;
        float draw_limit = is_partial ? (target_len - acc) : slen;

        /* Compute tight bounding box for this stroke */
        float min_x = 1e9f, min_y = 1e9f, max_x = -1e9f, max_y = -1e9f, max_r = 1.0f;
        for (uint32_t i = i0; i < i1; ++i) {
            float px = pts_x[i];
            float py = pts_y[i] - offset_y;
            float pr = pts_r[i];
            if (px < min_x) min_x = px;
            if (px > max_x) max_x = px;
            if (py < min_y) min_y = py;
            if (py > max_y) max_y = py;
            if (pr > max_r) max_r = pr;
            if (is_partial && prefix_len[i] >= draw_limit && i > i0) break;
        }

        float pad = max_r + 2.5f;
        int32_t bx0 = clampi((int32_t)floorf(min_x - pad), 0, W);
        int32_t by0 = clampi((int32_t)floorf(min_y - pad), 0, H);
        int32_t bx1 = clampi((int32_t)ceilf(max_x + pad), 0, W);
        int32_t by1 = clampi((int32_t)ceilf(max_y + pad), 0, H);
        int32_t bw = bx1 - bx0;
        int32_t bh = by1 - by0;

        float tip_x = pts_x[i0];
        float tip_y = pts_y[i0] - offset_y;

        if (bw > 0 && bh > 0) {
            if ((size_t)bw > SIZE_MAX / (size_t)bh) return;
            size_t area = (size_t)bw * (size_t)bh;
            uint8_t stack_cov[16384];
            uint8_t *cov_buf = stack_cov;
            if (area <= sizeof(stack_cov)) {
                memset(cov_buf, 0, area);
            } else {
                cov_buf = (uint8_t *)calloc(area, 1u);
                if (!cov_buf) return;
            }

            for (uint32_t i = i0; i + 1u < i1; ++i) {
                float cur = prefix_len[i];
                float nxt = prefix_len[i + 1u];
                float seg = nxt - cur;
                if (seg < 1e-5f) continue;

                float x0 = pts_x[i];
                float y0 = pts_y[i] - offset_y;
                float r0 = pts_r[i];
                float x1 = pts_x[i + 1u];
                float y1 = pts_y[i + 1u] - offset_y;
                float r1 = pts_r[i + 1u];

                int32_t done = (nxt > draw_limit) ? 1 : 0;
                if (done) {
                    float frac = clampf((draw_limit - cur) / seg, 0.0f, 1.0f);
                    x1 = x0 + (x1 - x0) * frac;
                    y1 = y0 + (y1 - y0) * frac;
                    r1 = r0 + (r1 - r0) * frac;
                }
                tip_x = x1;
                tip_y = y1;

                raster_capsule_to_cov(cov_buf, bx0, by0, bw, bh, x0, y0, r0, x1, y1, r1);
                if (done) break;
            }

            /* Single-pass alpha composite onto BGRA8 (zero joint overlap dots!) */
            uint32_t rgba = stroke_rgba[s];
            uint8_t sr = (uint8_t)(rgba & 0xFFu);
            uint8_t sg = (uint8_t)((rgba >> 8) & 0xFFu);
            uint8_t sb = (uint8_t)((rgba >> 16) & 0xFFu);
            uint32_t sa = (rgba >> 24) & 0xFFu;
            if (sa == 0u) sa = 242u; /* 0.95 default */

            size_t stride = (size_t)W * 4u;
            for (int32_t ly = 0; ly < bh; ++ly) {
                const uint8_t *crow = cov_buf + (size_t)ly * (size_t)bw;
                uint8_t *drow = bgra + (size_t)(by0 + ly) * stride + (size_t)bx0 * 4u;
                for (int32_t lx = 0; lx < bw; ++lx) {
                    uint32_t c = crow[lx];
                    if (c == 0u) continue;
                    uint32_t a = (c * sa + 127u) / 255u;
                    blend_pixel_over(drow + (size_t)lx * 4u, sb, sg, sr, a);
                }
            }
            if (cov_buf != stack_cov) free(cov_buf);
            mark_dirty_rect(dirty_bits, num_words, W, H, bx0, by0, bx1, by1);
        }

        if (is_partial) {
            if (out_tip_x) *out_tip_x = tip_x;
            if (out_tip_y) *out_tip_y = tip_y;
            if (out_tip_rgba) *out_tip_rgba = stroke_rgba[s];
            if (out_has_tip) *out_has_tip = 1;
            break;
        }
        acc += slen;
    }
}

/* ============================================================================
 * 4. MULTIPLY-BLENDED ORGANIC CHISEL HIGHLIGHTER
 * ========================================================================== */
INKFLOW_API void inkflow_draw_highlighter(
    uint8_t *bgra,
    int32_t W,
    int32_t H,
    float x0,
    float y_mid,
    float width,
    float height,
    float progress,
    uint8_t sr,
    uint8_t sg,
    uint8_t sb,
    int32_t seed,
    float offset_y,
    uint64_t *dirty_bits,
    int32_t num_words,
    float *out_tip_x,
    float *out_tip_y,
    int32_t *out_has_tip
) {
    if (out_has_tip) *out_has_tip = 0;
    if (!bgra || W <= 0 || H <= 0) return;
    float p = clampf(progress, 0.0f, 1.0f);
    if (p <= 0.001f || width <= 0.0f || height <= 0.0f) return;

    float ym = y_mid - offset_y;
    float cur_w = width * p;
    int32_t steps = (int32_t)(cur_w / 14.0f);
    if (steps < 4) steps = 4;

    float half_h = height * 0.5f;
    float slant_dx = height * 0.22f;

    int32_t ix0 = clampi((int32_t)floorf(x0 - slant_dx - 2.0f), 0, W);
    int32_t ix1 = clampi((int32_t)ceilf(x0 + cur_w + 2.0f), 0, W);
    int32_t iy0 = clampi((int32_t)floorf(ym - half_h - 5.0f), 0, H);
    int32_t iy1 = clampi((int32_t)ceilf(ym + half_h + 5.0f), 0, H);
    if (ix0 >= ix1 || iy0 >= iy1) return;

    size_t stride = (size_t)W * 4u;
    const uint32_t base_a = 173u; /* 0.68 * 255 */

    for (int32_t px = ix0; px < ix1; ++px) {
        float fx = (float)px + 0.5f;
        float rel_x = fx - x0;
        if (rel_x < -0.5f || rel_x > cur_w + 0.5f) continue;

        float frac = clampf(rel_x / (cur_w > 1e-4f ? cur_w : 1.0f), 0.0f, 1.0f);
        float f_step = frac * (float)steps;
        int32_t s0 = (int32_t)floorf(f_step);
        int32_t s1 = (s0 < steps) ? (s0 + 1) : steps;
        float u = f_step - (float)s0;

        float wt0 = hash_noise((float)s0 * 1.7f, seed) * 2.0f + sinf(((float)s0 / (float)steps) * (float)M_PI * 2.5f + (float)seed) * 1.1f;
        float wt1 = hash_noise((float)s1 * 1.7f, seed) * 2.0f + sinf(((float)s1 / (float)steps) * (float)M_PI * 2.5f + (float)seed) * 1.1f;
        float wb0 = hash_noise((float)s0 * 2.3f, seed + 9) * 2.0f - sinf(((float)s0 / (float)steps) * (float)M_PI * 2.1f + (float)seed) * 1.1f;
        float wb1 = hash_noise((float)s1 * 2.3f, seed + 9) * 2.0f - sinf(((float)s1 / (float)steps) * (float)M_PI * 2.1f + (float)seed) * 1.1f;

        float top_y = ym - half_h + wt0 + (wt1 - wt0) * u;
        float bot_y = ym + half_h + wb0 + (wb1 - wb0) * u;

        float cov_x = 1.0f;
        if (rel_x < 0.5f) cov_x = clampf(rel_x + 0.5f, 0.0f, 1.0f);

        for (int32_t py = iy0; py < iy1; ++py) {
            float fy = (float)py + 0.5f;
            /* Angled chisel right edge */
            float edge_t = clampf((fy - top_y) / (height > 1.0f ? height : 1.0f), 0.0f, 1.0f);
            float right_x = x0 + cur_w - slant_dx * edge_t;
            if (fx > right_x + 0.5f) continue;
            float cov_rx = clampf(right_x + 0.5f - fx, 0.0f, 1.0f);

            float cov_y = clampf(fy - top_y + 0.5f, 0.0f, 1.0f) * clampf(bot_y - fy + 0.5f, 0.0f, 1.0f);
            float cov = cov_x * cov_rx * cov_y;
            if (cov <= 0.005f) continue;

            uint32_t a = (uint32_t)((float)base_a * cov + 0.5f);
            if (a == 0u) continue;
            uint32_t inv_a = 255u - a;
            uint8_t *dst = bgra + (size_t)py * stride + (size_t)px * 4u;

            uint32_t mb = (dst[0] * (uint32_t)sb + 127u) / 255u;
            uint32_t mg = (dst[1] * (uint32_t)sg + 127u) / 255u;
            uint32_t mr = (dst[2] * (uint32_t)sr + 127u) / 255u;
            dst[0] = (uint8_t)((dst[0] * inv_a + mb * a + 127u) / 255u);
            dst[1] = (uint8_t)((dst[1] * inv_a + mg * a + 127u) / 255u);
            dst[2] = (uint8_t)((dst[2] * inv_a + mr * a + 127u) / 255u);
        }
    }

    mark_dirty_rect(dirty_bits, num_words, W, H, ix0, iy0, ix1, iy1);

    if (p < 0.999f) {
        if (out_tip_x) *out_tip_x = x0 + cur_w;
        if (out_tip_y) *out_tip_y = ym;
        if (out_has_tip) *out_has_tip = 1;
    }
}

/* ============================================================================
 * 5. SPAN-ACCELERATED PREMULTIPLIED BGRA SPRITE BLITTER (PRE-BAKED NIBS)
 * ========================================================================== */
INKFLOW_API void inkflow_blit_sprite(
    uint8_t *dst_bgra,
    int32_t W,
    int32_t H,
    const uint8_t *sprite_bgra,
    int32_t sw,
    int32_t sh,
    const int32_t *row_x0,
    const int32_t *row_x1,
    int32_t dst_x,
    int32_t dst_y,
    uint64_t *dirty_bits,
    int32_t num_words
) {
    if (!dst_bgra || !sprite_bgra || !row_x0 || !row_x1) return;
    if (W <= 0 || H <= 0 || sw <= 0 || sh <= 0) return;

    int64_t W64 = (int64_t)W;
    int64_t H64 = (int64_t)H;
    int64_t sw64 = (int64_t)sw;
    int64_t sh64 = (int64_t)sh;
    int64_t dst_x64 = (int64_t)dst_x;
    int64_t dst_y64 = (int64_t)dst_y;

    if (dst_x64 >= W64 || dst_y64 >= H64 || dst_x64 + sw64 <= 0 || dst_y64 + sh64 <= 0) {
        return;
    }

    int64_t y_start = (dst_y64 < 0) ? -dst_y64 : 0;
    int64_t y_end = (dst_y64 + sh64 > H64) ? (H64 - dst_y64) : sh64;
    if (y_start >= y_end) return;

    int64_t min_dx = W64, min_dy = H64, max_dx = 0, max_dy = 0;
    size_t dst_stride = (size_t)W64 * 4u;
    size_t src_stride = (size_t)sw64 * 4u;

    for (int64_t sy = y_start; sy < y_end; ++sy) {
        int64_t sx0 = (int64_t)clampi(row_x0[sy], 0, sw);
        int64_t sx1 = (int64_t)clampi(row_x1[sy], 0, sw);
        if (sx0 >= sx1) continue;
        if (dst_x64 + sx0 < 0) sx0 = -dst_x64;
        if (dst_x64 + sx1 > W64) sx1 = W64 - dst_x64;
        if (sx0 >= sx1) continue;

        int64_t dy = dst_y64 + sy;
        int64_t dx0 = dst_x64 + sx0;
        int64_t dx1 = dst_x64 + sx1;
        if (dy < min_dy) min_dy = dy;
        if (dy + 1 > max_dy) max_dy = dy + 1;
        if (dx0 < min_dx) min_dx = dx0;
        if (dx1 > max_dx) max_dx = dx1;

        const uint8_t *srow = sprite_bgra + (size_t)sy * src_stride;
        uint8_t *drow = dst_bgra + (size_t)dy * dst_stride;

        for (int64_t sx = sx0; sx < sx1; ++sx) {
            const uint8_t *sp = srow + (size_t)sx * 4u;
            uint32_t sa = sp[3];
            if (sa == 0u) continue;
            int64_t dx = dst_x64 + sx;
            uint8_t *dp = drow + (size_t)dx * 4u;
            if (sa == 255u) {
                dp[0] = sp[0];
                dp[1] = sp[1];
                dp[2] = sp[2];
                dp[3] = 255u;
            } else {
                uint32_t inv_a = 255u - sa;
                uint32_t b = sp[0] + (dp[0] * inv_a + 127u) / 255u;
                uint32_t g = sp[1] + (dp[1] * inv_a + 127u) / 255u;
                uint32_t r = sp[2] + (dp[2] * inv_a + 127u) / 255u;
                dp[0] = (uint8_t)(b > 255u ? 255u : b);
                dp[1] = (uint8_t)(g > 255u ? 255u : g);
                dp[2] = (uint8_t)(r > 255u ? 255u : r);
                dp[3] = 255u;
            }
        }
    }

    if (min_dx < max_dx && min_dy < max_dy) {
        mark_dirty_rect(
            dirty_bits, num_words, W, H,
            (int32_t)min_dx, (int32_t)min_dy,
            (int32_t)max_dx, (int32_t)max_dy
        );
    }
}

/* ============================================================================
 * 6. MULTIPLY-BLENDED BGR/BGRA OVERLAY BLITTER (FOR TRACED WATERCOLOR ART)
 * ========================================================================== */
INKFLOW_API void inkflow_multiply_blit(
    uint8_t *dst_bgra,
    int32_t W,
    int32_t H,
    const uint8_t *src_bgr,
    int32_t sw,
    int32_t sh,
    int32_t dst_x,
    int32_t dst_y,
    uint64_t *dirty_bits,
    int32_t num_words
) {
    if (!dst_bgra || !src_bgr || W <= 0 || H <= 0 || sw <= 0 || sh <= 0) return;

    int64_t W64 = (int64_t)W;
    int64_t H64 = (int64_t)H;
    int64_t sw64 = (int64_t)sw;
    int64_t sh64 = (int64_t)sh;
    int64_t dst_x64 = (int64_t)dst_x;
    int64_t dst_y64 = (int64_t)dst_y;

    if (dst_x64 >= W64 || dst_y64 >= H64 || dst_x64 + sw64 <= 0 || dst_y64 + sh64 <= 0) {
        return;
    }

    int64_t x_start = (dst_x64 < 0) ? -dst_x64 : 0;
    int64_t y_start = (dst_y64 < 0) ? -dst_y64 : 0;
    int64_t x_end = (dst_x64 + sw64 > W64) ? (W64 - dst_x64) : sw64;
    int64_t y_end = (dst_y64 + sh64 > H64) ? (H64 - dst_y64) : sh64;
    if (x_start >= x_end || y_start >= y_end) return;

    size_t dst_stride = (size_t)W64 * 4u;
    size_t src_stride = (size_t)sw64 * 3u;

    for (int64_t sy = y_start; sy < y_end; ++sy) {
        int64_t dy = dst_y64 + sy;
        const uint8_t *srow = src_bgr + (size_t)sy * src_stride;
        uint8_t *drow = dst_bgra + (size_t)dy * dst_stride;
        for (int64_t sx = x_start; sx < x_end; ++sx) {
            const uint8_t *sp = srow + (size_t)sx * 3u;
            if (sp[0] == 255u && sp[1] == 255u && sp[2] == 255u) continue;
            int64_t dx = dst_x64 + sx;
            uint8_t *dp = drow + (size_t)dx * 4u;
            dp[0] = (uint8_t)((dp[0] * (uint32_t)sp[0] + 127u) / 255u);
            dp[1] = (uint8_t)((dp[1] * (uint32_t)sp[1] + 127u) / 255u);
            dp[2] = (uint8_t)((dp[2] * (uint32_t)sp[2] + 127u) / 255u);
        }
    }

    mark_dirty_rect(
        dirty_bits, num_words, W, H,
        (int32_t)(dst_x64 + x_start), (int32_t)(dst_y64 + y_start),
        (int32_t)(dst_x64 + x_end), (int32_t)(dst_y64 + y_end)
    );
}


/* ============================================================================
 * 7. SCANLINE ANTI-ALIASED POLYGON MASK FILLER (INKFLOW 2.5D PAPER3D KERNEL)
 *    mode 0 = MODE_PAPER_COPY (copies true rag-paper grain from paper_origin)
 *    mode 1 = MODE_MULTIPLY   (cast shadows, watercolor washes, aperture shade)
 *    mode 2 = MODE_ALPHA_OVER (solid ink wedges, translucent vellum, highlights)
 * ========================================================================== */
static void sort_floats(float *arr, int32_t n) {
    for (int32_t i = 1; i < n; ++i) {
        float key = arr[i];
        int32_t j = i - 1;
        while (j >= 0 && arr[j] > key) {
            arr[j + 1] = arr[j];
            --j;
        }
        arr[j + 1] = key;
    }
}

INKFLOW_API void inkflow_fill_polygon_mask(
    uint8_t *dst_bgra,
    const uint8_t *paper_origin,
    int32_t W,
    int32_t H,
    const float *poly_x,
    const float *poly_y,
    int32_t n_verts,
    uint32_t mode,
    uint32_t rgba,
    float progress,
    uint64_t *dirty_bits,
    int32_t num_words
) {
    if (!dst_bgra || !poly_x || !poly_y || W <= 0 || H <= 0 || n_verts < 3) return;
    if (mode == 0u && !paper_origin) return;
    float p = clampf(progress, 0.0f, 1.0f);
    if (p <= 0.001f) return;

    float min_fx = 1e9f, min_fy = 1e9f, max_fx = -1e9f, max_fy = -1e9f;
    for (int32_t i = 0; i < n_verts; ++i) {
        float x = poly_x[i];
        float y = poly_y[i];
        if (x < min_fx) min_fx = x;
        if (x > max_fx) max_fx = x;
        if (y < min_fy) min_fy = y;
        if (y > max_fy) max_fy = y;
    }

    int32_t bx0 = clampi((int32_t)floorf(min_fx), 0, W);
    int32_t bx1 = clampi((int32_t)ceilf(max_fx), 0, W);
    int32_t by0 = clampi((int32_t)floorf(min_fy), 0, H);
    int32_t by1 = clampi((int32_t)ceilf(max_fy), 0, H);
    if (bx0 >= bx1 || by0 >= by1) return;

    uint8_t sr = (uint8_t)(rgba & 0xFFu);
    uint8_t sg = (uint8_t)((rgba >> 8) & 0xFFu);
    uint8_t sb = (uint8_t)((rgba >> 16) & 0xFFu);
    uint32_t base_a = (rgba >> 24) & 0xFFu;
    if (mode == 0u && base_a == 0u) base_a = 255u;
    uint32_t eff_a = (uint32_t)((float)base_a * p + 0.5f);
    if (eff_a == 0u) return;

    int32_t max_nodes = n_verts + 4;
    float stack_nodes[256];
    float *nodes = stack_nodes;
    if (max_nodes > 256) {
        nodes = (float *)malloc((size_t)max_nodes * sizeof(float));
        if (!nodes) return;
    }

    /* 4x vertical supersampling per scanline for clean anti-aliased polygon edges */
    size_t stride = (size_t)W * 4u;
    int32_t bw = bx1 - bx0;
    uint8_t stack_cov[4096];
    uint8_t *cov_row = stack_cov;
    if ((size_t)bw > sizeof(stack_cov)) {
        cov_row = (uint8_t *)malloc((size_t)bw);
        if (!cov_row) {
            if (nodes != stack_nodes) free(nodes);
            return;
        }
    }

    static const float sub_y[4] = { 0.125f, 0.375f, 0.625f, 0.875f };

    for (int32_t y = by0; y < by1; ++y) {
        memset(cov_row, 0, (size_t)bw);
        for (int32_t s = 0; s < 4; ++s) {
            float fy = (float)y + sub_y[s];
            int32_t n_int = 0;
            for (int32_t i = 0, j = n_verts - 1; i < n_verts; j = i++) {
                float yi = poly_y[i];
                float yj = poly_y[j];
                if ((yi < fy && yj >= fy) || (yj < fy && yi >= fy)) {
                    float xi = poly_x[i];
                    float xj = poly_x[j];
                    float ix = xi + (fy - yi) / (yj - yi) * (xj - xi);
                    if (n_int < max_nodes) {
                        nodes[n_int++] = ix;
                    }
                }
            }
            if (n_int < 2) continue;
            sort_floats(nodes, n_int);
            for (int32_t k = 0; k + 1 < n_int; k += 2) {
                float x_left = nodes[k];
                float x_right = nodes[k + 1];
                if (x_right <= (float)bx0 || x_left >= (float)bx1) continue;
                int32_t ix0 = clampi((int32_t)floorf(x_left), bx0, bx1);
                int32_t ix1 = clampi((int32_t)ceilf(x_right), bx0, bx1);
                for (int32_t x = ix0; x < ix1; ++x) {
                    float f0 = (float)x;
                    float f1 = f0 + 1.0f;
                    float ov = (x_right < f1 ? x_right : f1) - (x_left > f0 ? x_left : f0);
                    if (ov > 0.0f) {
                        uint32_t add = (uint32_t)(ov * 63.75f + 0.5f);
                        uint32_t v = (uint32_t)cov_row[x - bx0] + add;
                        cov_row[x - bx0] = (uint8_t)(v > 255u ? 255u : v);
                    }
                }
            }
        }

        uint8_t *drow = dst_bgra + (size_t)y * stride;
        const uint8_t *prow = paper_origin ? (paper_origin + (size_t)y * stride) : NULL;
        for (int32_t lx = 0; lx < bw; ++lx) {
            uint32_t cov = cov_row[lx];
            if (cov == 0u) continue;
            uint32_t a = (cov * eff_a + 127u) / 255u;
            if (a == 0u) continue;
            int32_t x = bx0 + lx;
            uint8_t *dp = drow + (size_t)x * 4u;

            if (mode == 0u) {
                /* MODE_PAPER_COPY: blend original rag paper back over dst */
                const uint8_t *pp = prow + (size_t)x * 4u;
                blend_pixel_over(dp, pp[0], pp[1], pp[2], a);
            } else if (mode == 1u) {
                /* MODE_MULTIPLY */
                uint32_t inv_a = 255u - a;
                uint32_t mb = (dp[0] * (uint32_t)sb + 127u) / 255u;
                uint32_t mg = (dp[1] * (uint32_t)sg + 127u) / 255u;
                uint32_t mr = (dp[2] * (uint32_t)sr + 127u) / 255u;
                dp[0] = (uint8_t)((dp[0] * inv_a + mb * a + 127u) / 255u);
                dp[1] = (uint8_t)((dp[1] * inv_a + mg * a + 127u) / 255u);
                dp[2] = (uint8_t)((dp[2] * inv_a + mr * a + 127u) / 255u);
            } else {
                /* MODE_ALPHA_OVER */
                blend_pixel_over(dp, sb, sg, sr, a);
            }
        }
    }

    if (cov_row != stack_cov) free(cov_row);
    if (nodes != stack_nodes) free(nodes);
    mark_dirty_rect(dirty_bits, num_words, W, H, bx0, by0, bx1, by1);
}

INKFLOW_API void inkflow_free_scratch(void) {
    /* No-op: scratch buffers are now allocated per call. Kept for ABI compatibility. */
}

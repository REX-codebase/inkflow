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

static inline uint32_t div255_round(uint32_t x) {
    uint32_t t = x + 128u;
    return (t + (t >> 8)) >> 8;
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
 * 3. ANALYTIC TAPERED CAPSULE SDF RASTERIZER WITH SPARSE 64x64 TILED COVERAGE
 * ========================================================================== */
#define TILE_PIXELS (TILE_SIZE * TILE_SIZE)

typedef struct {
    int32_t  *tile_slot;
    int32_t   slot_cap;
    int32_t  *active_tiles;
    uint64_t *tile_row_mask;
    uint8_t  *tile_blocks;
    int32_t   block_cap;
} SparseTilePool;

#if defined(_MSC_VER)
static __declspec(thread) SparseTilePool g_tile_pool = { NULL, 0, NULL, NULL, NULL, 0 };
#else
static _Thread_local SparseTilePool g_tile_pool = { NULL, 0, NULL, NULL, NULL, 0 };
#endif

static int32_t sparse_pool_ensure_slots(SparseTilePool *pool, int32_t num_tiles) {
    if (num_tiles <= pool->slot_cap) return 1;
    int32_t new_cap = (pool->slot_cap > 0) ? pool->slot_cap : 1024;
    while (new_cap < num_tiles) {
        if (new_cap > INT32_MAX / 2) {
            new_cap = num_tiles;
            break;
        }
        new_cap *= 2;
    }
    int32_t *new_slots = (int32_t *)realloc(pool->tile_slot, (size_t)new_cap * sizeof(int32_t));
    if (!new_slots) return 0;
    for (int32_t i = pool->slot_cap; i < new_cap; ++i) {
        new_slots[i] = -1;
    }
    pool->tile_slot = new_slots;
    pool->slot_cap = new_cap;
    return 1;
}

static int32_t sparse_pool_ensure_blocks(SparseTilePool *pool, int32_t needed) {
    if (needed <= pool->block_cap) return 1;
    int32_t new_cap = (pool->block_cap > 0) ? pool->block_cap : 64;
    while (new_cap < needed) {
        if (new_cap > INT32_MAX / 2) {
            new_cap = needed;
            break;
        }
        new_cap *= 2;
    }
    if ((size_t)new_cap > SIZE_MAX / (size_t)TILE_PIXELS) return 0;
    int32_t *new_active = (int32_t *)realloc(pool->active_tiles, (size_t)new_cap * sizeof(int32_t));
    if (!new_active) return 0;
    pool->active_tiles = new_active;
    uint64_t *new_masks = (uint64_t *)realloc(pool->tile_row_mask, (size_t)new_cap * sizeof(uint64_t));
    if (!new_masks) return 0;
    pool->tile_row_mask = new_masks;
    uint8_t *new_blocks = (uint8_t *)realloc(pool->tile_blocks, (size_t)new_cap * (size_t)TILE_PIXELS);
    if (!new_blocks) return 0;
    pool->tile_blocks = new_blocks;
    pool->block_cap = new_cap;
    return 1;
}

static int32_t raster_capsule_to_sparse_tiles(
    SparseTilePool *pool,
    int32_t *active_count,
    int32_t W,
    int32_t H,
    int32_t tiles_x,
    float x0,
    float y0,
    float r0,
    float x1,
    float y1,
    float r1
) {
    if (!isfinite(x0) || !isfinite(y0) || !isfinite(r0) ||
        !isfinite(x1) || !isfinite(y1) || !isfinite(r1)) {
        return 1;
    }
    float max_r = (r0 > r1) ? r0 : r1;
    if (max_r < 0.0f) max_r = 0.0f;
    float pad = max_r + 1.5f;
    float min_fx = (x0 < x1 ? x0 : x1) - pad;
    float max_fx = (x0 > x1 ? x0 : x1) + pad;
    float min_fy = (y0 < y1 ? y0 : y1) - pad;
    float max_fy = (y0 > y1 ? y0 : y1) + pad;

    if (max_fx <= 0.0f || min_fx >= (float)W || max_fy <= 0.0f || min_fy >= (float)H) {
        return 1;
    }

    int32_t gx0 = clampi((int32_t)floorf(clampf(min_fx, 0.0f, (float)W)), 0, W);
    int32_t gx1 = clampi((int32_t)ceilf(clampf(max_fx, 0.0f, (float)W)), 0, W);
    int32_t gy0 = clampi((int32_t)floorf(clampf(min_fy, 0.0f, (float)H)), 0, H);
    int32_t gy1 = clampi((int32_t)ceilf(clampf(max_fy, 0.0f, (float)H)), 0, H);
    if (gx0 >= gx1 || gy0 >= gy1) return 1;

    float vx = x1 - x0;
    float vy = y1 - y0;
    float len2 = vx * vx + vy * vy;
    float inv_len2 = (len2 > 1e-8f) ? (1.0f / len2) : 0.0f;
    float dr = r1 - r0;

    float abs_vy = fabsf(vy);
    int32_t use_row_clip = (abs_vy > 1e-3f && abs_vy >= 0.1f * fabsf(vx)) ? 1 : 0;
    float slope_xy = use_row_clip ? (vx / vy) : 0.0f;
    float row_half_w = use_row_clip ? (pad * sqrtf(len2) / abs_vy + 1.0f) : 0.0f;

    int32_t tx0 = gx0 >> TILE_SHIFT;
    int32_t tx1 = (gx1 - 1) >> TILE_SHIFT;
    int32_t ty0 = gy0 >> TILE_SHIFT;
    int32_t ty1 = (gy1 - 1) >> TILE_SHIFT;

    float tile_reach = 46.0f + pad;
    float tile_reach2 = tile_reach * tile_reach;

    for (int32_t ty = ty0; ty <= ty1; ++ty) {
        int32_t tile_y0 = ty << TILE_SHIFT;
        int32_t ly0 = (gy0 > tile_y0) ? (gy0 - tile_y0) : 0;
        int32_t ly1 = (gy1 < tile_y0 + TILE_SIZE) ? (gy1 - tile_y0) : TILE_SIZE;
        float cy = (float)tile_y0 + 32.0f;
        float cdy = cy - y0;
        int32_t row_tid = ty * tiles_x;

        for (int32_t tx = tx0; tx <= tx1; ++tx) {
            int32_t tile_x0 = tx << TILE_SHIFT;

            /* Exact conservative tile-center-to-segment distance reject (skips empty diagonal bbox tiles) */
            float cx = (float)tile_x0 + 32.0f;
            float cdx = cx - x0;
            float ct = (cdx * vx + cdy * vy) * inv_len2;
            if (ct < 0.0f) ct = 0.0f;
            else if (ct > 1.0f) ct = 1.0f;
            float tdx = cdx - ct * vx;
            float tdy = cdy - ct * vy;
            if (tdx * tdx + tdy * tdy > tile_reach2) continue;

            int32_t tid = row_tid + tx;
            int32_t slot = pool->tile_slot[tid];
            if (slot < 0) {
                if (!sparse_pool_ensure_blocks(pool, *active_count + 1)) {
                    return 0;
                }
                slot = (*active_count)++;
                pool->tile_slot[tid] = slot;
                pool->active_tiles[slot] = tid;
                pool->tile_row_mask[slot] = 0ULL;
                memset(pool->tile_blocks + (size_t)slot * (size_t)TILE_PIXELS, 0, (size_t)TILE_PIXELS);
            }

            uint8_t *tile_cov = pool->tile_blocks + (size_t)slot * (size_t)TILE_PIXELS;
            uint64_t rmask = pool->tile_row_mask[slot];
            int32_t lx0 = (gx0 > tile_x0) ? (gx0 - tile_x0) : 0;
            int32_t lx1 = (gx1 < tile_x0 + TILE_SIZE) ? (gx1 - tile_x0) : TILE_SIZE;

            for (int32_t ly = ly0; ly < ly1; ++ly) {
                float py = (float)(tile_y0 + ly) + 0.5f;
                float dy0 = py - y0;
                int32_t rlx0 = lx0;
                int32_t rlx1 = lx1;
                if (use_row_clip) {
                    float x_ctr = x0 + dy0 * slope_xy;
                    int32_t cx0 = (int32_t)floorf(x_ctr - row_half_w) - tile_x0;
                    int32_t cx1 = (int32_t)ceilf(x_ctr + row_half_w) - tile_x0;
                    if (cx0 > rlx0) rlx0 = cx0;
                    if (cx1 < rlx1) rlx1 = cx1;
                    if (rlx0 >= rlx1) continue;
                }
                uint8_t *crow = tile_cov + (size_t)ly * (size_t)TILE_SIZE;
                int32_t row_hit = 0;
                for (int32_t lx = rlx0; lx < rlx1; ++lx) {
                    float px = (float)(tile_x0 + lx) + 0.5f;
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
                        row_hit = 1;
                    }
                }
                if (row_hit) {
                    rmask |= ((uint64_t)1u << (uint32_t)ly);
                }
            }
            pool->tile_row_mask[slot] = rmask;
        }
    }
    return 1;
}

static int32_t raster_single_stroke(
    uint8_t *bgra,
    int32_t W,
    int32_t H,
    int32_t tiles_x,
    const float *pts_x,
    const float *pts_y,
    const float *pts_r,
    const float *prefix_len,
    const uint32_t *stroke_off,
    const uint32_t *stroke_rgba,
    const float *stroke_len,
    int32_t s,
    int32_t is_partial,
    float partial_limit,
    float offset_y,
    uint64_t *dirty_bits,
    int32_t num_words,
    float *out_tip_x,
    float *out_tip_y
) {
    uint32_t i0 = stroke_off[s];
    uint32_t i1 = stroke_off[s + 1];
    if (i1 < i0 + 2u) return 0;

    float slen = (stroke_len[s] > 1.0f) ? stroke_len[s] : 1.0f;
    float draw_limit = is_partial ? partial_limit : slen;

    float tip_x = pts_x[i0];
    float tip_y = pts_y[i0] - offset_y;

    SparseTilePool *pool = &g_tile_pool;
    int32_t active_count = 0;
    int32_t ok = 1;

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

        if (!raster_capsule_to_sparse_tiles(pool, &active_count, W, H, tiles_x, x0, y0, r0, x1, y1, r1)) {
            ok = 0;
            break;
        }
        if (done) break;
    }

    if (ok && active_count > 0) {
        uint32_t rgba = stroke_rgba[s];
        uint8_t sr = (uint8_t)(rgba & 0xFFu);
        uint8_t sg = (uint8_t)((rgba >> 8) & 0xFFu);
        uint8_t sb = (uint8_t)((rgba >> 16) & 0xFFu);
        uint32_t sa = (rgba >> 24) & 0xFFu;
        if (sa == 0u) sa = 242u; /* 0.95 default */

        size_t stride = (size_t)W * 4u;
        for (int32_t k = 0; k < active_count; ++k) {
            uint64_t rmask = pool->tile_row_mask[k];
            if (!rmask) continue;
            int32_t tid = pool->active_tiles[k];
            int32_t ty = tid / tiles_x;
            int32_t tx = tid - ty * tiles_x;
            int32_t tile_x0 = tx << TILE_SHIFT;
            int32_t tile_y0 = ty << TILE_SHIFT;
            int32_t tw = (tile_x0 + TILE_SIZE <= W) ? TILE_SIZE : (W - tile_x0);
            int32_t th = (tile_y0 + TILE_SIZE <= H) ? TILE_SIZE : (H - tile_y0);

            const uint8_t *tile_cov = pool->tile_blocks + (size_t)k * (size_t)TILE_PIXELS;
            int32_t wrote_any = 0;
            while (rmask) {
#if defined(__GNUC__) || defined(__clang__)
                int32_t ly = __builtin_ctzll(rmask);
#else
                int32_t ly = 0;
                while (((rmask >> ly) & 1ULL) == 0ULL) ++ly;
#endif
                rmask &= (rmask - 1ULL);
                if (ly >= th) continue;
                const uint8_t *crow = tile_cov + (size_t)ly * (size_t)TILE_SIZE;
                uint8_t *drow = bgra + (size_t)(tile_y0 + ly) * stride + (size_t)tile_x0 * 4u;
                for (int32_t lx = 0; lx < tw; ++lx) {
                    uint32_t c = crow[lx];
                    if (c == 0u) continue;
                    uint32_t a = (c * sa + 127u) / 255u;
                    if (a == 0u) continue;
                    blend_pixel_over(drow + (size_t)lx * 4u, sb, sg, sr, a);
                    wrote_any = 1;
                }
            }

            if (wrote_any && dirty_bits && num_words > 0) {
                int32_t word = tid >> 6;
                if (word >= 0 && word < num_words) {
                    dirty_bits[word] |= ((uint64_t)1u << (uint32_t)(tid & 63));
                }
            }
        }
    }

    /* Reset only touched tile_slot entries in O(active_count) */
    for (int32_t k = 0; k < active_count; ++k) {
        pool->tile_slot[pool->active_tiles[k]] = -1;
    }

    if (out_tip_x) *out_tip_x = tip_x;
    if (out_tip_y) *out_tip_y = tip_y;
    return 1;
}

INKFLOW_API void inkflow_draw_strokes_range(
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
    int32_t start_stroke,
    int32_t end_stroke,
    int32_t is_partial,
    float partial_limit,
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
    if (W <= 0 || H <= 0 || num_strokes <= 0) return;

    int32_t s0 = clampi(start_stroke, 0, num_strokes);
    int32_t s1 = clampi(end_stroke, s0, num_strokes);
    int32_t do_partial = (is_partial && s1 < num_strokes) ? 1 : 0;
    if (s0 >= s1 && !do_partial) return;

    int32_t tiles_x = (W + TILE_SIZE - 1) >> TILE_SHIFT;
    int32_t tiles_y = (H + TILE_SIZE - 1) >> TILE_SHIFT;
    if (tiles_x <= 0 || tiles_y <= 0 || tiles_x > INT32_MAX / tiles_y) return;
    int32_t num_tiles = tiles_x * tiles_y;
    if (!sparse_pool_ensure_slots(&g_tile_pool, num_tiles)) return;

    for (int32_t s = s0; s < s1; ++s) {
        raster_single_stroke(
            bgra, W, H, tiles_x,
            pts_x, pts_y, pts_r, prefix_len,
            stroke_off, stroke_rgba, stroke_len,
            s, 0, 0.0f, offset_y,
            dirty_bits, num_words,
            NULL, NULL
        );
    }

    if (do_partial) {
        float tip_x = 0.0f;
        float tip_y = 0.0f;
        if (raster_single_stroke(
                bgra, W, H, tiles_x,
                pts_x, pts_y, pts_r, prefix_len,
                stroke_off, stroke_rgba, stroke_len,
                s1, 1, partial_limit, offset_y,
                dirty_bits, num_words,
                &tip_x, &tip_y
            )) {
            if (out_tip_x) *out_tip_x = tip_x;
            if (out_tip_y) *out_tip_y = tip_y;
            if (out_tip_rgba) *out_tip_rgba = stroke_rgba[s1];
            if (out_has_tip) *out_has_tip = 1;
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
    int32_t done_count = 0;
    int32_t is_partial = 0;
    float partial_limit = 0.0f;

    for (int32_t s = 0; s < num_strokes; ++s) {
        if (acc >= target_len) break;
        float slen = (stroke_len[s] > 1.0f) ? stroke_len[s] : 1.0f;
        if (acc + slen > target_len) {
            is_partial = 1;
            partial_limit = target_len - acc;
            break;
        }
        acc += slen;
        done_count = s + 1;
    }

    inkflow_draw_strokes_range(
        bgra, W, H,
        pts_x, pts_y, pts_r, prefix_len,
        stroke_off, stroke_rgba, stroke_len,
        num_strokes,
        0, done_count,
        is_partial, partial_limit,
        offset_y,
        dirty_bits, num_words,
        out_tip_x, out_tip_y, out_tip_rgba, out_has_tip
    );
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

typedef struct {
    float y_min;
    float y_max;
    float x_at_ymin;
    float inv_slope;
} PolyEdge;

static inline void add_cov_clamped(uint8_t *cell, uint32_t add) {
    uint32_t v = (uint32_t)(*cell) + add;
    *cell = (uint8_t)(v > 255u ? 255u : v);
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

    /* Precompute non-horizontal polygon edges once (thread-local stack buffer w/ heap fallback) */
    PolyEdge stack_edges[256];
    PolyEdge *edges = stack_edges;
    if (n_verts > 256) {
        edges = (PolyEdge *)malloc((size_t)n_verts * sizeof(PolyEdge));
        if (!edges) return;
    }

    int32_t n_edges = 0;
    for (int32_t i = 0, j = n_verts - 1; i < n_verts; j = i++) {
        float yi = poly_y[i];
        float yj = poly_y[j];
        if (yi == yj) continue;
        float xi = poly_x[i];
        float xj = poly_x[j];
        if (yi < yj) {
            edges[n_edges].y_min = yi;
            edges[n_edges].y_max = yj;
            edges[n_edges].x_at_ymin = xi;
            edges[n_edges].inv_slope = (xj - xi) / (yj - yi);
        } else {
            edges[n_edges].y_min = yj;
            edges[n_edges].y_max = yi;
            edges[n_edges].x_at_ymin = xj;
            edges[n_edges].inv_slope = (xi - xj) / (yi - yj);
        }
        ++n_edges;
    }

    if (n_edges < 2) {
        if (edges != stack_edges) free(edges);
        mark_dirty_rect(dirty_bits, num_words, W, H, bx0, by0, bx1, by1);
        return;
    }

    int32_t stack_active[256];
    int32_t *active = stack_active;
    if (n_edges > 256) {
        active = (int32_t *)malloc((size_t)n_edges * sizeof(int32_t));
        if (!active) {
            if (edges != stack_edges) free(edges);
            return;
        }
    }

    int32_t max_nodes = n_verts + 4;
    float stack_nodes[256];
    float *nodes = stack_nodes;
    if (max_nodes > 256) {
        nodes = (float *)malloc((size_t)max_nodes * sizeof(float));
        if (!nodes) {
            if (active != stack_active) free(active);
            if (edges != stack_edges) free(edges);
            return;
        }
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
            if (active != stack_active) free(active);
            if (edges != stack_edges) free(edges);
            return;
        }
    }

    /* Loop-invariant blend parameters */
    uint32_t inv_eff_a = 255u - eff_a;
    uint32_t sb_u = (uint32_t)sb;
    uint32_t sg_u = (uint32_t)sg;
    uint32_t sr_u = (uint32_t)sr;
    uint32_t sb_eff_a = sb_u * eff_a;
    uint32_t sg_eff_a = sg_u * eff_a;
    uint32_t sr_eff_a = sr_u * eff_a;

    uint8_t mul_lut_b[256];
    uint8_t mul_lut_g[256];
    uint8_t mul_lut_r[256];
    if (mode == 1u) {
        if (eff_a == 255u) {
            for (uint32_t d = 0u; d < 256u; ++d) {
                mul_lut_b[d] = (uint8_t)div255_round(d * sb_u);
                mul_lut_g[d] = (uint8_t)div255_round(d * sg_u);
                mul_lut_r[d] = (uint8_t)div255_round(d * sr_u);
            }
        } else {
            for (uint32_t d = 0u; d < 256u; ++d) {
                uint32_t mb = div255_round(d * sb_u);
                uint32_t mg = div255_round(d * sg_u);
                uint32_t mr = div255_round(d * sr_u);
                mul_lut_b[d] = (uint8_t)div255_round(d * inv_eff_a + mb * eff_a);
                mul_lut_g[d] = (uint8_t)div255_round(d * inv_eff_a + mg * eff_a);
                mul_lut_r[d] = (uint8_t)div255_round(d * inv_eff_a + mr * eff_a);
            }
        }
    }

    memset(cov_row, 0, (size_t)bw);
    static const float sub_y[4] = { 0.125f, 0.375f, 0.625f, 0.875f };
    float fbx0 = (float)bx0;
    float fbx1 = (float)bx1;

    for (int32_t y = by0; y < by1; ++y) {
        float row_y_lo = (float)y + 0.125f;
        float row_y_hi = (float)y + 0.875f;
        int32_t n_active = 0;
        for (int32_t ei = 0; ei < n_edges; ++ei) {
            if (edges[ei].y_min < row_y_hi && edges[ei].y_max >= row_y_lo) {
                active[n_active++] = ei;
            }
        }
        if (n_active < 2) continue;

        int32_t row_lx0 = bw;
        int32_t row_lx1 = 0;

        for (int32_t s = 0; s < 4; ++s) {
            float fy = (float)y + sub_y[s];
            int32_t n_int = 0;
            for (int32_t ai = 0; ai < n_active; ++ai) {
                const PolyEdge *e = &edges[active[ai]];
                if (e->y_min < fy && fy <= e->y_max) {
                    float ix = e->x_at_ymin + (fy - e->y_min) * e->inv_slope;
                    if (n_int < max_nodes) {
                        nodes[n_int++] = ix;
                    }
                }
            }
            if (n_int < 2) continue;
            sort_floats(nodes, n_int);
            for (int32_t k = 0; k + 1 < n_int; k += 2) {
                float xl = nodes[k];
                float xr = nodes[k + 1];
                if (xl < fbx0) xl = fbx0;
                if (xr > fbx1) xr = fbx1;
                if (xr <= xl) continue;

                int32_t ix0 = clampi((int32_t)floorf(xl), bx0, bx1 - 1);
                int32_t ix1 = clampi((int32_t)ceilf(xr), ix0 + 1, bx1);

                int32_t lx0 = ix0 - bx0;
                int32_t lx1 = ix1 - bx0;
                if (lx0 < row_lx0) row_lx0 = lx0;
                if (lx1 > row_lx1) row_lx1 = lx1;

                if (ix0 == ix1 - 1) {
                    float ov = xr - xl;
                    if (ov > 0.0f) {
                        uint32_t add = (uint32_t)(ov * 63.75f + 0.5f);
                        add_cov_clamped(&cov_row[lx0], add);
                    }
                } else {
                    int32_t full_x0 = (xl > (float)ix0) ? (ix0 + 1) : ix0;
                    int32_t full_x1 = (xr < (float)ix1) ? (ix1 - 1) : ix1;

                    if (full_x0 > ix0) {
                        float ov = (float)full_x0 - xl;
                        if (ov > 0.0f) {
                            uint32_t add = (uint32_t)(ov * 63.75f + 0.5f);
                            add_cov_clamped(&cov_row[lx0], add);
                        }
                    }

                    int32_t run_lx0 = full_x0 - bx0;
                    int32_t run_lx1 = full_x1 - bx0;
                    for (int32_t lx = run_lx0; lx < run_lx1; ++lx) {
                        uint32_t v = (uint32_t)cov_row[lx] + 64u;
                        cov_row[lx] = (uint8_t)(v > 255u ? 255u : v);
                    }

                    if (full_x1 < ix1) {
                        float ov = xr - (float)full_x1;
                        if (ov > 0.0f) {
                            uint32_t add = (uint32_t)(ov * 63.75f + 0.5f);
                            add_cov_clamped(&cov_row[full_x1 - bx0], add);
                        }
                    }
                }
            }
        }

        if (row_lx0 >= row_lx1) continue;

        uint8_t *drow = dst_bgra + (size_t)y * stride + (size_t)bx0 * 4u;

        if (mode == 0u) {
            /* MODE_PAPER_COPY: blend original rag paper back over dst */
            const uint8_t *prow = paper_origin + (size_t)y * stride + (size_t)bx0 * 4u;
            if (eff_a == 255u) {
                for (int32_t lx = row_lx0; lx < row_lx1; ++lx) {
                    uint32_t cov = cov_row[lx];
                    if (cov == 0u) continue;
                    uint8_t *dp = drow + (size_t)lx * 4u;
                    const uint8_t *pp = prow + (size_t)lx * 4u;
                    if (cov == 255u) {
                        dp[0] = pp[0];
                        dp[1] = pp[1];
                        dp[2] = pp[2];
                        dp[3] = 255u;
                    } else {
                        uint32_t inv_a = 255u - cov;
                        dp[0] = (uint8_t)div255_round(dp[0] * inv_a + (uint32_t)pp[0] * cov);
                        dp[1] = (uint8_t)div255_round(dp[1] * inv_a + (uint32_t)pp[1] * cov);
                        dp[2] = (uint8_t)div255_round(dp[2] * inv_a + (uint32_t)pp[2] * cov);
                        dp[3] = 255u;
                    }
                }
            } else {
                for (int32_t lx = row_lx0; lx < row_lx1; ++lx) {
                    uint32_t cov = cov_row[lx];
                    if (cov == 0u) continue;
                    uint8_t *dp = drow + (size_t)lx * 4u;
                    const uint8_t *pp = prow + (size_t)lx * 4u;
                    if (cov == 255u) {
                        dp[0] = (uint8_t)div255_round(dp[0] * inv_eff_a + (uint32_t)pp[0] * eff_a);
                        dp[1] = (uint8_t)div255_round(dp[1] * inv_eff_a + (uint32_t)pp[1] * eff_a);
                        dp[2] = (uint8_t)div255_round(dp[2] * inv_eff_a + (uint32_t)pp[2] * eff_a);
                        dp[3] = 255u;
                    } else {
                        uint32_t a = div255_round(cov * eff_a);
                        if (a == 0u) continue;
                        uint32_t inv_a = 255u - a;
                        dp[0] = (uint8_t)div255_round(dp[0] * inv_a + (uint32_t)pp[0] * a);
                        dp[1] = (uint8_t)div255_round(dp[1] * inv_a + (uint32_t)pp[1] * a);
                        dp[2] = (uint8_t)div255_round(dp[2] * inv_a + (uint32_t)pp[2] * a);
                        dp[3] = 255u;
                    }
                }
            }
        } else if (mode == 1u) {
            /* MODE_MULTIPLY: leave dp[3] untouched */
            for (int32_t lx = row_lx0; lx < row_lx1; ++lx) {
                uint32_t cov = cov_row[lx];
                if (cov == 0u) continue;
                uint8_t *dp = drow + (size_t)lx * 4u;
                if (cov == 255u) {
                    dp[0] = mul_lut_b[dp[0]];
                    dp[1] = mul_lut_g[dp[1]];
                    dp[2] = mul_lut_r[dp[2]];
                } else {
                    uint32_t a = (eff_a == 255u) ? cov : div255_round(cov * eff_a);
                    if (a == 0u) continue;
                    uint32_t inv_a = 255u - a;
                    uint32_t mb = div255_round((uint32_t)dp[0] * sb_u);
                    uint32_t mg = div255_round((uint32_t)dp[1] * sg_u);
                    uint32_t mr = div255_round((uint32_t)dp[2] * sr_u);
                    dp[0] = (uint8_t)div255_round((uint32_t)dp[0] * inv_a + mb * a);
                    dp[1] = (uint8_t)div255_round((uint32_t)dp[1] * inv_a + mg * a);
                    dp[2] = (uint8_t)div255_round((uint32_t)dp[2] * inv_a + mr * a);
                }
            }
        } else {
            /* MODE_ALPHA_OVER */
            if (eff_a == 255u) {
                for (int32_t lx = row_lx0; lx < row_lx1; ++lx) {
                    uint32_t cov = cov_row[lx];
                    if (cov == 0u) continue;
                    uint8_t *dp = drow + (size_t)lx * 4u;
                    if (cov == 255u) {
                        dp[0] = sb;
                        dp[1] = sg;
                        dp[2] = sr;
                        dp[3] = 255u;
                    } else {
                        uint32_t inv_a = 255u - cov;
                        dp[0] = (uint8_t)div255_round(dp[0] * inv_a + sb_u * cov);
                        dp[1] = (uint8_t)div255_round(dp[1] * inv_a + sg_u * cov);
                        dp[2] = (uint8_t)div255_round(dp[2] * inv_a + sr_u * cov);
                        dp[3] = 255u;
                    }
                }
            } else {
                for (int32_t lx = row_lx0; lx < row_lx1; ++lx) {
                    uint32_t cov = cov_row[lx];
                    if (cov == 0u) continue;
                    uint8_t *dp = drow + (size_t)lx * 4u;
                    if (cov == 255u) {
                        dp[0] = (uint8_t)div255_round(dp[0] * inv_eff_a + sb_eff_a);
                        dp[1] = (uint8_t)div255_round(dp[1] * inv_eff_a + sg_eff_a);
                        dp[2] = (uint8_t)div255_round(dp[2] * inv_eff_a + sr_eff_a);
                        dp[3] = 255u;
                    } else {
                        uint32_t a = div255_round(cov * eff_a);
                        if (a == 0u) continue;
                        uint32_t inv_a = 255u - a;
                        dp[0] = (uint8_t)div255_round(dp[0] * inv_a + sb_u * a);
                        dp[1] = (uint8_t)div255_round(dp[1] * inv_a + sg_u * a);
                        dp[2] = (uint8_t)div255_round(dp[2] * inv_a + sr_u * a);
                        dp[3] = 255u;
                    }
                }
            }
        }

        memset(cov_row + row_lx0, 0, (size_t)(row_lx1 - row_lx0));
    }

    if (cov_row != stack_cov) free(cov_row);
    if (nodes != stack_nodes) free(nodes);
    if (active != stack_active) free(active);
    if (edges != stack_edges) free(edges);
    mark_dirty_rect(dirty_bits, num_words, W, H, bx0, by0, bx1, by1);
}

INKFLOW_API void inkflow_free_scratch(void) {
    free(g_tile_pool.tile_slot);
    free(g_tile_pool.active_tiles);
    free(g_tile_pool.tile_row_mask);
    free(g_tile_pool.tile_blocks);
    g_tile_pool.tile_slot = NULL;
    g_tile_pool.slot_cap = 0;
    g_tile_pool.active_tiles = NULL;
    g_tile_pool.tile_row_mask = NULL;
    g_tile_pool.tile_blocks = NULL;
    g_tile_pool.block_cap = 0;
}

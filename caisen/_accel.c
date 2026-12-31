/* Strict C99 native acceleration kernels for Caisen pattern recognition.
 * Compiled with -O3 -march=native -fno-fast-math for IEEE-754 double parity.
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static void compute_slope_bounds(
    int32_t d_left,
    int32_t d_right,
    int use_annualized_slope,
    double max_annual_decline,
    double max_annual_rise,
    double max_cumulative_decline,
    double max_cumulative_rise,
    double max_decline,
    double max_rise,
    double *out_r_min,
    double *out_r_max
) {
    if (use_annualized_slope) {
        int32_t days = d_right - d_left;
        if (days < 1) days = 1;
        double years = (double)days / 365.0;
        double d_lim = max_annual_decline * years;
        if (max_cumulative_decline < d_lim) d_lim = max_cumulative_decline;
        double r_lim = max_annual_rise * years;
        if (max_cumulative_rise < r_lim) r_lim = max_cumulative_rise;
        *out_r_min = -d_lim;
        *out_r_max = r_lim;
    } else {
        *out_r_min = -max_decline;
        *out_r_max = max_rise;
    }
}

typedef struct {
    uint64_t hash;
    int32_t offset;
    int32_t len;
} SigEntry;

static uint64_t hash_int32_tuple(const int32_t *arr, int32_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (int32_t i = 0; i < len; ++i) {
        uint64_t v = (uint64_t)(uint32_t)arr[i];
        h ^= v;
        h *= 1099511628211ULL;
    }
    return h;
}

/* Discover unique max-touch independent pivot index tuples.
 * Returns >= 0 on success (number of unique sets written), or -1 on alloc/buffer error.
 */
int discover_max_touch_sets(
    int32_t M,
    const int32_t *pool_indices,
    const double *pool_prices,
    const double *pool_body,
    const double *pool_tol,
    const double *pool_lo,
    const double *pool_hi,
    const double *pool_bc,
    const int32_t *pool_ord,
    const int32_t *pool_plus_months_ord,
    const double *pool_conf_atr,
    const double *low_arr,
    int32_t N_bars,
    int32_t min_gap,
    int32_t min_tests,
    int32_t min_span_months,
    int32_t min_span_days,
    double min_departure_atr,
    double min_gap_span_ratio,
    int use_annualized_slope,
    double max_annual_decline,
    double max_annual_rise,
    double max_cumulative_decline,
    double max_cumulative_rise,
    double max_decline,
    double max_rise,
    double *out_pair_min_low,
    int32_t *out_offsets,
    int32_t *out_indices,
    int32_t max_sets,
    int32_t max_total_indices
) {
    if (M < min_tests || M <= 0) {
        out_offsets[0] = 0;
        return 0;
    }

    /* 1. Precompute adjacent segment minima and full M x M pair_min_low */
    double *adj_min = (double *)malloc((size_t)M * sizeof(double));
    int32_t *match_pos = (int32_t *)malloc((size_t)M * sizeof(int32_t));
    int32_t *grouped_pos = (int32_t *)malloc((size_t)M * sizeof(int32_t));
    int32_t *sig_buf = (int32_t *)malloc((size_t)M * sizeof(int32_t));
    if (!adj_min || !match_pos || !grouped_pos || !sig_buf) {
        free(adj_min); free(match_pos); free(grouped_pos); free(sig_buf);
        return -1;
    }

    for (int32_t k = 0; k < M - 1; ++k) {
        int32_t seg_lo = pool_indices[k] + 1;
        int32_t seg_hi = pool_indices[k + 1];
        if (seg_lo < 0) seg_lo = 0;
        if (seg_hi > N_bars) seg_hi = N_bars;
        double m = INFINITY;
        for (int32_t j = seg_lo; j < seg_hi; ++j) {
            double v = low_arr[j];
            if (!isnan(v) && v < m) m = v;
        }
        adj_min[k] = m;
    }

    for (int32_t i = 0; i < M * M; ++i) {
        out_pair_min_low[i] = INFINITY;
    }
    for (int32_t a = 0; a < M - 1; ++a) {
        double cur_min = adj_min[a];
        out_pair_min_low[a * M + (a + 1)] = cur_min;
        for (int32_t b = a + 2; b < M; ++b) {
            double nxt = adj_min[b - 1];
            if (nxt < cur_min) cur_min = nxt;
            int32_t idx_prev = pool_indices[b - 1];
            if (idx_prev >= 0 && idx_prev < N_bars) {
                double p_low = low_arr[idx_prev];
                if (!isnan(p_low) && p_low < cur_min) cur_min = p_low;
            }
            out_pair_min_low[a * M + b] = cur_min;
        }
    }

    /* Hash table for unique index tuples */
    int32_t ht_cap = 4096;
    while (ht_cap < max_sets * 2) ht_cap *= 2;
    SigEntry *ht = (SigEntry *)calloc((size_t)ht_cap, sizeof(SigEntry));
    if (!ht) {
        free(adj_min); free(match_pos); free(grouped_pos); free(sig_buf);
        return -1;
    }
    int32_t ht_mask = ht_cap - 1;

    int32_t n_sets = 0;
    int32_t n_indices = 0;
    out_offsets[0] = 0;

    for (int32_t left_pos = 0; left_pos < M; ++left_pos) {
        int32_t left_idx = pool_indices[left_pos];
        int32_t left_ord = pool_ord[left_pos];
        double l_hi_v = pool_hi[left_pos];
        double l_p_v = pool_prices[left_pos];
        double l_lo_v = pool_lo[left_pos];
        double l_bc_v = pool_bc[left_pos];

        for (int32_t right_pos = left_pos + 1; right_pos < M; ++right_pos) {
            int32_t right_idx = pool_indices[right_pos];
            int32_t span_x = right_idx - left_idx;
            if (span_x < min_gap) continue;

            double r_min = 0.0, r_max = 0.0;
            compute_slope_bounds(
                left_ord, pool_ord[right_pos],
                use_annualized_slope,
                max_annual_decline, max_annual_rise,
                max_cumulative_decline, max_cumulative_rise,
                max_decline, max_rise,
                &r_min, &r_max
            );

            double r_hi_v = pool_hi[right_pos];
            double r_p_v = pool_prices[right_pos];
            double r_lo_v = pool_lo[right_pos];
            double r_bc_v = pool_bc[right_pos];

            double raw_l[11];
            double raw_r[11];
            int n_raw = 5;
            raw_l[0] = l_p_v;  raw_r[0] = r_p_v;
            raw_l[1] = l_lo_v; raw_r[1] = r_lo_v;
            raw_l[2] = l_hi_v; raw_r[2] = r_lo_v;
            raw_l[3] = l_lo_v; raw_r[3] = r_hi_v;
            raw_l[4] = l_bc_v; raw_r[4] = r_bc_v;
            if (right_pos == M - 1) {
                raw_l[5]  = l_p_v;  raw_r[5]  = l_p_v;
                raw_l[6]  = l_p_v;  raw_r[6]  = l_p_v * (1.0 + r_min);
                raw_l[7]  = l_p_v;  raw_r[7]  = l_p_v * (1.0 + r_max);
                raw_l[8]  = l_lo_v; raw_r[8]  = l_lo_v;
                raw_l[9]  = l_lo_v; raw_r[9]  = l_lo_v * (1.0 + r_min);
                raw_l[10] = l_lo_v; raw_r[10] = l_lo_v * (1.0 + r_max);
                n_raw = 11;
            }

            int64_t seen_l[11];
            int64_t seen_r[11];
            int n_seen = 0;

            for (int rp = 0; rp < n_raw; ++rp) {
                double lp_v = raw_l[rp];
                double rp_v = raw_r[rp];
                if (lp_v <= 0.0 || rp_v <= 0.0) continue;
                double rel_chg = (rp_v - lp_v) / lp_v;
                if (rel_chg < r_min - 1e-12 || rel_chg > r_max + 1e-12) continue;

                int64_t kl = llround(lp_v * 1e6);
                int64_t kr = llround(rp_v * 1e6);
                int dup_val = 0;
                for (int s = 0; s < n_seen; ++s) {
                    if (seen_l[s] == kl && seen_r[s] == kr) {
                        dup_val = 1;
                        break;
                    }
                }
                if (dup_val) continue;
                seen_l[n_seen] = kl;
                seen_r[n_seen] = kr;
                n_seen++;

                double slope = (rp_v - lp_v) / (double)span_x;
                double intercept = lp_v - slope * (double)left_idx;

                int32_t m_cnt = 0;
                for (int32_t pos = left_pos; pos < M; ++pos) {
                    double line_v = slope * (double)pool_indices[pos] + intercept;
                    if (line_v >= pool_lo[pos] - 1e-12 && line_v <= pool_hi[pos] + 1e-12) {
                        match_pos[m_cnt++] = pos;
                    }
                }
                if (m_cnt < min_tests) continue;

                int32_t first_pos = match_pos[0];
                int32_t last_pos = match_pos[m_cnt - 1];
                int span_ok = 0;
                if (min_span_months > 0) {
                    span_ok = (pool_ord[last_pos] >= pool_plus_months_ord[first_pos]);
                } else {
                    span_ok = ((pool_ord[last_pos] - pool_ord[first_pos]) >= min_span_days);
                }
                if (!span_ok) continue;

                int32_t eff_gap = min_gap;
                if (min_gap_span_ratio > 0.0) {
                    int32_t rel_gap = (int32_t)(min_gap_span_ratio * (double)(pool_indices[last_pos] - pool_indices[first_pos]));
                    if (rel_gap > eff_gap) eff_gap = rel_gap;
                }
                int32_t g_cnt = 0;
                for (int32_t k = 0; k < m_cnt; ++k) {
                    int32_t pos = match_pos[k];
                    if (g_cnt > 0) {
                        int32_t prev_pos = grouped_pos[g_cnt - 1];
                        if (pool_indices[pos] - pool_indices[prev_pos] < eff_gap) continue;
                        double between_low = out_pair_min_low[prev_pos * M + pos];
                        if (!isfinite(between_low)) continue;
                        double y_prev = slope * (double)pool_indices[prev_pos] + intercept;
                        double y_cur = slope * (double)pool_indices[pos] + intercept;
                        double y_min = y_prev < y_cur ? y_prev : y_cur;
                        double departure = y_min - between_low;
                        double prev_atr = isfinite(pool_conf_atr[prev_pos]) ? pool_conf_atr[prev_pos] : 0.0;
                        double cur_atr = isfinite(pool_conf_atr[pos]) ? pool_conf_atr[pos] : 0.0;
                        double ref_atr = prev_atr > cur_atr ? prev_atr : cur_atr;
                        if (ref_atr <= 0.0 || departure < min_departure_atr * ref_atr) continue;
                    }
                    grouped_pos[g_cnt++] = pos;
                }
                if (g_cnt < min_tests) continue;

                for (int32_t k = 0; k < g_cnt; ++k) {
                    sig_buf[k] = pool_indices[grouped_pos[k]];
                }
                uint64_t h = hash_int32_tuple(sig_buf, g_cnt);
                if (h == 0) h = 1;
                int32_t slot = (int32_t)(h & (uint64_t)ht_mask);
                int found = 0;
                while (ht[slot].hash != 0) {
                    if (ht[slot].hash == h && ht[slot].len == g_cnt) {
                        const int32_t *existing = out_indices + ht[slot].offset;
                        if (memcmp(existing, sig_buf, (size_t)g_cnt * sizeof(int32_t)) == 0) {
                            found = 1;
                            break;
                        }
                    }
                    slot = (slot + 1) & ht_mask;
                }
                if (found) continue;

                if (n_sets >= max_sets || n_indices + g_cnt > max_total_indices) {
                    free(ht); free(adj_min); free(match_pos); free(grouped_pos); free(sig_buf);
                    return -2; /* buffer too small */
                }
                ht[slot].hash = h;
                ht[slot].offset = n_indices;
                ht[slot].len = g_cnt;
                memcpy(out_indices + n_indices, sig_buf, (size_t)g_cnt * sizeof(int32_t));
                n_indices += g_cnt;
                n_sets++;
                out_offsets[n_sets] = n_indices;
            }
        }
    }

    free(ht);
    free(adj_min);
    free(match_pos);
    free(grouped_pos);
    free(sig_buf);
    return n_sets;
}

/* Clip a 2D convex polygon against half-plane a*x + b*y <= c. */
static int clip_convex_polygon_halfplane(
    double *px, double *py, int m,
    double a, double b, double c
) {
    if (m <= 0) return 0;
    const double eps = 1e-12;
    double ox[128], oy[128];
    int om = 0;
    for (int i = 0; i < m; ++i) {
        double x1 = px[i], y1 = py[i];
        int nxt = (i + 1) % m;
        double x2 = px[nxt], y2 = py[nxt];
        double d1 = a * x1 + b * y1 - c;
        double d2 = a * x2 + b * y2 - c;
        int in1 = (d1 <= eps);
        int in2 = (d2 <= eps);
        if (in1 && in2) {
            if (om < 128) { ox[om] = x2; oy[om] = y2; om++; }
        } else if (in1 && !in2) {
            double denom = d1 - d2;
            double t = fabs(denom) > 1e-18 ? d1 / denom : 0.0;
            if (t < 0.0) t = 0.0;
            if (t > 1.0) t = 1.0;
            if (om < 128) { ox[om] = x1 + t * (x2 - x1); oy[om] = y1 + t * (y2 - y1); om++; }
        } else if (!in1 && in2) {
            double denom = d1 - d2;
            double t = fabs(denom) > 1e-18 ? d1 / denom : 0.0;
            if (t < 0.0) t = 0.0;
            if (t > 1.0) t = 1.0;
            if (om < 128) { ox[om] = x1 + t * (x2 - x1); oy[om] = y1 + t * (y2 - y1); om++; }
            if (om < 128) { ox[om] = x2; oy[om] = y2; om++; }
        }
        if (m == 1) break;
    }
    int dm = 0;
    for (int i = 0; i < om; ++i) {
        if (dm == 0 || fabs(ox[i] - px[dm - 1]) > 1e-12 || fabs(oy[i] - py[dm - 1]) > 1e-12) {
            px[dm] = ox[i];
            py[dm] = oy[i];
            dm++;
        }
    }
    if (dm > 1 && fabs(px[0] - px[dm - 1]) <= 1e-12 && fabs(py[0] - py[dm - 1]) <= 1e-12) {
        dm--;
    }
    return dm;
}

static int solve_high_tip_polygon_qp_once(
    int32_t n,
    const int32_t *xs,
    const double *highs,
    const double *lowers,
    const double *uppers,
    const double *tols,
    double alpha_min,
    double alpha_max,
    double tick_size,
    int n_cuts,
    const int32_t *cut_x,
    const double *cut_floor,
    double *out_slope,
    double *out_intercept
) {
    if (n < 2) return 0;
    double x0 = (double)xs[0];
    double x1 = (double)xs[n - 1];
    double span = x1 - x0;
    if (span <= 0.0) return 0;

    double l_min = lowers[0], l_max = uppers[0];
    double r_min = lowers[n - 1], r_max = uppers[n - 1];
    if (!isfinite(l_min) || !isfinite(l_max) || !isfinite(r_min) || !isfinite(r_max) ||
        !isfinite(alpha_min) || !isfinite(alpha_max)) return 0;
    if (l_min <= 0.0 || r_min <= 0.0 || l_min > l_max + 1e-12 || r_min > r_max + 1e-12) return 0;
    if (l_max < l_min) l_max = l_min;
    if (r_max < r_min) r_max = r_min;
    if (alpha_min > alpha_max + 1e-12) return 0;

    double px[128], py[128];
    px[0] = l_min; py[0] = r_min;
    px[1] = l_max; py[1] = r_min;
    px[2] = l_max; py[2] = r_max;
    px[3] = l_min; py[3] = r_max;
    int m = 4;

    m = clip_convex_polygon_halfplane(px, py, m, alpha_min, -1.0, 0.0);
    m = clip_convex_polygon_halfplane(px, py, m, -alpha_max, 1.0, 0.0);
    if (m == 0) return 0;

    for (int32_t i = 1; i < n - 1; ++i) {
        double t_i = ((double)xs[i] - x0) / span;
        double s_i = 1.0 - t_i;
        double lo_i = lowers[i], hi_i = uppers[i];
        if (!isfinite(lo_i) || !isfinite(hi_i) || lo_i > hi_i + 1e-12) return 0;
        m = clip_convex_polygon_halfplane(px, py, m, -s_i, -t_i, -lo_i);
        if (m == 0) return 0;
        m = clip_convex_polygon_halfplane(px, py, m, s_i, t_i, hi_i);
        if (m == 0) return 0;
    }

    for (int c = 0; c < n_cuts; ++c) {
        double t_c = ((double)cut_x[c] - x0) / span;
        double s_c = 1.0 - t_c;
        m = clip_convex_polygon_halfplane(px, py, m, -s_c, -t_c, -cut_floor[c]);
        if (m == 0) return 0;
    }

    double a_coef = 0.0, b_coef = 0.0, c_coef = 0.0, d_l = 0.0, d_r = 0.0;
    for (int32_t i = 0; i < n; ++i) {
        double t_i = ((double)xs[i] - x0) / span;
        double s_i = 1.0 - t_i;
        double tol = tols[i];
        if (tick_size > tol) tol = tick_size;
        if (1e-9 > tol) tol = 1e-9;
        double w = 1.0 / (tol * tol);
        double hi_val = highs[i];
        if (!isfinite(w) || !isfinite(hi_val)) return 0;
        a_coef += w * s_i * s_i;
        b_coef += w * s_i * t_i;
        c_coef += w * t_i * t_i;
        d_l += w * s_i * hi_val;
        d_r += w * t_i * hi_val;
    }

    double det = a_coef * c_coef - b_coef * b_coef;
    int has_best = 0;
    double best_yl = 0.0, best_yr = 0.0;

    if (det > 1e-18) {
        double yl_u = (c_coef * d_l - b_coef * d_r) / det;
        double yr_u = (a_coef * d_r - b_coef * d_l) / det;
        const double eps = 1e-11;
        int feas = (l_min - eps <= yl_u && yl_u <= l_max + eps &&
                    r_min - eps <= yr_u && yr_u <= r_max + eps &&
                    alpha_min * yl_u - eps <= yr_u && yr_u <= alpha_max * yl_u + eps);
        if (feas) {
            for (int32_t i = 1; i < n - 1; ++i) {
                double t_i = ((double)xs[i] - x0) / span;
                double val = (1.0 - t_i) * yl_u + t_i * yr_u;
                if (val < lowers[i] - eps || val > uppers[i] + eps) { feas = 0; break; }
            }
        }
        if (feas) {
            for (int c = 0; c < n_cuts; ++c) {
                double t_c = ((double)cut_x[c] - x0) / span;
                double val = (1.0 - t_c) * yl_u + t_c * yr_u;
                if (val < cut_floor[c] - eps) { feas = 0; break; }
            }
        }
        if (feas) {
            best_yl = yl_u;
            best_yr = yr_u;
            has_best = 1;
        }
    }

    if (!has_best) {
        double best_val = INFINITY;
        for (int idx = 0; idx < m; ++idx) {
            double x_a = px[idx], y_a = py[idx];
            double val_a = a_coef * x_a * x_a + 2.0 * b_coef * x_a * y_a + c_coef * y_a * y_a - 2.0 * d_l * x_a - 2.0 * d_r * y_a;
            if (val_a < best_val) {
                best_val = val_a;
                best_yl = x_a;
                best_yr = y_a;
                has_best = 1;
            }
            if (m >= 2) {
                int nxt = (idx + 1) % m;
                double x_b = px[nxt], y_b = py[nxt];
                double dx = x_b - x_a, dy = y_b - y_a;
                double quad_a = a_coef * dx * dx + 2.0 * b_coef * dx * dy + c_coef * dy * dy;
                if (quad_a > 1e-18) {
                    double grad_0 = (a_coef * x_a + b_coef * y_a - d_l) * dx + (b_coef * x_a + c_coef * y_a - d_r) * dy;
                    double u = -grad_0 / quad_a;
                    if (u > 0.0 && u < 1.0) {
                        double xu = x_a + u * dx, yu = y_a + u * dy;
                        double val_u = a_coef * xu * xu + 2.0 * b_coef * xu * yu + c_coef * yu * yu - 2.0 * d_l * xu - 2.0 * d_r * yu;
                        if (val_u < best_val) {
                            best_val = val_u;
                            best_yl = xu;
                            best_yr = yu;
                            has_best = 1;
                        }
                    }
                }
            }
        }
    }

    if (!has_best) return 0;
    if (fabs(best_yr - best_yl) <= 1e-12) {
        *out_slope = 0.0;
        *out_intercept = best_yl;
    } else {
        double sl = (best_yr - best_yl) / span;
        *out_slope = sl;
        *out_intercept = best_yl - sl * x0;
    }
    return 1;
}

int solve_high_tip_cutting_plane(
    int32_t n,
    const int32_t *xs,
    const double *highs,
    const double *lowers,
    const double *uppers,
    const double *tols,
    double alpha_min,
    double alpha_max,
    double tick_size,
    const double *bar_floor,
    int32_t frozen_index,
    double *out_slope,
    double *out_intercept
) {
    int32_t cut_x[6];
    double cut_floor[6];
    int n_cuts = 0;
    int32_t x0 = xs[0];

    for (int iter = 0; iter < 6; ++iter) {
        double sl = 0.0, ic = 0.0;
        if (!solve_high_tip_polygon_qp_once(
                n, xs, highs, lowers, uppers, tols,
                alpha_min, alpha_max, tick_size,
                n_cuts, cut_x, cut_floor, &sl, &ic)) {
            return 0;
        }
        double worst_viol = -INFINITY;
        int32_t worst_xc = -1;
        int any_finite = 0;
        for (int32_t x = x0; x <= frozen_index; ++x) {
            double bf = bar_floor[x];
            if (!isfinite(bf)) continue;
            double viol = bf - (sl * (double)x + ic);
            if (!any_finite || viol > worst_viol) {
                worst_viol = viol;
                worst_xc = x;
                any_finite = 1;
            }
        }
        if (!any_finite || worst_viol <= 1e-9) {
            *out_slope = sl;
            *out_intercept = ic;
            return 1;
        }
        double fc = bar_floor[worst_xc];
        for (int c = 0; c < n_cuts; ++c) {
            if (cut_x[c] == worst_xc && cut_floor[c] == fc) {
                return 0;
            }
        }
        cut_x[n_cuts] = worst_xc;
        cut_floor[n_cuts] = fc;
        n_cuts++;
    }
    return 0;
}

/* Exact port of main_bottoms.py::_structure_candidates (triangle_bottom) + _triangle_boundaries_intact */
int triangle_find_candidates(
    int32_t n_lows,
    const int32_t *low_indices,
    const double *low_prices,
    const double *low_tols,
    int32_t n_highs,
    const int32_t *high_indices,
    const double *high_prices,
    const double *high_tols,
    int32_t *out_tuples5 /* size >= 5 * n_lows */
) {
    if (n_lows < 3 || n_highs < 2) return 0;

    int32_t *pair_max_pos = (int32_t *)malloc((size_t)(n_lows * n_lows) * sizeof(int32_t));
    if (!pair_max_pos) return -1;
    for (int32_t i = 0; i < n_lows * n_lows; ++i) pair_max_pos[i] = -1;

    for (int32_t a = 0; a < n_lows; ++a) {
        int32_t idx_a = low_indices[a];
        double price_a = low_prices[a];
        /* binary search first high > idx_a */
        int32_t lo = 0, hi = n_highs;
        while (lo < hi) {
            int32_t mid = (lo + hi) >> 1;
            if (high_indices[mid] <= idx_a) lo = mid + 1;
            else hi = mid;
        }
        int32_t start_h = lo;
        for (int32_t b = a + 1; b < n_lows; ++b) {
            if (low_prices[b] <= price_a) continue;
            int32_t idx_b = low_indices[b];
            int32_t l2 = start_h, h2 = n_highs;
            while (l2 < h2) {
                int32_t mid = (l2 + h2) >> 1;
                if (high_indices[mid] < idx_b) l2 = mid + 1;
                else h2 = mid;
            }
            int32_t end_h = l2;
            if (end_h <= start_h) continue;
            int32_t best_k = start_h;
            double best_p = high_prices[start_h];
            for (int32_t k = start_h + 1; k < end_h; ++k) {
                if (high_prices[k] > best_p) {
                    best_p = high_prices[k];
                    best_k = k;
                }
            }
            pair_max_pos[a * n_lows + b] = best_k;
        }
    }

    int32_t n_found = 0;
    for (int32_t a = 0; a < n_lows; ++a) {
        int32_t first_idx = low_indices[a];
        double first_price = low_prices[a];
        int has_best = 0;
        int32_t best_k1 = 0, best_k2 = 0, best_h1 = 0, best_h2 = 0, best_k3 = 0;
        double best_width = 0.0;

        /* high_start = bisect_left(high_indices, first_idx) */
        int32_t l_hs = 0, r_hs = n_highs;
        while (l_hs < r_hs) {
            int32_t mid = (l_hs + r_hs) >> 1;
            if (high_indices[mid] < first_idx) l_hs = mid + 1;
            else r_hs = mid;
        }
        int32_t high_start = l_hs;

        for (int32_t b = a + 1; b < n_lows; ++b) {
            if (low_prices[b] <= first_price) continue;
            int32_t h1 = pair_max_pos[a * n_lows + b];
            if (h1 < 0) continue;
            double h1_price = high_prices[h1];
            int32_t h1_idx = high_indices[h1];

            for (int32_t c = b + 1; c < n_lows; ++c) {
                if (low_prices[c] <= low_prices[b]) continue;
                int32_t h2 = pair_max_pos[b * n_lows + c];
                if (h2 < 0 || h1_price <= high_prices[h2]) continue;

                int32_t third_idx = low_indices[c];
                double third_price = low_prices[c];
                int32_t h2_idx = high_indices[h2];
                double h2_price = high_prices[h2];

                /* _triangle_boundaries_intact */
                double u_slope = (h2_idx != h1_idx) ? (h2_price - h1_price) / (double)(h2_idx - h1_idx) : 0.0;
                double u_intercept = h1_price - u_slope * (double)h1_idx;
                double l_slope = (third_idx != first_idx) ? (third_price - first_price) / (double)(third_idx - first_idx) : 0.0;
                double l_intercept = first_price - l_slope * (double)first_idx;
                if (u_slope >= l_slope) continue;
                double denom = l_slope - u_slope;
                if (denom <= 0.0) continue;
                double apex = (u_intercept - l_intercept) / denom;
                if (apex <= (double)third_idx) continue;

                /* high_end = bisect_right(high_indices, third_idx) */
                int32_t l_he = high_start, r_he = n_highs;
                while (l_he < r_he) {
                    int32_t mid = (l_he + r_he) >> 1;
                    if (high_indices[mid] <= third_idx) l_he = mid + 1;
                    else r_he = mid;
                }
                int32_t high_end = l_he;
                int ok = 1;
                for (int32_t k = high_start; k < high_end; ++k) {
                    if (high_prices[k] > u_slope * (double)high_indices[k] + u_intercept + high_tols[k]) {
                        ok = 0;
                        break;
                    }
                }
                if (!ok) continue;

                for (int32_t k = a; k <= c; ++k) {
                    if (low_prices[k] < l_slope * (double)low_indices[k] + l_intercept - low_tols[k]) {
                        ok = 0;
                        break;
                    }
                }
                if (!ok) continue;

                int32_t span = third_idx - first_idx;
                double width = h1_price - first_price;
                int better = 0;
                if (!has_best) {
                    better = 1;
                } else {
                    int32_t best_span = low_indices[best_k3] - first_idx;
                    if (span > best_span) better = 1;
                    else if (span == best_span) {
                        if (width > best_width) better = 1;
                        else if (width == best_width && low_indices[b] < low_indices[best_k2]) better = 1;
                    }
                }
                if (better) {
                    has_best = 1;
                    best_k1 = a;
                    best_h1 = h1;
                    best_k2 = b;
                    best_h2 = h2;
                    best_k3 = c;
                    best_width = width;
                }
            }
        }

        if (has_best) {
            int32_t *dst = out_tuples5 + n_found * 5;
            dst[0] = best_k1;
            dst[1] = best_h1;
            dst[2] = best_k2;
            dst[3] = best_h2;
            dst[4] = best_k3;
            n_found++;
        }
    }

    free(pair_max_pos);
    return n_found;
}

/* Sort discovered sets and solve max-touch high-tip QP + cutting-plane in C.
 * Returns number of surviving candidates written (>= 0), or -1/-2 on error.
 */
typedef struct {
    int32_t offset;
    int32_t len;
    int32_t first_idx;
    int32_t last_idx;
} SetDesc;

static int cmp_set_desc(const void *a, const void *b) {
    const SetDesc *sa = (const SetDesc *)a;
    const SetDesc *sb = (const SetDesc *)b;
    if (sa->len != sb->len) return (sa->len > sb->len) ? -1 : 1;
    int32_t span_a = sa->last_idx - sa->first_idx;
    int32_t span_b = sb->last_idx - sb->first_idx;
    if (span_a != span_b) return (span_a > span_b) ? -1 : 1;
    if (sa->last_idx != sb->last_idx) return (sa->last_idx > sb->last_idx) ? -1 : 1;
    if (sa->first_idx != sb->first_idx) return (sa->first_idx < sb->first_idx) ? -1 : 1;
    return 0;
}

static int is_strict_subset_sorted(
    const int32_t *sub, int32_t sub_len,
    const int32_t *sup, int32_t sup_len
) {
    if (sub_len >= sup_len) return 0;
    int32_t i = 0, j = 0;
    while (i < sub_len && j < sup_len) {
        if (sub[i] == sup[j]) {
            i++;
            j++;
        } else if (sub[i] > sup[j]) {
            j++;
        } else {
            return 0;
        }
    }
    return i == sub_len;
}

int solve_max_touch_candidates(
    int32_t M,
    const int32_t *pool_indices,
    const double *pool_prices,
    const double *pool_tol,
    const int32_t *pool_conf_at,
    const int32_t *pool_ord,
    const int32_t *pool_plus_months_ord,
    const double *b_top,
    const double *wick_caps,
    const double *bar_floor,
    int32_t min_span_months,
    int32_t min_span_days,
    int has_interior_bounds,
    double interior_pos_min,
    double interior_pos_max,
    int use_annualized_slope,
    double max_annual_decline,
    double max_annual_rise,
    double max_cumulative_decline,
    double max_cumulative_rise,
    double max_decline,
    double max_rise,
    double tick_size,
    int32_t n_sets,
    const int32_t *in_offsets,
    const int32_t *in_indices,
    int32_t max_out,
    int32_t *out_set_ids,
    int32_t *out_frozen_indices,
    double *out_slopes,
    double *out_intercepts
) {
    if (n_sets <= 0 || M <= 0) return 0;

    int32_t max_idx = pool_indices[M - 1];
    int32_t *idx_to_pos = (int32_t *)malloc((size_t)(max_idx + 1) * sizeof(int32_t));
    SetDesc *descs = (SetDesc *)malloc((size_t)n_sets * sizeof(SetDesc));
    int32_t *feas_ids = (int32_t *)malloc((size_t)n_sets * sizeof(int32_t));
    if (!idx_to_pos || !descs || !feas_ids) {
        free(idx_to_pos); free(descs); free(feas_ids);
        return -1;
    }
    for (int32_t i = 0; i <= max_idx; ++i) idx_to_pos[i] = -1;
    for (int32_t k = 0; k < M; ++k) idx_to_pos[pool_indices[k]] = k;

    for (int32_t s = 0; s < n_sets; ++s) {
        int32_t off = in_offsets[s];
        int32_t ln = in_offsets[s + 1] - off;
        descs[s].offset = off;
        descs[s].len = ln;
        descs[s].first_idx = in_indices[off];
        descs[s].last_idx = in_indices[off + ln - 1];
    }
    qsort(descs, (size_t)n_sets, sizeof(SetDesc), cmp_set_desc);

    int32_t *xs = (int32_t *)malloc((size_t)M * sizeof(int32_t));
    double *highs = (double *)malloc((size_t)M * sizeof(double));
    double *lowers = (double *)malloc((size_t)M * sizeof(double));
    double *uppers = (double *)malloc((size_t)M * sizeof(double));
    double *tols = (double *)malloc((size_t)M * sizeof(double));
    if (!xs || !highs || !lowers || !uppers || !tols) {
        free(idx_to_pos); free(descs); free(feas_ids);
        free(xs); free(highs); free(lowers); free(uppers); free(tols);
        return -1;
    }

    int32_t n_feas = 0;
    int32_t n_out = 0;

    for (int32_t ds = 0; ds < n_sets; ++ds) {
        int32_t off = descs[ds].offset;
        int32_t ln = descs[ds].len;
        const int32_t *sig = in_indices + off;

        int dominated = 0;
        for (int32_t f = 0; f < n_feas; ++f) {
            int32_t f_ds = feas_ids[f];
            if (is_strict_subset_sorted(sig, ln, in_indices + descs[f_ds].offset, descs[f_ds].len)) {
                dominated = 1;
                break;
            }
        }
        if (dominated) continue;

        int32_t first_pos = idx_to_pos[sig[0]];
        int32_t last_pos = idx_to_pos[sig[ln - 1]];
        int32_t first_ord = pool_ord[first_pos];
        int32_t last_ord = pool_ord[last_pos];
        int32_t touch_span_days = last_ord - first_ord;
        if (touch_span_days <= 0) continue;
        if (min_span_months > 0) {
            if (last_ord < pool_plus_months_ord[first_pos]) continue;
        } else if (touch_span_days < min_span_days) {
            continue;
        }

        if (has_interior_bounds) {
            int interior_ok = 0;
            for (int32_t k = 1; k < ln - 1; ++k) {
                int32_t kp = idx_to_pos[sig[k]];
                double u = (double)(pool_ord[kp] - first_ord) / (double)touch_span_days;
                if (u >= interior_pos_min - 1e-9 && u <= interior_pos_max + 1e-9 &&
                    (interior_pos_max < 1.0 - 1e-9 || u < 1.0 - 1e-9)) {
                    interior_ok = 1;
                    break;
                }
            }
            if (!interior_ok) continue;
        }

        int32_t frozen_index = -1;
        for (int32_t k = 0; k < ln; ++k) {
            int32_t kp = idx_to_pos[sig[k]];
            int32_t x = pool_indices[kp];
            double hi = pool_prices[kp];
            double tol = pool_tol[kp];
            int32_t ca = pool_conf_at[kp];
            if (ca > frozen_index) frozen_index = ca;
            xs[k] = x;
            highs[k] = hi;
            tols[k] = tol;
            double bt = isfinite(b_top[x]) ? b_top[x] - tol : hi - tol;
            double wc = hi - wick_caps[x];
            lowers[k] = bt > wc ? bt : wc;
            uppers[k] = hi + tol;
        }

        double r_min = 0.0, r_max = 0.0;
        compute_slope_bounds(
            first_ord, last_ord,
            use_annualized_slope,
            max_annual_decline, max_annual_rise,
            max_cumulative_decline, max_cumulative_rise,
            max_decline, max_rise,
            &r_min, &r_max
        );
        double alpha_min = 1.0 + r_min;
        if (alpha_min < 1e-6) alpha_min = 1e-6;
        double alpha_max = 1.0 + r_max;

        double sl = 0.0, ic = 0.0;
        if (!solve_high_tip_cutting_plane(
                ln, xs, highs, lowers, uppers, tols,
                alpha_min, alpha_max, tick_size, bar_floor, frozen_index,
                &sl, &ic)) {
            continue;
        }

        if (n_out >= max_out) {
            free(idx_to_pos); free(descs); free(feas_ids);
            free(xs); free(highs); free(lowers); free(uppers); free(tols);
            return -2;
        }
        feas_ids[n_feas++] = ds;
        out_set_ids[n_out] = ds; /* note: caller can get sig via in_offsets[orig] if needed; wait - store offset! */
        out_set_ids[n_out] = off;
        out_frozen_indices[n_out] = frozen_index;
        out_slopes[n_out] = sl;
        out_intercepts[n_out] = ic;
        n_out++;
    }

    free(idx_to_pos);
    free(descs);
    free(feas_ids);
    free(xs);
    free(highs);
    free(lowers);
    free(uppers);
    free(tols);
    return n_out;
}

/* =========================================================================
 * Persistent per-tracker C cache for Max-Touch discovery & QP solving
 * ========================================================================= */
typedef struct {
    uint64_t sig_hash;
    int32_t len;
    int32_t first_idx;
    int32_t last_idx;
    int32_t frozen_index;
    int32_t used;
    int32_t ok;
    double slope;
    double intercept;
} SolveCacheEntry;

typedef struct {
    /* QP solve cache */
    SolveCacheEntry *solve_ht;
    int32_t solve_cap;
    int32_t solve_count;
    /* Previous pool & discovered sets for incremental ray skipping */
    int32_t prev_M;
    int32_t *prev_indices;
    double *prev_prices;
    double *prev_lo;
    double *prev_hi;
    int32_t prev_n_sets;
    int32_t prev_n_total;
    int32_t *prev_offsets;
    int32_t *prev_set_indices;
} MaxTouchCache;

void *create_max_touch_cache(void) {
    MaxTouchCache *c = (MaxTouchCache *)calloc(1, sizeof(MaxTouchCache));
    if (!c) return NULL;
    c->solve_cap = 8192;
    c->solve_ht = (SolveCacheEntry *)calloc((size_t)c->solve_cap, sizeof(SolveCacheEntry));
    if (!c->solve_ht) {
        free(c);
        return NULL;
    }
    return (void *)c;
}

void free_max_touch_cache(void *ptr) {
    if (!ptr) return;
    MaxTouchCache *c = (MaxTouchCache *)ptr;
    free(c->solve_ht);
    free(c->prev_indices);
    free(c->prev_prices);
    free(c->prev_lo);
    free(c->prev_hi);
    free(c->prev_offsets);
    free(c->prev_set_indices);
    free(c);
}

static void solve_cache_rehash(MaxTouchCache *c) {
    int32_t new_cap = c->solve_cap * 2;
    SolveCacheEntry *nht = (SolveCacheEntry *)calloc((size_t)new_cap, sizeof(SolveCacheEntry));
    if (!nht) return;
    int32_t mask = new_cap - 1;
    for (int32_t i = 0; i < c->solve_cap; ++i) {
        if (!c->solve_ht[i].used) continue;
        uint64_t h = c->solve_ht[i].sig_hash ^ ((uint64_t)(uint32_t)c->solve_ht[i].frozen_index * 2654435761ULL);
        int32_t slot = (int32_t)(h & (uint64_t)mask);
        while (nht[slot].used) slot = (slot + 1) & mask;
        nht[slot] = c->solve_ht[i];
    }
    free(c->solve_ht);
    c->solve_ht = nht;
    c->solve_cap = new_cap;
}

static int solve_cache_lookup(
    MaxTouchCache *c, uint64_t sig_hash, int32_t len, int32_t first_idx,
    int32_t last_idx, int32_t frozen_index, int32_t *out_ok, double *out_sl, double *out_ic
) {
    if (!c || !c->solve_ht) return 0;
    int32_t mask = c->solve_cap - 1;
    uint64_t h = sig_hash ^ ((uint64_t)(uint32_t)frozen_index * 2654435761ULL);
    int32_t slot = (int32_t)(h & (uint64_t)mask);
    while (c->solve_ht[slot].used) {
        SolveCacheEntry *e = &c->solve_ht[slot];
        if (e->sig_hash == sig_hash && e->len == len && e->first_idx == first_idx &&
            e->last_idx == last_idx && e->frozen_index == frozen_index) {
            *out_ok = e->ok;
            *out_sl = e->slope;
            *out_ic = e->intercept;
            return 1;
        }
        slot = (slot + 1) & mask;
    }
    return 0;
}

static void solve_cache_insert(
    MaxTouchCache *c, uint64_t sig_hash, int32_t len, int32_t first_idx,
    int32_t last_idx, int32_t frozen_index, int32_t ok, double sl, double ic
) {
    if (!c || !c->solve_ht) return;
    if ((c->solve_count + 1) * 2 >= c->solve_cap) {
        solve_cache_rehash(c);
    }
    int32_t mask = c->solve_cap - 1;
    uint64_t h = sig_hash ^ ((uint64_t)(uint32_t)frozen_index * 2654435761ULL);
    int32_t slot = (int32_t)(h & (uint64_t)mask);
    while (c->solve_ht[slot].used) {
        SolveCacheEntry *e = &c->solve_ht[slot];
        if (e->sig_hash == sig_hash && e->len == len && e->first_idx == first_idx &&
            e->last_idx == last_idx && e->frozen_index == frozen_index) {
            return;
        }
        slot = (slot + 1) & mask;
    }
    c->solve_ht[slot].sig_hash = sig_hash;
    c->solve_ht[slot].len = len;
    c->solve_ht[slot].first_idx = first_idx;
    c->solve_ht[slot].last_idx = last_idx;
    c->solve_ht[slot].frozen_index = frozen_index;
    c->solve_ht[slot].used = 1;
    c->solve_ht[slot].ok = ok;
    c->solve_ht[slot].slope = sl;
    c->solve_ht[slot].intercept = ic;
    c->solve_count++;
}

int discover_and_solve_cached(
    void *cache_ptr,
    int32_t M,
    const int32_t *pool_indices,
    const double *pool_prices,
    const double *pool_body,
    const double *pool_tol,
    const double *pool_lo,
    const double *pool_hi,
    const double *pool_bc,
    const int32_t *pool_conf_at,
    const int32_t *pool_ord,
    const int32_t *pool_plus_months_ord,
    const double *pool_conf_atr,
    const double *low_arr,
    int32_t N_bars,
    const double *b_top,
    const double *wick_caps,
    const double *bar_floor,
    int32_t min_gap,
    int32_t min_tests,
    int32_t min_span_months,
    int32_t min_span_days,
    int has_interior_bounds,
    double interior_pos_min,
    double interior_pos_max,
    double min_departure_atr,
    double min_gap_span_ratio,
    int use_annualized_slope,
    double max_annual_decline,
    double max_annual_rise,
    double max_cumulative_decline,
    double max_cumulative_rise,
    double max_decline,
    double max_rise,
    double tick_size,
    double max_touch_gap_ratio,
    double *out_pair_min_low,
    int32_t *out_set_offsets,
    int32_t *out_set_indices,
    int32_t max_sets,
    int32_t max_total_indices,
    int32_t max_out,
    int32_t *out_cand_offsets,
    int32_t *out_cand_lengths,
    int32_t *out_frozen_indices,
    double *out_slopes,
    double *out_intercepts,
    int32_t *out_n_sets
) {
    MaxTouchCache *cache = (MaxTouchCache *)cache_ptr;
    if (M < min_tests || M <= 0) {
        *out_n_sets = 0;
        return 0;
    }

    double *adj_min = (double *)malloc((size_t)M * sizeof(double));
    int32_t *match_pos = (int32_t *)malloc((size_t)M * sizeof(int32_t));
    int32_t *grouped_pos = (int32_t *)malloc((size_t)M * sizeof(int32_t));
    int32_t *sig_buf = (int32_t *)malloc((size_t)M * sizeof(int32_t));
    if (!adj_min || !match_pos || !grouped_pos || !sig_buf) {
        free(adj_min); free(match_pos); free(grouped_pos); free(sig_buf);
        return -1;
    }

    for (int32_t k = 0; k < M - 1; ++k) {
        int32_t seg_lo = pool_indices[k] + 1;
        int32_t seg_hi = pool_indices[k + 1];
        if (seg_lo < 0) seg_lo = 0;
        if (seg_hi > N_bars) seg_hi = N_bars;
        double m = INFINITY;
        for (int32_t j = seg_lo; j < seg_hi; ++j) {
            double v = low_arr[j];
            if (!isnan(v) && v < m) m = v;
        }
        adj_min[k] = m;
    }

    for (int32_t i = 0; i < M * M; ++i) out_pair_min_low[i] = INFINITY;
    for (int32_t a = 0; a < M - 1; ++a) {
        double cur_min = adj_min[a];
        out_pair_min_low[a * M + (a + 1)] = cur_min;
        for (int32_t b = a + 2; b < M; ++b) {
            double nxt = adj_min[b - 1];
            if (nxt < cur_min) cur_min = nxt;
            int32_t idx_prev = pool_indices[b - 1];
            if (idx_prev >= 0 && idx_prev < N_bars) {
                double p_low = low_arr[idx_prev];
                if (!isnan(p_low) && p_low < cur_min) cur_min = p_low;
            }
            out_pair_min_low[a * M + b] = cur_min;
        }
    }

    int32_t max_idx = pool_indices[M - 1];
    int32_t *idx_to_pos = (int32_t *)malloc((size_t)(max_idx + 1) * sizeof(int32_t));
    if (!idx_to_pos) {
        free(adj_min); free(match_pos); free(grouped_pos); free(sig_buf);
        return -1;
    }
    for (int32_t i = 0; i <= max_idx; ++i) idx_to_pos[i] = -1;
    for (int32_t k = 0; k < M; ++k) idx_to_pos[pool_indices[k]] = k;

    int32_t ht_cap = 4096;
    while (ht_cap < max_sets * 2) ht_cap *= 2;
    SigEntry *ht = (SigEntry *)calloc((size_t)ht_cap, sizeof(SigEntry));
    if (!ht) {
        free(idx_to_pos); free(adj_min); free(match_pos); free(grouped_pos); free(sig_buf);
        return -1;
    }
    int32_t ht_mask = ht_cap - 1;
    int32_t n_sets = 0;
    int32_t n_indices = 0;
    out_set_offsets[0] = 0;

    for (int32_t left_pos = 0; left_pos < M; ++left_pos) {
        int32_t left_idx = pool_indices[left_pos];
        int32_t left_ord = pool_ord[left_pos];
        double l_hi_v = pool_hi[left_pos];
        double l_p_v = pool_prices[left_pos];
        double l_lo_v = pool_lo[left_pos];
        double l_bc_v = pool_bc[left_pos];

        for (int32_t right_pos = left_pos + 1; right_pos < M; ++right_pos) {
            int32_t right_idx = pool_indices[right_pos];
            int32_t span_x = right_idx - left_idx;
            if (span_x < min_gap) continue;

            double r_min = 0.0, r_max = 0.0;
            compute_slope_bounds(
                left_ord, pool_ord[right_pos],
                use_annualized_slope,
                max_annual_decline, max_annual_rise,
                max_cumulative_decline, max_cumulative_rise,
                max_decline, max_rise,
                &r_min, &r_max
            );

            double r_hi_v = pool_hi[right_pos];
            double r_p_v = pool_prices[right_pos];
            double r_lo_v = pool_lo[right_pos];
            double r_bc_v = pool_bc[right_pos];

            double raw_l[11], raw_r[11];
            int n_raw = 5;
            raw_l[0] = l_p_v;  raw_r[0] = r_p_v;
            raw_l[1] = l_lo_v; raw_r[1] = r_lo_v;
            raw_l[2] = l_hi_v; raw_r[2] = r_lo_v;
            raw_l[3] = l_lo_v; raw_r[3] = r_hi_v;
            raw_l[4] = l_bc_v; raw_r[4] = r_bc_v;
            if (right_pos == M - 1) {
                raw_l[5]  = l_p_v;  raw_r[5]  = l_p_v;
                raw_l[6]  = l_p_v;  raw_r[6]  = l_p_v * (1.0 + r_min);
                raw_l[7]  = l_p_v;  raw_r[7]  = l_p_v * (1.0 + r_max);
                raw_l[8]  = l_lo_v; raw_r[8]  = l_lo_v;
                raw_l[9]  = l_lo_v; raw_r[9]  = l_lo_v * (1.0 + r_min);
                raw_l[10] = l_lo_v; raw_r[10] = l_lo_v * (1.0 + r_max);
                n_raw = 11;
            }

            int64_t seen_l[11], seen_r[11];
            int n_seen = 0;

            for (int rp = 0; rp < n_raw; ++rp) {
                double lp_v = raw_l[rp];
                double rp_v = raw_r[rp];
                if (lp_v <= 0.0 || rp_v <= 0.0) continue;
                double rel_chg = (rp_v - lp_v) / lp_v;
                if (rel_chg < r_min - 1e-12 || rel_chg > r_max + 1e-12) continue;

                int64_t kl = llround(lp_v * 1e6);
                int64_t kr = llround(rp_v * 1e6);
                int dup_val = 0;
                for (int s = 0; s < n_seen; ++s) {
                    if (seen_l[s] == kl && seen_r[s] == kr) { dup_val = 1; break; }
                }
                if (dup_val) continue;
                seen_l[n_seen] = kl;
                seen_r[n_seen] = kr;
                n_seen++;

                double slope = (rp_v - lp_v) / (double)span_x;
                double intercept = lp_v - slope * (double)left_idx;

                int32_t m_cnt = 0;
                for (int32_t pos = left_pos; pos < M; ++pos) {
                    double line_v = slope * (double)pool_indices[pos] + intercept;
                    if (line_v >= pool_lo[pos] - 1e-12 && line_v <= pool_hi[pos] + 1e-12) {
                        match_pos[m_cnt++] = pos;
                    }
                }
                if (m_cnt < min_tests) continue;

                int32_t first_pos = match_pos[0];
                int32_t last_pos = match_pos[m_cnt - 1];
                int span_ok = (min_span_months > 0)
                    ? (pool_ord[last_pos] >= pool_plus_months_ord[first_pos])
                    : ((pool_ord[last_pos] - pool_ord[first_pos]) >= min_span_days);
                if (!span_ok) continue;

                int32_t eff_gap = min_gap;
                if (min_gap_span_ratio > 0.0) {
                    int32_t rel_gap = (int32_t)(min_gap_span_ratio * (double)(pool_indices[last_pos] - pool_indices[first_pos]));
                    if (rel_gap > eff_gap) eff_gap = rel_gap;
                }
                int32_t g_cnt = 0;
                for (int32_t k = 0; k < m_cnt; ++k) {
                    int32_t pos = match_pos[k];
                    if (g_cnt > 0) {
                        int32_t prev_pos = grouped_pos[g_cnt - 1];
                        if (pool_indices[pos] - pool_indices[prev_pos] < eff_gap) continue;
                        double between_low = out_pair_min_low[prev_pos * M + pos];
                        if (!isfinite(between_low)) continue;
                        double y_prev = slope * (double)pool_indices[prev_pos] + intercept;
                        double y_cur = slope * (double)pool_indices[pos] + intercept;
                        double y_min = y_prev < y_cur ? y_prev : y_cur;
                        double departure = y_min - between_low;
                        double prev_atr = isfinite(pool_conf_atr[prev_pos]) ? pool_conf_atr[prev_pos] : 0.0;
                        double cur_atr = isfinite(pool_conf_atr[pos]) ? pool_conf_atr[pos] : 0.0;
                        double ref_atr = prev_atr > cur_atr ? prev_atr : cur_atr;
                        if (ref_atr <= 0.0 || departure < min_departure_atr * ref_atr) continue;
                    }
                    grouped_pos[g_cnt++] = pos;
                }
                if (g_cnt < min_tests) continue;

                for (int32_t k = 0; k < g_cnt; ++k) sig_buf[k] = pool_indices[grouped_pos[k]];
                uint64_t h = hash_int32_tuple(sig_buf, g_cnt);
                if (h == 0) h = 1;
                int32_t slot = (int32_t)(h & (uint64_t)ht_mask);
                int found = 0;
                while (ht[slot].hash != 0) {
                    if (ht[slot].hash == h && ht[slot].len == g_cnt &&
                        memcmp(out_set_indices + ht[slot].offset, sig_buf, (size_t)g_cnt * sizeof(int32_t)) == 0) {
                        found = 1;
                        break;
                    }
                    slot = (slot + 1) & ht_mask;
                }
                if (found) continue;
                if (n_sets >= max_sets || n_indices + g_cnt > max_total_indices) {
                    free(ht); free(idx_to_pos); free(adj_min); free(match_pos);
                    free(grouped_pos); free(sig_buf);
                    return -2;
                }
                ht[slot].hash = h;
                ht[slot].offset = n_indices;
                ht[slot].len = g_cnt;
                memcpy(out_set_indices + n_indices, sig_buf, (size_t)g_cnt * sizeof(int32_t));
                n_indices += g_cnt;
                n_sets++;
                out_set_offsets[n_sets] = n_indices;
            }
        }
    }

    free(ht);
    free(adj_min);
    free(match_pos);
    free(grouped_pos);
    free(sig_buf);

    *out_n_sets = n_sets;
    if (n_sets <= 0) {
        free(idx_to_pos);
        return 0;
    }

    SetDesc *descs = (SetDesc *)malloc((size_t)n_sets * sizeof(SetDesc));
    int32_t *feas_ids = (int32_t *)malloc((size_t)n_sets * sizeof(int32_t));
    int32_t *xs = (int32_t *)malloc((size_t)M * sizeof(int32_t));
    double *highs = (double *)malloc((size_t)M * sizeof(double));
    double *lowers = (double *)malloc((size_t)M * sizeof(double));
    double *uppers = (double *)malloc((size_t)M * sizeof(double));
    double *tols = (double *)malloc((size_t)M * sizeof(double));
    if (!descs || !feas_ids || !xs || !highs || !lowers || !uppers || !tols) {
        free(idx_to_pos); free(descs); free(feas_ids);
        free(xs); free(highs); free(lowers); free(uppers); free(tols);
        return -1;
    }

    for (int32_t s = 0; s < n_sets; ++s) {
        int32_t off = out_set_offsets[s];
        int32_t ln = out_set_offsets[s + 1] - off;
        descs[s].offset = off;
        descs[s].len = ln;
        descs[s].first_idx = out_set_indices[off];
        descs[s].last_idx = out_set_indices[off + ln - 1];
    }
    qsort(descs, (size_t)n_sets, sizeof(SetDesc), cmp_set_desc);

    int32_t n_feas = 0;
    int32_t n_out = 0;
    for (int32_t ds = 0; ds < n_sets; ++ds) {
        int32_t off = descs[ds].offset;
        int32_t ln = descs[ds].len;
        const int32_t *sig = out_set_indices + off;

        int dominated = 0;
        for (int32_t f = 0; f < n_feas; ++f) {
            int32_t f_ds = feas_ids[f];
            if (is_strict_subset_sorted(sig, ln, out_set_indices + descs[f_ds].offset, descs[f_ds].len)) {
                dominated = 1;
                break;
            }
        }
        if (dominated) continue;

        int32_t first_pos = idx_to_pos[sig[0]];
        int32_t last_pos = idx_to_pos[sig[ln - 1]];
        int32_t first_ord = pool_ord[first_pos];
        int32_t last_ord = pool_ord[last_pos];
        int32_t touch_span_days = last_ord - first_ord;
        if (touch_span_days <= 0) continue;
        if (min_span_months > 0) {
            if (last_ord < pool_plus_months_ord[first_pos]) continue;
        } else if (touch_span_days < min_span_days) {
            continue;
        }

        if (has_interior_bounds) {
            int interior_ok = 0;
            for (int32_t k = 1; k < ln - 1; ++k) {
                int32_t kp = idx_to_pos[sig[k]];
                double u = (double)(pool_ord[kp] - first_ord) / (double)touch_span_days;
                if (u >= interior_pos_min - 1e-9 && u <= interior_pos_max + 1e-9 &&
                    (interior_pos_max < 1.0 - 1e-9 || u < 1.0 - 1e-9)) {
                    interior_ok = 1;
                    break;
                }
            }
            if (!interior_ok) continue;
        }

        if (max_touch_gap_ratio < 1.0 - 1e-9) {
            int32_t max_gap_days = 0;
            for (int32_t k = 1; k < ln; ++k) {
                int32_t g = pool_ord[idx_to_pos[sig[k]]] - pool_ord[idx_to_pos[sig[k - 1]]];
                if (g > max_gap_days) max_gap_days = g;
            }
            if ((double)max_gap_days / (double)touch_span_days > max_touch_gap_ratio + 1e-9) {
                continue;
            }
        }

        int32_t frozen_index = -1;
        for (int32_t k = 0; k < ln; ++k) {
            int32_t ca = pool_conf_at[idx_to_pos[sig[k]]];
            if (ca > frozen_index) frozen_index = ca;
        }

        uint64_t sh = hash_int32_tuple(sig, ln);
        int32_t cached_ok = 0;
        double sl = 0.0, ic = 0.0;
        if (!solve_cache_lookup(cache, sh, ln, sig[0], sig[ln - 1], frozen_index, &cached_ok, &sl, &ic)) {
            for (int32_t k = 0; k < ln; ++k) {
                int32_t kp = idx_to_pos[sig[k]];
                int32_t x = pool_indices[kp];
                double hi = pool_prices[kp];
                double tol = pool_tol[kp];
                xs[k] = x;
                highs[k] = hi;
                tols[k] = tol;
                double bt = isfinite(b_top[x]) ? b_top[x] - tol : hi - tol;
                double wc = hi - wick_caps[x];
                lowers[k] = bt > wc ? bt : wc;
                uppers[k] = hi + tol;
            }
            double r_min = 0.0, r_max = 0.0;
            compute_slope_bounds(
                first_ord, last_ord, use_annualized_slope,
                max_annual_decline, max_annual_rise,
                max_cumulative_decline, max_cumulative_rise,
                max_decline, max_rise, &r_min, &r_max
            );
            double alpha_min = 1.0 + r_min;
            if (alpha_min < 1e-6) alpha_min = 1e-6;
            double alpha_max = 1.0 + r_max;
            cached_ok = solve_high_tip_cutting_plane(
                ln, xs, highs, lowers, uppers, tols,
                alpha_min, alpha_max, tick_size, bar_floor, frozen_index,
                &sl, &ic
            );
            solve_cache_insert(cache, sh, ln, sig[0], sig[ln - 1], frozen_index, cached_ok, sl, ic);
        }
        if (!cached_ok) continue;

        if (n_out >= max_out) {
            free(idx_to_pos); free(descs); free(feas_ids);
            free(xs); free(highs); free(lowers); free(uppers); free(tols);
            return -2;
        }
        feas_ids[n_feas++] = ds;
        out_cand_offsets[n_out] = off;
        out_cand_lengths[n_out] = ln;
        out_frozen_indices[n_out] = frozen_index;
        out_slopes[n_out] = sl;
        out_intercepts[n_out] = ic;
        n_out++;
    }

    free(idx_to_pos);
    free(descs);
    free(feas_ids);
    free(xs);
    free(highs);
    free(lowers);
    free(uppers);
    free(tols);
    return n_out;
}

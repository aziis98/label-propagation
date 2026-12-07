#include <algorithm>
#include <cstdint>
#include <random>
#include <vector>

extern "C" {

// Run S absorbing random walks from each unlabeled node in U_idx until hitting
// any labeled node (label[v] >= 0). Writes the count of hits on class 1 into
// out_hits_c1[k] for each k in [0, n_U).
//
// Transition graph is passed in CSR format with cumulative probabilities:
//   row_ptr[v] .. row_ptr[v+1] indexes into col_idx[] and cdf[] (last entry = 1.0).
void mc_estimate_harmonic(
    int n_nodes,
    const int* row_ptr,
    const int* col_idx,
    const double* cdf,
    const int* labels,     // -1 for unlabeled, 0 or 1 for labeled
    const int* U_idx,
    int n_U,
    int n_walks,
    int max_steps,
    uint64_t seed,
    int* out_hits_c1
) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> unif(0.0, 1.0);

    for (int k = 0; k < n_U; ++k) {
        int start = U_idx[k];
        int hits1 = 0;

        for (int w = 0; w < n_walks; ++w) {
            int cur = start;
            for (int step = 0; step < max_steps; ++step) {
                int lbl = labels[cur];
                if (lbl >= 0) {
                    hits1 += lbl;
                    break;
                }
                int lo = row_ptr[cur];
                int hi = row_ptr[cur + 1];
                if (lo >= hi) {
                    break;
                }
                double r = unif(rng);
                // Binary search in cdf[lo..hi)
                const double* it = std::lower_bound(cdf + lo, cdf + hi, r);
                int idx = static_cast<int>(it - cdf);
                if (idx >= hi) {
                    idx = hi - 1;
                }
                cur = col_idx[idx];
            }
        }
        out_hits_c1[k] = hits1;
    }
}

// Simulate n_walks full trajectories starting from start_node until hitting a
// labeled node (or max_steps). Writes node IDs into out_paths (size n_walks * max_steps),
// actual path length into out_lengths[w], and hit label into out_hit_label[w].
void mc_sample_trajectories(
    int n_nodes,
    const int* row_ptr,
    const int* col_idx,
    const double* cdf,
    const int* labels,
    int start_node,
    int n_walks,
    int max_steps,
    uint64_t seed,
    int* out_paths,
    int* out_lengths,
    int* out_hit_label
) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> unif(0.0, 1.0);

    for (int w = 0; w < n_walks; ++w) {
        int* path = out_paths + static_cast<size_t>(w) * max_steps;
        int cur = start_node;
        int len = 0;
        int hit = -1;

        for (int step = 0; step < max_steps; ++step) {
            path[len++] = cur;
            int lbl = labels[cur];
            if (lbl >= 0) {
                hit = lbl;
                break;
            }
            int lo = row_ptr[cur];
            int hi = row_ptr[cur + 1];
            if (lo >= hi) {
                break;
            }
            double r = unif(rng);
            const double* it = std::lower_bound(cdf + lo, cdf + hi, r);
            int idx = static_cast<int>(it - cdf);
            if (idx >= hi) {
                idx = hi - 1;
            }
            cur = col_idx[idx];
        }
        out_lengths[w] = len;
        out_hit_label[w] = hit;
    }
}

}  // extern "C"

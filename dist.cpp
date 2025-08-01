#include <iostream>
#include <vector>
#include <cmath>
#include <numeric>
#include <omp.h>
#include <random>
#include <chrono>
#include <string>
#include <fstream>
#include <algorithm>
#include <iomanip>
#include <unordered_set>

using DenseMatrix = std::vector<double>;
using Vector = std::vector<double>;

double now_seconds() {
    using clock = std::chrono::high_resolution_clock;
    return std::chrono::duration<double>(std::chrono::high_resolution_clock::now().time_since_epoch()).count();
}

class Timer {
public:
    Timer(const std::string& label = "") : label(label), start(std::chrono::high_resolution_clock::now()) {}
    ~Timer() {
        auto end = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double> diff = end - start;
        std::cout << label << "Elapsed time: " << diff.count() << " s\n";
    }
private:
    std::string label;
    std::chrono::high_resolution_clock::time_point start;
};

int index_2d(int i, int j, int ny) {
    return i * ny + j;
}

DenseMatrix generate_curl_curl_dense_2d(int nx, int ny) {
    int N = nx * ny;
    DenseMatrix A(N * N, 0.0);
    for (int i = 0; i < nx; ++i) {
        for (int j = 0; j < ny; ++j) {
            int row = index_2d(i, j, ny);
            A[row * N + row] = 4.0;
            if (i > 0) A[row * N + index_2d(i - 1, j, ny)] = -1.0;
            if (i < nx - 1) A[row * N + index_2d(i + 1, j, ny)] = -1.0;
            if (j > 0) A[row * N + index_2d(i, j - 1, ny)] = -1.0;
            if (j < ny - 1) A[row * N + index_2d(i, j + 1, ny)] = -1.0;
        }
    }
    return A;
}

void compute_residual(const DenseMatrix& A, const Vector& x, const Vector& b, Vector& r, int N) {
    #pragma omp parallel for
    for (int i = 0; i < N; ++i) {
        double Ax = 0.0;
        for (int j = 0; j < N; ++j)
            Ax += A[i * N + j] * x[j];
        r[i] = b[i] - Ax;
    }
}

double residual_norm(const DenseMatrix& A, const Vector& x, const Vector& b, int N) {
    Vector r(N);
    compute_residual(A, x, b, r, N);
    double norm = std::sqrt(std::inner_product(r.begin(), r.end(), r.begin(), 0.0));
    double bnorm = std::sqrt(std::inner_product(b.begin(), b.end(), b.begin(), 0.0));
    return norm / bnorm;
}

void block_residual_guided_solver(const DenseMatrix& A, Vector& x, const Vector& b, int N,
                                  double tol, int max_iter, std::vector<double>& residuals, int block_size) {
    const double omega = 1.0;  // Over-relaxation factor

    Vector residual(N, 0.0);
    std::vector<omp_lock_t> row_locks(N);
    for (int i = 0; i < N; ++i)
        omp_init_lock(&row_locks[i]);

    compute_residual(A, x, b, residual, N);
    double b_norm = std::sqrt(std::inner_product(b.begin(), b.end(), b.begin(), 0.0));
    double rel_res = 1.0;
    int iter = 0;

    int num_blocks = (N + block_size - 1) / block_size;
    int max_threads = omp_get_max_threads();
    std::vector<std::mt19937> rngs(max_threads);
    for (int i = 0; i < max_threads; ++i)
        rngs[i].seed(i + 12345);

    while (rel_res > tol && iter < max_iter) {
        // Step 1: Compute residual norm per block
        std::vector<std::pair<double, int>> block_residuals(num_blocks);
        for (int blk = 0; blk < num_blocks; ++blk) {
            double sum_sq = 0.0;
            for (int i = 0; i < block_size && blk * block_size + i < N; ++i) {
                int row = blk * block_size + i;
                sum_sq += residual[row] * residual[row];
            }
            block_residuals[blk] = std::make_pair(sum_sq, blk);
        }

        // Step 2: Sort and select top-K blocks
        int top_k = num_blocks / 2;  // e.g., top 50% of blocks
        std::partial_sort(block_residuals.begin(), block_residuals.begin() + top_k, block_residuals.end(),
                          std::greater<std::pair<double, int>>());

        std::vector<int> top_blocks(top_k);
        for (int i = 0; i < top_k; ++i)
            top_blocks[i] = block_residuals[i].second;

        // Step 3: Parallel block updates
        #pragma omp parallel
        {
            int tid = omp_get_thread_num();
            auto& gen = rngs[tid];
            std::shuffle(top_blocks.begin(), top_blocks.end(), gen);

            std::unordered_set<int> visited;

            for (int blk : top_blocks) {
                if (!visited.insert(blk).second) continue;

                int base_row = blk * block_size;

                // Try to acquire all locks
                bool all_locked = true;
                for (int i = 0; i < block_size && base_row + i < N; ++i) {
                    if (!omp_test_lock(&row_locks[base_row + i])) {
                        for (int j = 0; j < i; ++j)
                            omp_unset_lock(&row_locks[base_row + j]);
                        all_locked = false;
                        break;
                    }
                }

                if (!all_locked)
                    continue;

                // Perform block update
                for (int i = 0; i < block_size && base_row + i < N; ++i) {
                    int row = base_row + i;
                    double sum = 0.0;
                    for (int j = 0; j < N; ++j)
                        if (j != row)
                            sum += A[row * N + j] * x[j];

                    double new_x = (b[row] - sum) / A[row * N + row];
                    x[row] += omega * (new_x - x[row]);
                }

                for (int i = 0; i < block_size && base_row + i < N; ++i)
                    omp_unset_lock(&row_locks[base_row + i]);
            }

            #pragma omp barrier
            #pragma omp single
            {
                compute_residual(A, x, b, residual, N);
                double res_norm = std::sqrt(std::inner_product(residual.begin(), residual.end(), residual.begin(), 0.0));
                rel_res = res_norm / b_norm;
                residuals.push_back(rel_res);
                ++iter;
            }
        }  // end parallel
    }

    for (auto& lock : row_locks)
        omp_destroy_lock(&lock);
}

void write_residuals_to_csv(const std::string& filename, const std::vector<double>& async) {
    std::ofstream file(filename);
    file << "iteration,async_non_uniform\n";
    size_t max_len = async.size();
    for (size_t i = 0; i < max_len; ++i) {
        file << i << ",";
        file << (i < async.size() ? std::to_string(async[i]) : "") << "\n";
    }
    file.close();
}


int main() {
    // Fixed problem size
    int nx = 50;
    int ny = 50;
    int N = nx * ny;

    // Fixed number of threads
    int num_threads = 4;
    omp_set_num_threads(num_threads);

    double tol = 1e-6;
    int max_iter = 10000;
    DenseMatrix A = generate_curl_curl_dense_2d(nx, ny);
    Vector x(N, 0.0);
    Vector b(N, 1.0);
    std::vector<double> residuals;

    std::cout << "Problem size: " << nx << " x " << ny << " = " << N << "\n";

    Timer total_timer("Total Solver Time: ");
    block_residual_guided_solver(A, x, b, N, tol, max_iter, residuals, 8);

    double final_res = residual_norm(A, x, b, N);
    write_residuals_to_csv("non_uniform_conv.csv", residuals); 
    return 0;
}


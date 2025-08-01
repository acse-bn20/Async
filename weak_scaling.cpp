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

using DenseMatrix = std::vector<double>;
using Vector = std::vector<double>;

double now_seconds() {
    using clock = std::chrono::high_resolution_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

// ===== Timer Class =====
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

// ===== Matrix Assembly =====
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

// ===== Residual Calculation =====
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

// ===== Solvers =====
void jacobi_solver(const DenseMatrix& A, Vector& x, const Vector& b, int N, double tol, int max_iter, std::vector<double>& residuals) {
    Vector x_new(N, 0.0);
    for (int iter = 0; iter < max_iter; ++iter) {
        for (int i = 0; i < N; ++i) {
            double sum = 0.0;
            for (int j = 0; j < N; ++j)
                if (j != i)
                    sum += A[i * N + j] * x[j];
            x_new[i] = (b[i] - sum) / A[i * N + i];
        }
        x = x_new;
        double res = residual_norm(A, x, b, N);
        residuals.push_back(res);
        if (res < tol) break;
    }
}

void gauss_seidel_solver(const DenseMatrix& A, Vector& x, const Vector& b, int N, double tol, int max_iter, std::vector<double>& residuals) {
    for (int iter = 0; iter < max_iter; ++iter) {
        for (int i = 0; i < N; ++i) {
            double sum = 0.0;
            for (int j = 0; j < N; ++j)
                if (j != i)
                    sum += A[i * N + j] * x[j];
            x[i] = (b[i] - sum) / A[i * N + i];
        }
        double res = residual_norm(A, x, b, N);
        residuals.push_back(res);
        if (res < tol) break;
    }
}

/*
void residual_guided_solver(const DenseMatrix& A, Vector& x, const Vector& b, int N, double tol, int max_iter, std::vector<double>& residuals) {
    Vector residual(N, 0.0);
    std::vector<omp_lock_t> row_locks(N);
    for (int i = 0; i < N; ++i) omp_init_lock(&row_locks[i]);

    compute_residual(A, x, b, residual, N);
    double b_norm = std::sqrt(std::inner_product(b.begin(), b.end(), b.begin(), 0.0));

    int max_threads = omp_get_max_threads();
    std::vector<std::mt19937> rngs(max_threads);
    for (int i = 0; i < max_threads; ++i)
        rngs[i].seed(i + 12345);

    double rel_res = 1.0;
    int iter = 0;

    Timer async_timer("Residual-Guided Async Timer: ");

    while (rel_res > tol && iter < max_iter) {
        double total = 0.0;
        #pragma omp parallel
        {
            int tid = omp_get_thread_num();
            auto& gen = rngs[tid];
            Vector weights(N);

            #pragma omp for
            for (int i = 0; i < N; ++i)
                weights[i] = std::abs(residual[i]);

            #pragma omp for reduction(+:total)
            for (int i = 0; i < N; ++i)
                total += weights[i];

           /*
	    std::discrete_distribution<> dist(weights.begin(), weights.end());

            for (int k = 0; k < N; ++k) {
                int row = dist(gen);
                if (omp_test_lock(&row_locks[row])) {
                    double sum = 0.0;
                    for (int j = 0; j < N; ++j)
                        if (j != row)
                            sum += A[row * N + j] * x[j];
                    double new_x = (b[row] - sum) / A[row * N + row];
                    x[row] += (new_x - x[row]);
                    omp_unset_lock(&row_locks[row]);
                }
            } //Here
	    std::vector<int> indices(N);
	    std::iota(indices.begin(), indices.end(), 0);          // Fill 0, 1, ..., N-1
	    std::shuffle(indices.begin(), indices.end(), gen);     // Shuffle row order

	    for (int k = 0; k < N; ++k) {
            int row = indices[k];  // Deterministic for this thread
            if (omp_test_lock(&row_locks[row])) {
        	double sum = 0.0;
        	for (int j = 0; j < N; ++j)
            		if (j != row)
                		sum += A[row * N + j] * x[j];
        	double new_x = (b[row] - sum) / A[row * N + row];
        	x[row] += (new_x - x[row]);  // or with omega, x[row] += omega * (...)
        	omp_unset_lock(&row_locks[row]);
    		}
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
        }
    }

    for (auto& lock : row_locks)
        omp_destroy_lock(&lock);
}*/


void residual_guided_solver(const DenseMatrix& A, Vector& x, const Vector& b, int N,
                            double tol, int max_iter, std::vector<double>& residuals) {
    const int block_size = 16;
    const double omega = 1.0;  // Over-relaxation factor

    Vector residual(N, 0.0);
    std::vector<omp_lock_t> row_locks(N);
    for (int i = 0; i < N; ++i) omp_init_lock(&row_locks[i]);

    compute_residual(A, x, b, residual, N);
    double b_norm = std::sqrt(std::inner_product(b.begin(), b.end(), b.begin(), 0.0));
    double rel_res = 1.0;
    int iter = 0;

    int max_threads = omp_get_max_threads();
    std::vector<std::mt19937> rngs(max_threads);
    for (int i = 0; i < max_threads; ++i)
        rngs[i].seed(i + 12345);

    Timer async_timer("Residual-Guided Async Timer (Blocked): ");

    while (rel_res > tol && iter < max_iter) {
        #pragma omp parallel
        {
            int tid = omp_get_thread_num();
            auto& gen = rngs[tid];

            // === Shuffle block indices ===
            int num_blocks = (N + block_size - 1) / block_size;
            std::vector<int> block_ids(num_blocks);
            std::iota(block_ids.begin(), block_ids.end(), 0);
            std::shuffle(block_ids.begin(), block_ids.end(), gen);

            for (int blk : block_ids) {
                int base_row = blk * block_size;

                // Attempt to lock all rows in the block
                bool all_locked = true;
                for (int i = 0; i < block_size && base_row + i < N; ++i) {
                    if (!omp_test_lock(&row_locks[base_row + i])) {
                        // Unlock all previously locked rows in this block
                        for (int j = 0; j < i; ++j)
                            omp_unset_lock(&row_locks[base_row + j]);
                        all_locked = false;
                        break;
                    }
                }

                if (!all_locked) continue;

                // Update all rows in the locked block
                for (int i = 0; i < block_size && base_row + i < N; ++i) {
                    int row = base_row + i;
                    double sum = 0.0;
                    for (int j = 0; j < N; ++j)
                        if (j != row)
                            sum += A[row * N + j] * x[j];
                    double new_x = (b[row] - sum) / A[row * N + row];
                    x[row] += omega * (new_x - x[row]);  // over-relaxed update
                }

                // Release locks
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
        }
    }

    for (auto& lock : row_locks)
        omp_destroy_lock(&lock);
}

void precond_residual_guided_solver(const DenseMatrix& A, Vector& x, const Vector& b, int N,
                            double tol, int max_iter, std::vector<double>& residuals) {
    const int block_size = 8;
    const double omega = 1.0;  // Over-relaxation factor
    const double precondition_prob = 0.5;  // 50% chance to apply approximate inverse

    Vector residual(N, 0.0);
    std::vector<omp_lock_t> row_locks(N);
    for (int i = 0; i < N; ++i) omp_init_lock(&row_locks[i]);

    compute_residual(A, x, b, residual, N);
    double b_norm = std::sqrt(std::inner_product(b.begin(), b.end(), b.begin(), 0.0));
    double rel_res = 1.0;
    int iter = 0;

    int max_threads = omp_get_max_threads();
    std::vector<std::mt19937> rngs(max_threads);
    for (int i = 0; i < max_threads; ++i)
        rngs[i].seed(i + 12345);

    Timer async_timer("Residual-Guided Async Timer (Blocked): ");

    while (rel_res > tol && iter < max_iter) {
        #pragma omp parallel
        {
            int tid = omp_get_thread_num();
            auto& gen = rngs[tid];
            std::uniform_real_distribution<> dist(0.0, 1.0);

            // === Shuffle block indices ===
            int num_blocks = (N + block_size - 1) / block_size;
            std::vector<int> block_ids(num_blocks);
            std::iota(block_ids.begin(), block_ids.end(), 0);
            std::shuffle(block_ids.begin(), block_ids.end(), gen);

            for (int blk : block_ids) {
                int base_row = blk * block_size;

                // Attempt to lock all rows in the block
                bool all_locked = true;
                for (int i = 0; i < block_size && base_row + i < N; ++i) {
                    if (!omp_test_lock(&row_locks[base_row + i])) {
                        // Unlock all previously locked rows in this block
                        for (int j = 0; j < i; ++j)
                            omp_unset_lock(&row_locks[base_row + j]);
                        all_locked = false; break;
                    }
                }

                if (!all_locked) continue;

                // Check if we apply the approximate inverse to this block
                bool apply_preconditioner = (dist(gen) < precondition_prob);

                // Update all rows in the locked block
                for (int i = 0; i < block_size && base_row + i < N; ++i) {
                    int row = base_row + i;
                    double sum = 0.0;
                    for (int j = 0; j < N; ++j)
                        if (j != row)
                            sum += A[row * N + j] * x[j];
                    double new_x = (b[row] - sum) / A[row * N + row];

                    if (apply_preconditioner) {
                        // Apply approximate inverse via scaled update
                        // Lightweight preconditioner: simply scale the update more aggressively
                        x[row] += omega * 1.5 * (new_x - x[row]);  // heuristic over-relaxation
                    } else {
                        // Standard update
                        x[row] += omega * (new_x - x[row]);
                    }
                }

                // Release locks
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
        }
    }

    for (auto& lock : row_locks)
        omp_destroy_lock(&lock);
}

void benchmark_async_solver()
{
    /* ----- 1.  build a fixed test problem (20×20) ----- */
    int nx = 100, ny = 100;
    int N   = nx * ny;
    DenseMatrix A = generate_curl_curl_dense_2d(nx, ny);
    Vector      b(N, 1.0);

    /* ----- 2.  thread sweep ----- */
    int max_threads = omp_get_max_threads();
    std::vector<int> thread_list = {1,2,4,8,16,32};
    for (int t = 1; t <= max_threads; t <<= 1)  // 1,2,4,8,...
        thread_list.push_back(t);
    if (thread_list.back() != max_threads)       // ensure we test the full core count
        thread_list.push_back(max_threads);

    std::ofstream csv("scaling_async.csv");
    csv << "Threads,Time(s),Iterations,FinalResidual\n";
    std::cout << "\n=== Strong-scaling test of residual_guided_solver ===\n";

    for (int nth : thread_list)
    {
        omp_set_num_threads(nth);

        Vector x(N, 0.0);
        std::vector<double> residuals;   // collects residual norm each outer iteration
	const double tol = 1e-6;
        const int    max_iter = 10000;

        double t0 = now_seconds();
        residual_guided_solver(A, x, b, N, tol, max_iter, residuals);
        double t1 = now_seconds();

        double final_res = residuals.empty() ? 0.0 :residuals.back();
        int    its       = static_cast<int>(residuals.size());

        csv << nth << ',' << std::setprecision(6) << std::fixed
            << (t1 - t0) << ',' << its << ',' << final_res << '\n';

        std::cout << "Threads: " << std::setw(2) << nth
                  << " | time = " << std::setw(8) << std::fixed << std::setprecision(4) << (t1 - t0) << " s"
                  << " | iters = " << its
                  << " | final rel-res = " << final_res << '\n';
    }

    csv.close();
    std::cout << "Results written to scaling_async.csv\n";
}


// ===== Residual Export =====
void write_residuals_to_csv(const std::string& filename,
                            const std::vector<double>& jacobi,
                            const std::vector<double>& gs,
                            const std::vector<double>& async) {
    std::ofstream file(filename);
    file << "iteration,jacobi,gs,async\n";
    size_t max_len = std::max({jacobi.size(), gs.size(), async.size()});
    for (size_t i = 0; i < max_len; ++i) {
        file << i << ",";
        file << (i < jacobi.size() ? std::to_string(jacobi[i]) : "") << ",";
        file << (i < gs.size() ? std::to_string(gs[i]) : "") << ",";
        file << (i < async.size() ? std::to_string(async[i]) : "") << "\n";
    }
    file.close();
}

// ===== Main Function =====
int main() {
    std::vector<int> thread_counts = {1, 2, 4, 8, 16, 32};
    double tol = 1e-6;
    int max_iter = 10000;

    int N_per_thread = 400; // Example: each thread handles 500 unknowns
    for (int num_threads : thread_counts) {
        omp_set_num_threads(num_threads);

        int total_N = N_per_thread * num_threads;

        // Set up a square grid
        int grid_size = static_cast<int>(std::sqrt(total_N));
        int nx = grid_size;
        int ny = grid_size;

        total_N = nx * ny; // Adjust to nearest perfect square

        DenseMatrix A = generate_curl_curl_dense_2d(nx, ny);
        Vector x(total_N, 0.0);
        Vector b(total_N, 1.0);
        std::vector<double> residuals;

        std::cout << "Running with " << num_threads << " threads and problem size " << nx << " x " << ny << " = " << total_N << std::endl;

        Timer total_timer("Total Solver Time: ");

        residual_guided_solver(A, x, b, total_N, tol, max_iter, residuals);

        double final_res = residual_norm(A, x, b, total_N);
        std::cout << "Threads: " << num_threads << " | Final relative residual: " << final_res << " | Iterations: " << residuals.size() << std::endl;
        std::cout << "======================================================" << std::endl;
    }

    return 0;
}


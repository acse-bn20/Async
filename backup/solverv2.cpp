#include <iostream>
#include <vector>
#include <cmath>
#include <numeric>
#include <omp.h>
#include <random>
#include <chrono>
#include <string>
#include <fstream>

using DenseMatrix = std::vector<double>;
using Vector = std::vector<double>;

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
void jacobi_solver(const DenseMatrix& A, Vector& x, const Vector& b, int N,
                   double tol = 1e-6, int max_iter = 10000,
                   std::vector<double>* log = nullptr)
{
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
        if (log) log->push_back(res);
        if (res < tol) break;
    }
}

void gauss_seidel_solver(const DenseMatrix& A, Vector& x, const Vector& b, int N,
                         double tol = 1e-6, int max_iter = 10000,
                         std::vector<double>* log = nullptr)
{
    for (int iter = 0; iter < max_iter; ++iter) {
        for (int i = 0; i < N; ++i) {
            double sum = 0.0;
            for (int j = 0; j < N; ++j)
                if (j != i)
                    sum += A[i * N + j] * x[j];
            x[i] = (b[i] - sum) / A[i * N + i];
        }
        double res = residual_norm(A, x, b, N);
        if (log) log->push_back(res);
        if (res < tol) break;
    }
}

void randomized_parallel_linear_solver(const DenseMatrix& A, Vector& x, const Vector& b, int N,
                                       double tol = 1e-6, int max_iter = 10000,
                                       std::vector<double>* log_ptr = nullptr)
{
    Vector residual(N, 0.0);
    compute_residual(A, x, b, residual, N);
    double b_norm = std::sqrt(std::inner_product(b.begin(), b.end(), b.begin(), 0.0));

    std::vector<omp_lock_t> row_locks(N);
    for (int i = 0; i < N; ++i)
        omp_init_lock(&row_locks[i]);

    std::mt19937 rng(42);  // Single RNG for single t sample
    double rel_res = 1.0;
    int iter = 0;

    while (rel_res > tol && iter < max_iter) {
        // Step 1: Compute residual weights
        Vector weights(N);
        double W = 0.0;
        for (int i = 0; i < N; ++i) {
            weights[i] = std::abs(residual[i]);
            W += weights[i];
        }

        if (W == 0.0) {
            std::cout << "Converged (zero residual norm)\n";
            break;
        }

        // Step 2: Sample target row t with probability proportional to |r_i|
        std::discrete_distribution<int> dist(weights.begin(), weights.end());
        int t = dist(rng);  // Single sample for the entire iteration

        // Step 3: Parallel sweep over rows (t + k) % N
        #pragma omp parallel for schedule(static)
        for (int k = 0; k < N; ++k) {
            int i = (t + k) % N;
            if (omp_test_lock(&row_locks[i])) {
                double sum = 0.0;
                for (int j = 0; j < N; ++j) {
                    if (j != i)
                        sum += A[i * N + j] * x[j];
                }
                x[i] = (b[i] - sum) / A[i * N + i];
                omp_unset_lock(&row_locks[i]);
            }
        }

        // Step 4: Recompute residual and relative norm
        compute_residual(A, x, b, residual, N);
        double res_norm = std::sqrt(std::inner_product(residual.begin(), residual.end(), residual.begin(), 0.0));
        rel_res = res_norm / b_norm;

        if (log_ptr)
            log_ptr->push_back(rel_res);

        ++iter;
    }

    for (auto& lock : row_locks)
        omp_destroy_lock(&lock);

    std::cout << "Final residual: " << rel_res << "\n";
    std::cout << "Converged in " << iter << " iterations.\n";
}

void pcg_solver(const DenseMatrix& A, Vector& x, const Vector& b, int N,
                double tol = 1e-6, int max_iter = 10000,
                std::vector<double>* log = nullptr)
{
    Vector r(N), z(N), p(N), Ap(N);
    compute_residual(A, x, b, r, N);

    Vector M_inv(N);
    for (int i = 0; i < N; ++i)
        M_inv[i] = 1.0 / A[i * N + i];

    for (int i = 0; i < N; ++i)
        z[i] = M_inv[i] * r[i];

    p = z;
    double rz_old = std::inner_product(r.begin(), r.end(), z.begin(), 0.0);
    double b_norm = std::sqrt(std::inner_product(b.begin(), b.end(), b.begin(), 0.0));

    for (int iter = 0; iter < max_iter; ++iter) {
        for (int i = 0; i < N; ++i) {
            Ap[i] = 0.0;
            for (int j = 0; j < N; ++j)
                Ap[i] += A[i * N + j] * p[j];
        }

        double alpha = rz_old / std::inner_product(p.begin(), p.end(), Ap.begin(), 0.0);
        for (int i = 0; i < N; ++i) {
            x[i] += alpha * p[i];
            r[i] -= alpha * Ap[i];
        }

        double r_norm = std::sqrt(std::inner_product(r.begin(), r.end(), r.begin(), 0.0));
        double rel_res = r_norm / b_norm;
        if (log) log->push_back(rel_res);
        if (rel_res < tol) break;

        for (int i = 0; i < N; ++i)
            z[i] = M_inv[i] * r[i];

        double rz_new = std::inner_product(r.begin(), r.end(), z.begin(), 0.0);
        double beta = rz_new / rz_old;
        rz_old = rz_new;

        for (int i = 0; i < N; ++i)
            p[i] = z[i] + beta * p[i];
    }
}

// ===== Main Function =====
int main() {
    int nx = 20, ny = 20;
    int N = nx * ny;

    DenseMatrix A = generate_curl_curl_dense_2d(nx, ny);
    Vector b(N, 1.0);
    using ResidualLog = std::vector<std::pair<std::string, std::vector<double>>>;
    ResidualLog residual_logs;

    std::cout << "\n=== Jacobi Solver ===\n";
    Vector x_jacobi(N, 0.0);
    residual_logs.emplace_back("Jacobi", std::vector<double>{});
    {
        Timer t("Jacobi: ");
        jacobi_solver(A, x_jacobi, b, N, 1e-6, 10000, &residual_logs.back().second);
    }

    std::cout << "\n=== Gauss-Seidel Solver ===\n";
    Vector x_gs(N, 0.0);
    residual_logs.emplace_back("Gauss-Seidel", std::vector<double>{});
    {
        Timer t("Gauss-Seidel: ");
        gauss_seidel_solver(A, x_gs, b, N, 1e-6, 10000, &residual_logs.back().second);
    }

    std::cout << "\n=== Preconditioned Conjugate Gradient (PCG) Solver ===\n";
    Vector x_pcg(N, 0.0);
    residual_logs.emplace_back("PCG", std::vector<double>{});
    {
        Timer t("PCG: ");
        pcg_solver(A, x_pcg, b, N, 1e-6, 10000, &residual_logs.back().second);
    }

    std::cout << "\n=== Residual-Guided GS Solver (Parallel) ===\n";
    Vector x_resgs(N, 0.0);
    residual_logs.emplace_back("Residual-GS", std::vector<double>{});
    {
        Timer t("Residual-Guided: ");
        randomized_parallel_linear_solver(A, x_resgs, b, N, 1e-6, 10000, &residual_logs.back().second);
    }

    // === Write convergence logs to CSV ===
    std::ofstream file("convergence_log.csv");
    if (file.is_open()) {
        for (size_t i = 0; i < residual_logs.size(); ++i) {
            file << residual_logs[i].first;
            if (i != residual_logs.size() - 1) file << ",";
        }
        file << "\n";

        size_t max_iters = 0;
        for (const auto& log : residual_logs)
            max_iters = std::max(max_iters, log.second.size());

        for (size_t i = 0; i < max_iters; ++i) {
            for (size_t j = 0; j < residual_logs.size(); ++j) {
                if (i < residual_logs[j].second.size())
                    file << residual_logs[j].second[i];
                if (j != residual_logs.size() - 1)
                    file << ",";
            }
            file << "\n";
        }

        file.close();
        std::cout << "Convergence data written to 'convergence_log.csv'.\n";
    } else {
        std::cerr << "Failed to open CSV file for writing.\n";
    }

    return 0;
}

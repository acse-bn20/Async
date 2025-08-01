#include <iostream>
#include <vector>
#include <cmath>
#include <numeric>
#include <omp.h>
#include <random>
#include <chrono>
#include <iostream>
#include <string>


using DenseMatrix = std::vector<double>;
using Vector = std::vector<double>;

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

void jacobi_solver(const DenseMatrix& A, Vector& x, const Vector& b, int N, double tol = 1e-6, int max_iter = 10000) {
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
        std::cout << "[Jacobi " << iter << "] Residual: " << res << "\n";
        if (res < tol) break;
    }
}

void gauss_seidel_solver(const DenseMatrix& A, Vector& x, const Vector& b, int N, double tol = 1e-6, int max_iter = 10000) {
    for (int iter = 0; iter < max_iter; ++iter) {
        for (int i = 0; i < N; ++i) {
            double sum = 0.0;
            for (int j = 0; j < N; ++j)
                if (j != i)
                    sum += A[i * N + j] * x[j];
            x[i] = (b[i] - sum) / A[i * N + i];
        }
        double res = residual_norm(A, x, b, N);
        std::cout << "[GS " << iter << "] Residual: " << res << "\n";
        if (res < tol) break;
    }
}

void residual_guided_solver(const DenseMatrix& A, Vector& x, const Vector& b, int N, double tol = 1e-6, int max_iter = 10000) {
    Vector residual(N, 0.0);
    std::vector<omp_lock_t> row_locks(N);
    for (int i = 0; i < N; ++i) omp_init_lock(&row_locks[i]);

    compute_residual(A, x, b, residual, N);
    double b_norm = std::sqrt(std::inner_product(b.begin(), b.end(), b.begin(), 0.0));

    int iter = 0;
    double rel_res = 1.0;

    while (rel_res > tol && iter < max_iter) {
        double total = 0.0;

        #pragma omp parallel
        {
            std::mt19937 gen(omp_get_thread_num() + iter * 1234);
            Vector weights(N);

            #pragma omp for
            for (int i = 0; i < N; ++i)
                weights[i] = std::abs(residual[i]);

            #pragma omp for reduction(+:total)
            for (int i = 0; i < N; ++i)
                total += weights[i];

            #pragma omp barrier
            #pragma omp single
            {
                if (total == 0.0) {
                    std::cout << "Converged (zero residual norm)\n";
                    iter = max_iter;
                }
            }

            #pragma omp barrier
            std::discrete_distribution<> dist(weights.begin(), weights.end());
            int target = dist(gen);

            for (int k = 0; k < N; ++k) {
                int row = (target + k) % N;
                if (omp_test_lock(&row_locks[row])) {
                    double sum = 0.0;
                    for (int j = 0; j < N; ++j)
                        if (j != row)
                            sum += A[row * N + j] * x[j];
                    double new_x = (b[row] - sum) / A[row * N + row];
                    x[row] += (new_x - x[row]);
                    omp_unset_lock(&row_locks[row]);
                }
            }

            #pragma omp barrier
            #pragma omp single
            {
                compute_residual(A, x, b, residual, N);
                double res_norm = std::sqrt(std::inner_product(residual.begin(), residual.end(), residual.begin(), 0.0));
                rel_res = res_norm / b_norm;
                std::cout << "[Residual-GS " << iter << "] Residual Norm: " << rel_res << "\n";
                ++iter;
            }

            #pragma omp barrier
        }
    }

    for (auto& lock : row_locks)
        omp_destroy_lock(&lock);

    std::cout << "Final residual: " << rel_res << "\n";
    std::cout << "Converged in " << iter << " iterations.\n";
}

int main() {
    int nx = 20, ny = 20;
    int N = nx * ny;

    DenseMatrix A = generate_curl_curl_dense_2d(nx, ny);
    Vector b(N, 1.0);

    // Jacobi
    Vector x_jacobi(N, 0.0);
    std::cout << "\n=== Jacobi Solver ===\n";
    {
    Timer t("Jacobi Solver: ");
    jacobi_solver(A, x_jacobi, b, N);
    }

    // Gauss-Seidel
    Vector x_gs(N, 0.0);
    {
    Timer t("GS: ");

    std::cout << "\n=== Gauss-Seidel Solver ===\n";
    gauss_seidel_solver(A, x_gs, b, N);
    }

    // Residual-guided
    Vector x_resgs(N, 0.0);
    std::cout << "\n=== Residual-Guided GS Solver (Parallel) ===\n";
    {
	    Timer t("Async: ");
    residual_guided_solver(A, x_resgs, b, N);
    }

    return 0;
}


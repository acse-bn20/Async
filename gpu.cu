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
#include <cuda_runtime.h>

using DenseMatrix = std::vector<double>;
using Vector = std::vector<double>;

double now_seconds() {
    using clock = std::chrono::high_resolution_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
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

// ===== GPU residual kernel =====
__global__ void compute_residual_gpu_kernel(const double* A, const double* x, const double* b, double* r, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        double Ax = 0.0;
        for (int j = 0; j < N; ++j)
            Ax += A[i * N + j] * x[j];
        r[i] = b[i] - Ax;
    }
}

void compute_residual_gpu(const DenseMatrix& A, const Vector& x, const Vector& b, Vector& r, int N) {
    double *d_A, *d_x, *d_b, *d_r;
    size_t size_mat = N * N * sizeof(double);
    size_t size_vec = N * sizeof(double);

    cudaMalloc(&d_A, size_mat);
    cudaMalloc(&d_x, size_vec);
    cudaMalloc(&d_b, size_vec);
    cudaMalloc(&d_r, size_vec);

    cudaMemcpy(d_A, A.data(), size_mat, cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, x.data(), size_vec, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, b.data(), size_vec, cudaMemcpyHostToDevice);

    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    compute_residual_gpu_kernel<<<blocks, threads>>>(d_A, d_x, d_b, d_r, N);

    cudaMemcpy(r.data(), d_r, size_vec, cudaMemcpyDeviceToHost);

    cudaFree(d_A);
    cudaFree(d_x);
    cudaFree(d_b);
    cudaFree(d_r);
}

double residual_norm_gpu(const DenseMatrix& A, const Vector& x, const Vector& b, int N) {
    Vector r(N);
    compute_residual_gpu(A, x, b, r, N);
    double norm = std::sqrt(std::inner_product(r.begin(), r.end(), r.begin(), 0.0));
    double bnorm = std::sqrt(std::inner_product(b.begin(), b.end(), b.begin(), 0.0));
    return norm / bnorm;
}

void residual_guided_solver(const DenseMatrix& A, Vector& x, const Vector& b, int N,
                            double tol, int max_iter, std::vector<double>& residuals, bool use_gpu=false) {
    const double omega = 1.0;
    Vector residual(N, 0.0);
    std::vector<omp_lock_t> row_locks(N);
    for (int i = 0; i < N; ++i) omp_init_lock(&row_locks[i]);

    if (use_gpu)
        compute_residual_gpu(A, x, b, residual, N);
    else
        compute_residual_gpu(A, x, b, residual, N);  // fallback; replace with CPU if desired

    double b_norm = std::sqrt(std::inner_product(b.begin(), b.end(), b.begin(), 0.0));
    double rel_res = 1.0;
    int iter = 0;

    Timer t(use_gpu ? "GPU Residual-Guided Solver: " : "CPU Residual-Guided Solver: ");

    while (rel_res > tol && iter < max_iter) {
        #pragma omp parallel for
        for (int row = 0; row < N; ++row) {
            if (omp_test_lock(&row_locks[row])) {
                double sum = 0.0;
                for (int j = 0; j < N; ++j)
                    if (j != row)
                        sum += A[row * N + j] * x[j];
                double new_x = (b[row] - sum) / A[row * N + row];
                x[row] += omega * (new_x - x[row]);
                omp_unset_lock(&row_locks[row]);
            }
        }

        if (use_gpu)
            compute_residual_gpu(A, x, b, residual, N);
        else
            compute_residual_gpu(A, x, b, residual, N);  // replace with CPU if needed

        double res_norm = std::sqrt(std::inner_product(residual.begin(), residual.end(), residual.begin(), 0.0));
        rel_res = res_norm / b_norm;
        residuals.push_back(rel_res);
        ++iter;
    }

    for (auto& lock : row_locks)
        omp_destroy_lock(&lock);
}

int main() {
    const int nx = 80, ny = 80;
    const int N = nx * ny;
    DenseMatrix A = generate_curl_curl_dense_2d(nx, ny);
    Vector b(N, 1.0);
    const double tol = 1e-6;
    const int max_iter = 10000;

    Vector x_cpu(N, 0.0), x_gpu(N, 0.0);
    std::vector<double> res_cpu, res_gpu;

    residual_guided_solver(A, x_cpu, b, N, tol, max_iter, res_cpu, false);
    residual_guided_solver(A, x_gpu, b, N, tol, max_iter, res_gpu, true);

    std::cout << "Final CPU residual: " << res_cpu.back() << " (iters: " << res_cpu.size() << ")\n";
    std::cout << "Final GPU residual: " << res_gpu.back() << " (iters: " << res_gpu.size() << ")\n";

    return 0;
}


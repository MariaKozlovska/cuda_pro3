#define __CUDA_NO_HALF_OPERATORS__
#define __CUDA_NO_HALF_CONVERSIONS__
#define __CUDA_NO_BFLOAT16_OPERATORS__
#define __CUDA_NO_BFLOAT16_CONVERSIONS__

#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <iostream>
#include <fstream>
#include <cstdlib>
#include <ctime>
#include <cmath>
#include <string>
#include <cublas_v2.h>
#include <random>
#include <iomanip>

using namespace std;

// Функція для перевірки точності результатів
void validateResults(float* cpuMat, float* gpuMat, int N) {
    float maxDiff = 0.0f;
    for (int i = 0; i < N * N; i++) {
        float diff = fabs(cpuMat[i] - gpuMat[i]);
        if (diff > maxDiff) maxDiff = diff;
    }
    cout << "--- Validation ---" << endl;
    cout << "Max absolute difference: " << maxDiff << endl;
    if (maxDiff < 1e-3) cout << "Status: SUCCESS (Results match)" << endl;
    else cout << "Status: WARNING (Results differ significantly)" << endl;
}

// ================= GPU INFO =================
void printGPUInfo() {
    int count;
    // Отримуємо кількість пристроїв
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
        cout << "No CUDA devices found or driver error!\n";
        return;
    }

    // Виводимо інформацію ТІЛЬКИ про перший пристрій (індекс 0), 
    // щоб уникнути циклу по "сміттєвим" пристроям
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess) {
        cout << "===== GPU 0 (Selected) =====\n";
        cout << "Name: " << prop.name << endl;
        cout << "Compute capability: " << prop.major << "." << prop.minor << endl;
        cout << "Global memory: " << prop.totalGlobalMem / (1024 * 1024) << " MB\n";
        cout << "===========================\n";
    }
    else {
        cout << "Could not get properties for GPU 0\n";
    }
}

// ================= FILE IO =================
bool readMatrixFromFile(const string& filename, float*& matrix, int& N) {
    ifstream file(filename);
    if (!file.is_open()) return false;

    file >> N;
    matrix = new float[N * N];

    for (int i = 0; i < N * N; i++)
        file >> matrix[i];

    file.close();
    return true;
}

void saveMatrix(const string& filename, float* matrix, int N) {
    ofstream file(filename);

    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            file << matrix[i * N + j] << " ";
        }
        file << endl;
    }
    file.close();
}

void saveVector(const string& filename, float* vec, int N) {
    ofstream file(filename);
    for (int i = 0; i < N; i++)
        file << vec[i] << endl;
    file.close();
}

void savePerformance(const string& filename,
    float cpuMat, float gpuMat, float cublasMat,
    float cpuSaxpy, float gpuSaxpy, float cublasSaxpy) {

    ofstream file(filename);

    file << "===== MATRIX MULTIPLICATION =====\n";
    file << "CPU: " << cpuMat << " sec\n";
    file << "GPU Kernel: " << gpuMat << " sec\n";
    file << "cuBLAS: " << cublasMat << " sec\n\n";

    file << "===== SAXPY =====\n";
    file << "CPU: " << cpuSaxpy << " sec\n";
    file << "GPU Kernel: " << gpuSaxpy << " sec\n";
    file << "cuBLAS: " << cublasSaxpy << " sec\n";

    file.close();
}

// ================= CPU =================
void cpuMatMul(float* A, float* B, float* C, int N) {
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++) {
            float sum = 0;
            for (int k = 0; k < N; k++)
                sum += A[i * N + k] * B[k * N + j];
            C[i * N + j] = sum;
        }
}

void saxpyCPU(float A, float* X, float* Y, int N) {
    for (int i = 0; i < N; i++)
        Y[i] = A * X[i] + Y[i];
}

// ================= GPU KERNELS =================
__global__ void matMulKernel(float* A, float* B, float* C, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < N && col < N) {
        float sum = 0;
        for (int k = 0; k < N; k++)
            sum += A[row * N + k] * B[k * N + col];
        C[row * N + col] = sum;
    }
}

__global__ void saxpyKernel(float A, float* X, float* Y, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N)
        Y[i] = A * X[i] + Y[i];
}

// ================= MAIN =================
int main() {
    int N = 64;
    printGPUInfo();

    int mode;
    cout << "1 - Random data (High Quality)\n2 - Read from file\nChoose: ";
    cin >> mode;

    float* h_A, * h_B;
    if (mode == 1) {
        h_A = new float[N * N];
        h_B = new float[N * N];
        random_device rd;
        mt19937 gen(rd());
        uniform_real_distribution<float> dis(0.0f, 1.0f);
        for (int i = 0; i < N * N; i++) {
            h_A[i] = dis(gen);
            h_B[i] = dis(gen);
        }
        cout << "Generated random matrices. Sample A[0]: " << h_A[0] << endl;
    }
    else {
        h_A = new float[N * N];
        h_B = new float[N * N];
        for (int i = 0; i < N * N; i++) {
            h_A[i] = rand() / (float)RAND_MAX;
            h_B[i] = rand() / (float)RAND_MAX;
        }
    }

    float* h_C_cpu = new float[N * N];
    float* h_C_gpu = new float[N * N];

    cpuMatMul(h_A, h_B, h_C_cpu, N);

    size_t size = N * N * sizeof(float);

    // ===== CPU MATRIX =====
    clock_t start = clock();
    cpuMatMul(h_A, h_B, h_C_cpu, N);
    clock_t end = clock();
    float cpuTimeMat = (float)(end - start) / CLOCKS_PER_SEC;

    // ===== GPU =====
    float* d_A, * d_B, * d_C;
    cudaMalloc(&d_A, size);
    cudaMalloc(&d_B, size);
    cudaMalloc(&d_C, size);

    cudaMemcpy(d_A, h_A, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, size, cudaMemcpyHostToDevice);

    dim3 threads(16, 16);
    dim3 blocks(N / 16, N / 16);

    cudaEvent_t s, e;
    cudaEventCreate(&s);
    cudaEventCreate(&e);

    cudaEventRecord(s);
    matMulKernel<<<blocks, threads>>>(d_A, d_B, d_C, N);
    cudaEventRecord(e);
    cudaEventSynchronize(e);

    float gpuTimeMat;
    cudaEventElapsedTime(&gpuTimeMat, s, e);
    gpuTimeMat /= 1000;

    cudaMemcpy(h_C_gpu, d_C, size, cudaMemcpyDeviceToHost);

    // ===== cuBLAS =====
    cublasHandle_t handle;
    cublasCreate(&handle);

    float alpha = 1.0f, beta = 0.0f;

    cudaEventRecord(s);
    cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
        N, N, N,
        &alpha,
        d_A, N,
        d_B, N,
        &beta,
        d_C, N);
    cudaEventRecord(e);
    cudaEventSynchronize(e);

    float cublasTimeMat;
    cudaEventElapsedTime(&cublasTimeMat, s, e);
    cublasTimeMat /= 1000;

    // ===== SAXPY =====
    int vecSize = 1000000;
    float* h_X = new float[vecSize];
    float* h_Y = new float[vecSize];

    for (int i = 0; i < vecSize; i++) {
        h_X[i] = rand() / (float)RAND_MAX;
        h_Y[i] = rand() / (float)RAND_MAX;
    }

    float* d_X, * d_Y;
    cudaMalloc(&d_X, vecSize * sizeof(float));
    cudaMalloc(&d_Y, vecSize * sizeof(float));

    cudaMemcpy(d_X, h_X, vecSize * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_Y, h_Y, vecSize * sizeof(float), cudaMemcpyHostToDevice);

    float A = 2.5f;

    start = clock();
    saxpyCPU(A, h_X, h_Y, vecSize);
    end = clock();
    float cpuSaxpy = (float)(end - start) / CLOCKS_PER_SEC;

    int threadsPerBlock = 256;
    int blocksPerGrid = (vecSize + threadsPerBlock - 1) / threadsPerBlock;

    cudaEventRecord(s);
    saxpyKernel<<<blocksPerGrid, threadsPerBlock>>>(A, d_X, d_Y, vecSize);
    cudaEventRecord(e);
    cudaEventSynchronize(e);

    float gpuSaxpy;
    cudaEventElapsedTime(&gpuSaxpy, s, e);
    gpuSaxpy /= 1000;

    cudaEventRecord(s);
    cublasSaxpy(handle, vecSize, &A, d_X, 1, d_Y, 1);
    cudaEventRecord(e);
    cudaEventSynchronize(e);

    float cublasSaxpy;
    cudaEventElapsedTime(&cublasSaxpy, s, e);
    cublasSaxpy /= 1000;

    validateResults(h_C_cpu, h_C_gpu, N);

    // ===== SAVE =====
    saveMatrix("result_cpu.txt", h_C_cpu, N);
    saveMatrix("result_gpu.txt", h_C_gpu, N);
    saveVector("saxpy.txt", h_Y, vecSize);

    savePerformance("performance.txt",
        cpuTimeMat, gpuTimeMat, cublasTimeMat,
        cpuSaxpy, gpuSaxpy, cublasSaxpy);

    // ===== CLEANUP =====
    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
    cudaFree(d_X); cudaFree(d_Y);

    delete[] h_A; delete[] h_B;
    delete[] h_C_cpu; delete[] h_C_gpu;
    delete[] h_X; delete[] h_Y;

    cublasDestroy(handle);
    cudaDeviceReset();

    cout << "DONE\n";
    return 0;
}
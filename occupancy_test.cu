#include <stdio.h>

__global__ void memoryHeavy(const float *in, float *out, int n) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id < n) {
        // Force real global memory reads & writes
        float val = in[id];
        out[id] = val * 2.5f + 1.0f;
    }
}

float benchmarkBlockSize(const float *d_in, float *d_out, int n, int blockSize) {
    int blocks = (n + blockSize - 1) / blockSize;
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // Warm-up
    memoryHeavy<<<blocks, blockSize>>>(d_in, d_out, n);
    cudaDeviceSynchronize();

    cudaEventRecord(start);
    for (int i = 0; i < 20; i++) {
        memoryHeavy<<<blocks, blockSize>>>(d_in, d_out, n);
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms = 0.0f;
    cudaEventElapsedTime(&ms, start, stop);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return ms / 20.0f; // Average time per run
}

int main() {
    int n = 50000000; // 50 million floats (200 MB -> overflows 48MB L2 cache)
    size_t bytes = (size_t)n * sizeof(float);

    float *d_in, *d_out;
    cudaMalloc(&d_in, bytes);
    cudaMalloc(&d_out, bytes);

    printf("Block Size 32  (50%% Max Occupancy - hits 24-block SM limit): %.3f ms\n",
           benchmarkBlockSize(d_in, d_out, n, 32));
    printf("Block Size 128 (100%% Max Occupancy):                        %.3f ms\n",
           benchmarkBlockSize(d_in, d_out, n, 128));
    printf("Block Size 256 (100%% Max Occupancy - sweet spot):           %.3f ms\n",
           benchmarkBlockSize(d_in, d_out, n, 256));
    printf("Block Size 1024 (66%% Max Occupancy - 1 block per SM):       %.3f ms\n",
           benchmarkBlockSize(d_in, d_out, n, 1024));

    cudaFree(d_in);
    cudaFree(d_out);
    return 0;
}

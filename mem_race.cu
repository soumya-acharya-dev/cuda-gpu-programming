#include <stdio.h>

#define BLOCK_SIZE 256
#define RADIUS 32

// COMPETITOR 1: Reads directly from slow Global Memory every time
__global__ void globalBlur(const float *in, float *out, int n) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= RADIUS && id < n - RADIUS) {
        float sum = 0.0f;
        for (int offset = -RADIUS; offset <= RADIUS; offset++) {
            // TODO 1: Add in[id + offset] to sum
                sum += in[id + offset];            
        }
        out[id] = sum / (2 * RADIUS + 1);
    }
}

// COMPETITOR 2: Caches the neighborhood in fast Shared Memory first
__global__ void sharedBlur(const float *in, float *out, int n) {
    // Shared whiteboard holds 256 main elements + 32 left halo + 32 right halo = 320 floats
    __shared__ float tile[BLOCK_SIZE + 2 * RADIUS];

    int tid = threadIdx.x;
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    int s_idx = tid + RADIUS; // Thread's center seat inside 'tile'

    // 1. Load main center element
    if (id < n) tile[s_idx] = in[id];

    // 2. First 32 threads also load the left halo; next 32 load the right halo
    if (tid < RADIUS && id >= RADIUS) {
        tile[s_idx - RADIUS] = in[id - RADIUS];
    }
    if (tid < RADIUS && id + BLOCK_SIZE < n) {
        tile[s_idx + BLOCK_SIZE] = in[id + BLOCK_SIZE];
    }

    // TODO 2: Wait for the entire shared tile + halos to finish loading!
    __syncthreads();

    // 3. Now compute the exact same 65-element average from ultra-fast Shared Memory
    if (id >= RADIUS && id < n - RADIUS) {
        float sum = 0.0f;
        for (int offset = -RADIUS; offset <= RADIUS; offset++) {
            // TODO 3: Add tile[s_idx + offset] to sum (instead of 'in')
            sum += tile[s_idx + offset];
        }
        out[id] = sum / (2 * RADIUS + 1);
    }
}

int main() {
    int n = 100000000; // 10 million elements
    int bytes = n * sizeof(float);

    float *d_in, *d_out;
    cudaMalloc(&d_in, bytes);
    cudaMalloc(&d_out, bytes);
    cudaMemset(d_in, 1, bytes);

    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // Warm-up GPU
    globalBlur<<<blocks, BLOCK_SIZE>>>(d_in, d_out, n);
    cudaDeviceSynchronize();

    // Time Competitor 1: Global Memory
    float msGlobal = 0.0f;
    cudaEventRecord(start);
    globalBlur<<<blocks, BLOCK_SIZE>>>(d_in, d_out, n);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&msGlobal, start, stop);

    // Time Competitor 2: Shared Memory
    float msShared = 0.0f;
    cudaEventRecord(start);
    sharedBlur<<<blocks, BLOCK_SIZE>>>(d_in, d_out, n);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&msShared, start, stop);

    printf("Global Memory Time: %.3f ms\n", msGlobal);
    printf("Shared Memory Time: %.3f ms\n", msShared);
    printf("Speedup Factor:     %.2fx faster!\n", msGlobal / msShared);

    cudaEventDestroy(start); cudaEventDestroy(stop);
    cudaFree(d_in); cudaFree(d_out);
    return 0;
}

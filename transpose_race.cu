#include <stdio.h>

#define N 4096    // 4096 x 4096 matrix (64 MB)
#define TILE 32   // 32 x 32 = 1024 threads per block

// COMPETITOR 1: Shared Memory Transpose WITH 32-Way Bank Conflicts
__global__ void transposeNoPad(const float *in, float *out, int width) {
    __shared__ float tile[TILE][TILE]; // Width 32 -> 32-way bank conflict on tile[tx][ty]!

    int x = blockIdx.x * TILE + threadIdx.x;
    int y = blockIdx.y * TILE + threadIdx.y;

    // 1. Coalesced read from global 'in' -> write to shared 'tile'
    if (x < width && y < width) {
        tile[threadIdx.y][threadIdx.x] = in[y * width + x];
    }
    __syncthreads();

    // Swap block coordinates to point to the transposed output tile
    x = blockIdx.y * TILE + threadIdx.x;
    y = blockIdx.x * TILE + threadIdx.y;

    // 2. Read transposed from 'tile[tx][ty]' -> coalesced write to global 'out'
    if (x < width && y < width) {
        // TODO 1: Set out[y * width + x] equal to tile[threadIdx.x][threadIdx.y]
               out[y * width + x] = tile[threadIdx.x][threadIdx.y];
    }
}

// COMPETITOR 2: Shared Memory Transpose WITH +1 Bank Padding (Zero Conflicts!)
__global__ void transposePadded(const float *in, float *out, int width) {
    // TODO 2: Declare tile with +1 column padding: __shared__ float tile[TILE][TILE + 1];
    __shared__ float tile[TILE][TILE + 1];

    int x = blockIdx.x * TILE + threadIdx.x;
    int y = blockIdx.y * TILE + threadIdx.y;

    if (x < width && y < width) {
        tile[threadIdx.y][threadIdx.x] = in[y * width + x];
    }
    __syncthreads();

    x = blockIdx.y * TILE + threadIdx.x;
    y = blockIdx.x * TILE + threadIdx.y;

    if (x < width && y < width) {
        out[y * width + x] = tile[threadIdx.x][threadIdx.y];
    }
}

int main() {
    int total = N * N;
    size_t bytes = (size_t)total * sizeof(float);

    float *d_in, *d_out;
    cudaMalloc(&d_in, bytes);
    cudaMalloc(&d_out, bytes);

    dim3 threadsPerBlock(TILE, TILE);
    dim3 blocksPerGrid(N / TILE, N / TILE);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // Warm-up GPU
    transposeNoPad<<<blocksPerGrid, threadsPerBlock>>>(d_in, d_out, N);
    cudaDeviceSynchronize();

    // Time Competitor 1: Unpadded (Bank Conflicts)
    float msNoPad = 0.0f;
    cudaEventRecord(start);
    transposeNoPad<<<blocksPerGrid, threadsPerBlock>>>(d_in, d_out, N);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&msNoPad, start, stop);

    // Time Competitor 2: Padded (+1)
    float msPadded = 0.0f;
    cudaEventRecord(start);
    transposePadded<<<blocksPerGrid, threadsPerBlock>>>(d_in, d_out, N);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&msPadded, start, stop);

    printf("Unpadded Transpose (Bank Conflicts): %.3f ms\n", msNoPad);
    printf("Padded Transpose   (+1 Padding):     %.3f ms\n", msPadded);
    printf("Bank-Padding Speedup:                %.2fx faster!\n", msNoPad / msPadded);

    cudaEventDestroy(start); cudaEventDestroy(stop);
    cudaFree(d_in); cudaFree(d_out);
    return 0;
}

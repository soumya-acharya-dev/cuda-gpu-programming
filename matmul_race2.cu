#include <stdio.h>

#define N 4096
#define TILE 32

__global__ void initMatrix(float *M, float val, int total) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id < total) M[id] = val;
}

__global__ void tiledMatMulNoPad(const float *A, const float *B, float *C, int width) {
    __shared__ float tileA[TILE][TILE];
    __shared__ float tileB[TILE][TILE]; // Width 32 -> causes 32-way bank conflicts!

    int tx = threadIdx.x, ty = threadIdx.y;
    int col = blockIdx.x * TILE + tx;
    int row = blockIdx.y * TILE + ty;

    float sum = 0.0f;
    for (int m = 0; m < width / TILE; m++) {
        tileA[ty][tx] = A[row * width + (m * TILE + tx)];
        tileB[ty][tx] = B[(m * TILE + ty) * width + col];
        __syncthreads();

        for (int k = 0; k < TILE; k++) {
            sum += tileA[ty][k] * tileB[k][tx];
        }
        __syncthreads();
    }
    if (row < width && col < width) C[row * width + col] = sum;
}

__global__ void tiledMatMulPadded(const float *A, const float *B, float *C, int width) {
    __shared__ float tileA[TILE][TILE];
    // TODO 1: Declare tileB with '+ 1' column padding: __shared__ float tileB[TILE][TILE + 1];
    __shared__ float tileB[TILE][TILE];

    int tx = threadIdx.x, ty = threadIdx.y;
    int col = blockIdx.x * TILE + tx;
    int row = blockIdx.y * TILE + ty;

    float sum = 0.0f;
    for (int m = 0; m < width / TILE; m++) {
        tileA[ty][tx] = A[row * width + (m * TILE + tx)];
        tileB[ty][tx] = B[(m * TILE + ty) * width + col];
        __syncthreads();

        for (int k = 0; k < TILE; k++) {
            // TODO 2: Multiply tileA[ty][k] by tileB[k][tx] and add to 'sum'
            sum += tileA[ty][k] * tileB[k][tx];
        }
        __syncthreads();
    }
    if (row < width && col < width) C[row * width + col] = sum;
}

int main() {
    int total = N * N;
    size_t bytes = (size_t)total * sizeof(float);

    float *d_A, *d_B, *d_C;
    cudaMalloc(&d_A, bytes);
    cudaMalloc(&d_B, bytes);
    cudaMalloc(&d_C, bytes);

    // Properly initialize matrices to 1.0f
    initMatrix<<<(total + 255) / 256, 256>>>(d_A, 1.0f, total);
    initMatrix<<<(total + 255) / 256, 256>>>(d_B, 1.0f, total);
    cudaDeviceSynchronize();

    dim3 threadsPerBlock(TILE, TILE);
    dim3 blocksPerGrid(N / TILE, N / TILE);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // Warm-up GPU
    tiledMatMulNoPad<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C, N);
    cudaDeviceSynchronize();

    // 1. Time Unpadded Shared Memory
    float msNoPad = 0.0f;
    cudaEventRecord(start);
    tiledMatMulNoPad<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C, N);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&msNoPad, start, stop);

    float check = 0.0f;
    cudaMemcpy(&check, d_C, sizeof(float), cudaMemcpyDeviceToHost);
    printf("Unpadded Verify C[0] = %.2f\n", check);

    // 2. Time Padded (+1) Shared Memory
    float msPadded = 0.0f;
    cudaEventRecord(start);
    tiledMatMulPadded<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C, N);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&msPadded, start, stop);

    cudaMemcpy(&check, d_C, sizeof(float), cudaMemcpyDeviceToHost);
    printf("Padded   Verify C[0] = %.2f\n", check);

    printf("\nUnpadded Tiled MatMul: %.3f ms\n", msNoPad);
    printf("Padded   Tiled MatMul: %.3f ms\n", msPadded);
    printf("Bank-Padding Speedup:  %.2fx faster!\n", msNoPad / msPadded);

    cudaEventDestroy(start); cudaEventDestroy(stop);
    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
    return 0;
}

#include <stdio.h>

#define N 4096    // 1024 x 1024 matrices (1,048,576 elements each)
#define TILE 32   // 16 x 16 = 256 threads per block

// COMPETITOR 1: Naive Global Memory Matrix Multiplication
__global__ void naiveMatMul(const float *A, const float *B, float *C, int width) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < width && col < width) {
        float sum = 0.0f;
        for (int k = 0; k < width; k++) {
            // TODO 1: Multiply A[row * width + k] by B[k * width + col] and add to 'sum'
            sum += A[row * width + k] * B[k * width + col];
        }
        C[row * width + col] = sum;
    }
}

// COMPETITOR 2: Tiled Shared Memory Matrix Multiplication
__global__ void tiledMatMul(const float *A, const float *B, float *C, int width) {
    __shared__ float tileA[TILE][TILE];
    __shared__ float tileB[TILE][TILE];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int col = blockIdx.x * TILE + tx;
    int row = blockIdx.y * TILE + ty;

    float sum = 0.0f;

    // Slide the 16x16 window across the matrix in steps of TILE
    for (int m = 0; m < width / TILE; m++) {
        // Cooperatively load one 16x16 tile of A and B into fast Shared Memory
        tileA[ty][tx] = A[row * width + (m * TILE + tx)];
        tileB[ty][tx] = B[(m * TILE + ty) * width + col];

        // TODO 2: Wait for all 256 threads in the block to finish loading both tiles!
        __syncthreads();

        // Multiply the two 16x16 tiles directly from ultra-fast Shared Memory
        for (int k = 0; k < TILE; k++) {
            // TODO 3: Multiply tileA[ty][k] by tileB[k][tx] and add to 'sum'
            sum += tileA[ty][k] * tileB[k][tx];
        }

        // Wait before overwriting tileA and tileB in the next loop iteration
        __syncthreads();
    }

    if (row < width && col < width) {
        C[row * width + col] = sum;
    }
}

int main() {
    size_t bytes = N * N * sizeof(float);

    float *d_A, *d_B, *d_C;
    cudaMalloc(&d_A, bytes);
    cudaMalloc(&d_B, bytes);
    cudaMalloc(&d_C, bytes);
    cudaMemset(d_A, 1, bytes);
    cudaMemset(d_B, 1, bytes);

    // 2D Grid of 64x64 blocks, each containing 16x16 threads
    dim3 threadsPerBlock(TILE, TILE);
    dim3 blocksPerGrid(N / TILE, N / TILE);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // Warm-up GPU
    naiveMatMul<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C, N);
    cudaDeviceSynchronize();

    // Time Competitor 1: Naive Global Memory
    float msNaive = 0.0f;
    cudaEventRecord(start);
    naiveMatMul<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C, N);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    //reading from the global memory to prevent nvcc optimizer to cheat or fake readings
    float check = 0.0f;
    cudaMemcpy(&check, d_C, sizeof(float), cudaMemcpyDeviceToHost);
    printf("Verify C[0] = %.2f\n", check);


    cudaEventElapsedTime(&msNaive, start, stop);

    // Time Competitor 2: Tiled Shared Memory
    float msTiled = 0.0f;
    cudaEventRecord(start);
    tiledMatMul<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C, N);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    
    cudaMemcpy(&check, d_C, sizeof(float), cudaMemcpyDeviceToHost);
    printf("Verify C[0] = %.2f\n", check);

    
    cudaEventElapsedTime(&msTiled, start, stop);



    printf("Naive Global MatMul:   %.3f ms\n", msNaive);
    printf("Tiled Shared MatMul:   %.3f ms\n", msTiled);
    printf("Shared Memory Speedup: %.2fx faster!\n", msNaive / msTiled);

    cudaEventDestroy(start); cudaEventDestroy(stop);
    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
    return 0;
}

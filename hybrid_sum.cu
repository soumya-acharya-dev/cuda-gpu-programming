#include <stdio.h>

// Helper device function: collapses 32 threads in a warp down to lane 0
__device__ int warpReduce(int val) {
    for (int stride = 16; stride > 0; stride /= 2) {
        // TODO 1: Add the value from 'stride' lanes ahead using __shfl_down_sync(0xffffffff, val, stride)
        val += __shfl_down_sync(0xffffffff, val, stride);
    }
    return val;
}

__global__ void hybridBlockSum(int *d_in, int *d_out) {
    // Tiny shared whiteboard: 128 threads = 4 warps, so we only need 4 slots!
    __shared__ int warpSums[4];

    int tid = threadIdx.x;
    int id = blockIdx.x * blockDim.x + threadIdx.x;

    int lane = tid % 32;    // Thread's seat inside its warp (0 to 31)
    int warpId = tid / 32;  // Which warp this thread belongs to (0, 1, 2, or 3)

    // Stage 1: Every thread loads its number and runs the fast register-only warp reduction
    int val = d_in[id];
    val = warpReduce(val);

    // Stage 2: The leader (lane 0) of each of the 4 warps writes its sum to the whiteboard
    if (lane == 0) {
        // TODO 2: Store 'val' into warpSums[warpId]
        warpSums[warpId] = val;
    }
    __syncthreads(); // Single whistle so all 4 warp leaders finish writing!

    // Stage 3: Only Warp 0 (threads 0..31) reads the 4 warp sums and finishes the reduction
    if (warpId == 0) {
        // Threads 0..3 grab the 4 sums; threads 4..31 grab 0
        val = (tid < 4) ? warpSums[lane] : 0;
        val = warpReduce(val);

        if (tid == 0) {
            // TODO 3: Safely add this block's final 'val' to d_out using atomicAdd
            atomicAdd(d_out, val);
        }
    }
}

int main() {
    int n = 256; // 2 blocks of 128 threads each
    int bytes = n * sizeof(int);

    // Fill array with 256 threes (total should be 256 * 3 = 768)
    int h_in[256];
    for (int i = 0; i < n; i++) {
        h_in[i] = 3;
    }
    int h_total = 0;

    int *d_in, *d_out;
    cudaMalloc(&d_in, bytes);
    cudaMalloc(&d_out, sizeof(int));

    cudaMemcpy(d_in, h_in, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_out, &h_total, sizeof(int), cudaMemcpyHostToDevice);

    // Launch 2 blocks of 128 threads each
    hybridBlockSum<<<2, 128>>>(d_in, d_out);

    cudaMemcpy(&h_total, d_out, sizeof(int), cudaMemcpyDeviceToHost);

    printf("Hybrid Block+Warp Sum (should be 768): %d\n", h_total);

    cudaFree(d_in);
    cudaFree(d_out);
    return 0;
}

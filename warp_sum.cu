#include<stdio.h>

__global__ void warpReduceSum(int *d_out)
{
    int tid = threadIdx.x;

    //every thread starts with the number two on its ultra fast register
    int val = 2;

    //collapse all 32 values using the exact same halving stride (16 -> 8 -> 4 -> 2 -> 1)
    for (int stride = 16; stride > 0; stride /= 2)
    {
        val+= __shfl_down_sync(0xffffffff, val, stride);
    }

    //thread 0 now holds the sum of all 32 threads
    if(tid == 0)
    {
        d_out[0] = val;
    }
}


int main() {
    int h_out = 0;
    int *d_out;

    cudaMalloc(&d_out, sizeof(int));

    // Launch 1 warp (1 block of 32 threads)
    warpReduceSum<<<1, 32>>>(d_out);

    cudaMemcpy(&h_out, d_out, sizeof(int), cudaMemcpyDeviceToHost);

    printf("Warp Shuffle Sum (should be 64): %d\n", h_out);

    cudaFree(d_out);
    return 0;
}
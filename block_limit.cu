#include<stdio.h>

__global__ void testLimit()
{
    if(threadIdx.x == 0)
    {
        printf("Success! The block ran with %d threads \n", blockDim.x);
    }
}

int main()
{
    //Launching 1025 threads in one block to test the 1024 threads per block limit

    testLimit<<<1, 1024>>>();

    cudaError_t err = cudaGetLastError();

    if(err != cudaSuccess)
    {
        printf("Hardware Rejected Launch: %s\n", cudaGetErrorString(err));
    }

    cudaDeviceSynchronize();
    return 0;
}
#include<stdio.h>

__global__ void heavyMath(float *data, int n)
{
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if(id < n)
    {
        float val = data[id];
        for(int i = 0; i < 500; i++)
        {
            val = val * 1.001f + 0.5f;
        }
        data[id] = val;
    }
}

int main()
{
    int n = 50000000; // 50 million floats
    int bytes = n * sizeof(float);

    float *d_data;
    cudaMalloc(&d_data, bytes);

    int threadsPerBlock = 256;
    int blocksPerGrid = (n + threadsPerBlock -1) / threadsPerBlock;

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);

    heavyMath <<< threadsPerBlock, blocksPerGrid >>> (d_data, bytes);

    cudaEventRecord(stop);

    float ms = 0.0f;
    cudaEventElapsedTime(&ms, start, stop);

    printf("The RTX 4070 TI processed 50 million elements in %.5f ms", ms);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(d_data);

    return 0;
}
#include<stdio.h>
__global__ void fastBlockSum(int *d_in, int *d_out)
{
    //ultra fast shared memory for 8 threads
    __shared__ int s_data[8];
    int tid = threadIdx.x;
    int id = blockIdx.x * blockDim.x + threadIdx.x;

    //load data from global VRAM to memory
    s_data[tid] = d_in[id];
    __syncthreads();

    //Parallel Tree Reduction (halves active threads at each step: 4->2->1)
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2)
    {
        if(tid < stride)
        {
            s_data[tid] = s_data[tid + stride];
        }
            __syncthreads();
    }

    if(tid == 0)
    {
        atomicAdd(d_out, s_data[0]);
    }
}

int main()
{
    int n = 16;
    int bytes = n * sizeof(int);

    //filling the array with 16 5s (total should be 80)

    int h_in[16];

    for (int i = 0; i < n; i++)
    {
        h_in[i] = 5;
    }

    int h_total = 0;

    int *d_in, *d_out;

    cudaMalloc(&d_in, bytes);
    cudaMalloc(&d_out, sizeof(int));

    cudaMemcpy(d_in, &h_in, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_out, &h_total, sizeof(int), cudaMemcpyHostToDevice);

    //launch 2 blocks with 8 threads each

    fastBlockSum<<<2 , 8>>>(d_in, d_out);

    cudaMemcpy(&h_total, d_out, sizeof(int), cudaMemcpyDeviceToHost);

    printf("The fast tree sum (should be 80): %d", h_total);

    cudaFree(d_in);
    cudaFree(d_out);

    return 0;
    
}
#include<stdio.h>

__global__ void sumArray(int *arr, int *total, int n)
{
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if(id<n)
    {
        atomicAdd(total, arr[id]);    
    }
}

int main()
{
    int n = 100;
    int bytes = n * sizeof(int);

    int *h_arr = (int*)malloc(bytes);
    for(int i=0; i<n; i++)
    {
        h_arr[i] = 1;
    }
    int h_total = 0;  //cpu result starts at 0

    //allocate GPU memory for the array and a single total integer
    int *d_arr, *d_total;
    cudaMalloc(&d_arr, bytes);
    cudaMalloc(&d_total, sizeof(int));

    cudaMemcpy(d_arr, h_arr, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_total, &h_total, sizeof(int), cudaMemcpyHostToDevice);

    sumArray<<<4, 32>>> (d_arr, d_total, n);

    //copy the final total value back to the CPU

    cudaMemcpy(&h_total, d_total, sizeof(int), cudaMemcpyDeviceToHost);

    printf("The total sum (should be 100) is %d", h_total);

    cudaFree(d_arr);
    cudaFree(d_total);
    free(h_arr);

    return 0;
}
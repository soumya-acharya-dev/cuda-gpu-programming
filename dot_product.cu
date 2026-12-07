#include<stdio.h>
__global__ void dotProduct(int *a, int *b, int *total, int n)
{
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if(id < n)
    {
        int product = a[id] * b[id];
        //my todo to add the the sum safely to the *total using atomicAdd function
        atomicAdd(total, product);
    }
}

int main()
{
    int n = 100;
    int bytes = n * sizeof(int);
    
    //filling in array A with 2s and array B with 3s - each pair says 6
    int *h_a = (int*)malloc(bytes);
    int *h_b = (int*)malloc(bytes);
    
    for(int i = 0; i < n; i++)
    {
        h_a[i] = 2;
        h_b[i] = 3;
    }

    int h_total = 0;

    //GPU memory allocation
    int *d_a, *d_b, *d_total;
    cudaMalloc(&d_a, bytes);
    cudaMalloc(&d_b, bytes);
    cudaMalloc(&d_total, sizeof(int));
    
    //copy results to GPU

    cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_total, &h_total, sizeof(int), cudaMemcpyHostToDevice);
    

    //calculate blocks using ceiling division
    int threadsPerBlock = 32;
    int blocksPerGrid = (n + threadsPerBlock - 1) / threadsPerBlock;

    dotProduct<<<blocksPerGrid, threadsPerBlock>>> (d_a, d_b, d_total, n);

    //copy results back to the CPU
    cudaMemcpy(&h_total, d_total, sizeof(int), cudaMemcpyDeviceToHost);

    printf("The Dot Product (should be 600): %d", h_total);
    

    //Free Memory

    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_total);
    free(h_a);
    free(h_b);

    return 0;



}
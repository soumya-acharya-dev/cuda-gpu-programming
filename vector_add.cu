#include<stdio.h>
__global__ void addArrays(int *a, int *b, int *c, int n)
{
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if(id < n)
    {
        c[id] = a[id] + b[id]; //my task
    }
}

int main()
{
    int n = 1000;
    int bytes = n*sizeof(int);

    //allocate CPU arrays and fill them with numbers

    int *h_a = (int*)malloc(bytes);
    int *h_b = (int*)malloc(bytes);
    int *h_c = (int*)malloc(bytes);
    
    for(int i=0; i<n; i++)
    {
        h_a[i] = i; //array a contains numbers 1,2,3,....
        h_b[i] = i*10; //array b contains numbers multiplied by 10 - 10,20,30,....
    }

    //allocate GPU arrays

    int *d_a, *d_b, *d_c;
    cudaMalloc(&d_a, bytes);
    cudaMalloc(&d_b, bytes);
    cudaMalloc(&d_c, bytes);

    // my task to copy cpu arrays to gpu arrays using memcpyHostToDevice

    cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_c, h_c, bytes, cudaMemcpyHostToDevice);

    //Launching across multiple blocks on our RTX 4070 Ti
    int threadsPerBlock = 256;
    int blocksPerGrid = (n + threadsPerBlock -1) / threadsPerBlock;
    addArrays<<<blocksPerGrid, threadsPerBlock>>> (d_a, d_b, d_c, n);

    //my task again to copy the results back to the CPU array
    cudaMemcpy(h_c, d_c, bytes, cudaMemcpyDeviceToHost);

    //verify the first 5 and last 2 results from the resultant array
    printf("First 5 - %d, %d, %d, %d, %d \n", h_c[0], h_c[1], h_c[2], h_c[3], h_c[4]);

    printf("Last 2 - %d, %d", h_c[998], h_c[999]);

    //free memory
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);

    free(h_a);
    free(h_b);
    free(h_c);
    
    return 0;
}
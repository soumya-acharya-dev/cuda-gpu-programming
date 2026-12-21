#include<stdio.h>

__global__ void reverseArray(int *d_in, int *d_out, int n)
{
    //allocate a super-fast on-chip whiteboard for 8 integers
    __shared__ int whiteboard[8];

    int id = threadIdx.x;

    //Each thread copies its number from slow global memory into the fast whiteboard
    whiteboard[id] = d_in[id];

    //Forcing all threads in this block to wait here until the whitboard is 100% filled
    __syncthreads();

    //Read from the whiteboard in the reverse order and write to d_out
    int reverse_id = (n-1) - id;
    d_out[id] = whiteboard[reverse_id];

}

int main()
{
    int n = 8;
    int bytes = n*sizeof(int);

    int h_in[] = {10, 20, 30, 40, 50, 60, 70, 80};
    int h_out[8];

    int *d_in, *d_out;
    
    cudaMalloc(&d_in, bytes);
    cudaMalloc(&d_out, bytes);

    cudaMemcpy(d_in, h_in, bytes, cudaMemcpyHostToDevice);

    reverseArray<<<1, n>>> (d_in, d_out, n);

    cudaMemcpy(h_out, d_out, bytes, cudaMemcpyDeviceToHost);

    printf("Reversed array: ");
    for(int i=0; i<n; i++)
    {
        printf("%d", h_out[i]);
    }

    printf("\n");

    cudaFree(d_in);
    cudaFree(d_out);
    return 0;
}
#include<stdio.h>
__global__ void applyReLU(float *data, int n)
{
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if(id<n)
    {
        //my task to set id value to 0.0 if the id value is less than 0.0
        if(data[id]<0.0)
        {
            data[id] = 0.0;
        }
    }
}

int main()
{
    int n = 6;
    int bytes = n*sizeof(int);

    //mix of positive and negative decimals
    float h_data[] = {-4.5f, 3.2f, -0.8f, 9.2f, -12.0f, 5.5f};
    
    float *d_data;
    cudaMalloc(&d_data, bytes);
    cudaMemcpy(d_data, h_data, bytes, cudaMemcpyHostToDevice);
    //my task to launch applyReLU with 1 block and n threads
    applyReLU<<<1, n>>>(d_data, n);
    cudaMemcpy(h_data, d_data, bytes, cudaMemcpyDeviceToHost);

    printf("After ReLU: \n");

    for(int i = 0; i < n; i++)
    {
        printf("%.1f ", h_data[i]);
    }

    cudaFree(d_data);
    return 0;
}
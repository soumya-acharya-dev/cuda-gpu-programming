#include<stdio.h>

__global__ void brightenPixels(int *img, int width, int height)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    int row = blockIdx.y * blockDim.y + threadIdx.y;

    int index = row * width + col;

    if(col<width && row<height)
    {
        img[index] = img[index] + 10;
    }
}

int main()
{
    int width = 4;
    int height = 3;
    int total = width * height;
    int bytes = total * sizeof(int);

    //3x4 grayscale "image"
    int h_img[] = {
        10, 20, 30, 40,
        50, 60, 70, 80,
        90, 100, 110, 120
    };

    int *d_img;
    cudaMalloc(&d_img, bytes);
    cudaMemcpy(d_img, h_img, bytes, cudaMemcpyHostToDevice);

    dim3 ThreadsPerBlock(width, height);
    brightenPixels<<<1, ThreadsPerBlock>>> (d_img, width, height);

    cudaMemcpy(h_img, d_img, bytes, cudaMemcpyDeviceToHost);

    //print the resultant grid

    for(int r = 0; r < height; r++)
    {
        for(int c = 0; c < width; c++)
        {
            printf("%3d ", h_img[r*width+c]);
        }
        printf("\n");
    }

    cudaFree(d_img);
    return 0;

// Row-wise reduction sum: y[i] = sum_j x[i, j]
extern "C" __global__ void reduce_sum_1d(const float* __restrict__ x,
                                         float* __restrict__ y,
                                         int rows, int cols) {
    extern __shared__ float sdata[];
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int blockSize = blockDim.x;
    float sum = 0.f;

    for (int j = tid; j < cols; j += blockSize) {
        sum += x[row * cols + j];
    }
    sdata[tid] = sum;
    __syncthreads();

    for (int s = blockSize / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    if (tid == 0) y[row] = sdata[0];
}


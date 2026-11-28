# Full-image Sobel gradients

`sobel_gradients` takes a row-major float32 image and writes same-size signed
Gx and Gy images. Strides are measured in floats. For each complete 5×16
interior tile, the microkernel loads from the source image and stores directly
into Gx and Gy. Scalar Sobel handles leftover rows and columns.
The one-pixel image border uses reflect-101. See `kernel.h` for the buffer contract.


## Build and verify

From the repository root, run:

```sh
make -C sobel
make -C sobel check
```

Include `sobel/kernel.h` and link against `sobel/libsobel.a` to call
`sobel_gradients`. The default build targets Broadwell with AVX2 and FMA.

The correctness driver compares Gx and Gy with a scalar Sobel reference across
242 image layouts, with seven fixtures per layout and separate empty-image cases.

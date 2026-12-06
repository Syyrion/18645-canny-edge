# Gaussian and Sobel gradients

The OpenMP panel kernel reads strided uint8 grayscale pixels. It applies the
separable 3×3 binomial blur and 3×3 Sobel with replicated edges. Gaussian
intermediates are float. Final Gx and Gy are rounded to nearest-even and
written directly to caller-owned signed 16-bit row-major planes. Input stride
is in bytes and each output stride is in int16_t elements.

Run `make check` for the scalar-reference checks and
`OMP_NUM_THREADS=4 ./pipeline_driver panels 1024 769 200` for timing.

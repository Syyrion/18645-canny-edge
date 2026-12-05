# OpenMP Gaussian blur and Sobel gradients

Call `gaussian_sobel_panels(gray.data, gray.step[0], gray.cols, gray.rows, gx, gy)` with a grayscale CV_8UC1 image. Allocate width × height floats for each disjoint output plane. Output is packed by panel and tile as described in pipeline.h. The driver shows how to index a pixel.

Build on Broadwell/Linux with `make`. Run `make check` to compare both gradients against the scalar reference, including padded input rows. Run `OMP_NUM_THREADS=4 ./pipeline_driver panels 1024 769 200` to benchmark.

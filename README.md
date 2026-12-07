# 18-645 | Canny edge detection

Run on **ece006.ece.local.cmu.edu** (Intel Xeon E5-2640 v4, Broadwell). Run all commands in Bash from the extracted project root, where `report.py` and `CMakeLists.txt` live. The examples use the grayscale DIV2K inputs included in `results/report-final/figures/`. You can also supply your own PNG or JPEG.

## 1. Set up on ece006

Use GCC/G++ with OpenMP, CMake 3.13+, Git, Python 3, Linux `taskset` and the OpenCV C++ development libraries. The report used OpenCV 5.1.0-pre. The Python runner uses the standard library. All image processing runs in C++.

If CMake already finds OpenCV, skip this block. For a user-local OpenCV installation, change the first line to your installation prefix as needed.

```bash
prefix="$HOME/opencv_local"
config=$(find "$prefix" -name OpenCVConfig.cmake -print -quit)
if [ -n "$config" ]; then
    export OpenCV_DIR="$(dirname "$config")"
    export LD_LIBRARY_PATH="$prefix/lib:$prefix/lib64:${LD_LIBRARY_PATH:-}"
else
    echo "Check the OpenCV installation prefix before continuing."
fi
```

**For an extracted ZIP**, run this once. The runner logs `git rev-parse HEAD`. This creates an empty local commit for that log entry without adding any files or contacting GitHub. A normal Git checkout can skip this step.

```bash
if [ ! -e .git ]; then
    git init && git -c user.name=TA -c user.email=ta@example.org commit --allow-empty -m "Local submission run"
fi
```

## 2. Generate edge images and check correctness

The following command builds the optimized C++ driver automatically, runs one short benchmark and exports comparison images. Each invocation needs a **new output directory**. Change `--out` when repeating a command.

```bash
python3 report.py --out build/demo --threads 1 --trials 1 --no-counters --figures 1 \
    results/report-final/figures/0801-gray.png
grep 'matched PASS' build/demo/info.txt
ls build/demo/figures
```

Open **`build/demo/figures/0801-gray-ours.png`** for our binary edge map or **`0801-gray-overlay.png`** in the same directory for orange edges on the input. The other suffixes are `-gray` (input), `-matched` and `-direct` (OpenCV), `-ink` (black edges on white), `-difference` (ours vs. direct) and `-detail` (center crops). Output names start with the input filename stem.

A successful check prints `matched PASS` in the log. The matched reference applies the same Gaussian blur, Sobel derivatives and rounding before OpenCV Canny. A pixel mismatch stops the run. Direct OpenCV Canny skips the explicit blur, so differences are expected.

## 3. Benchmark all 20 images

This reproduces the timing sweep using the saved grayscale inputs. The runner requests 1, 2, 4, 8 and 10 threads on one socket, warms up twice and measures 15 trials per image and method. Decoding and figure export are outside the timed pipeline.

```bash
python3 report.py --out build/benchmark --threads 1,2,4,8,10 \
    --cpus 0,2,4,6,8,10,12,14,16,18 --trials 15 --no-counters --figures 0 \
    results/report-final/figures/*-gray.png
awk -F '\t' 'NR==1 || $3=="total" {print $1, $2, $4}' build/benchmark/summary.tsv
```

The printed columns are thread count, method and milliseconds per image. Compare `ours`, `matched` and `direct` at the same thread count. Each value is the median of the per-image medians.

- `summary.tsv` contains total and per-stage results by thread count and method.
- `images.tsv` contains per-image medians. `trials.tsv` contains individual measurements.
- `info.txt` records settings, input checksums and validation results.

To regenerate all comparison images, change `--figures 0` to `--figures 20` and choose a fresh output directory. To collect single-thread hardware counters where Linux permits access, omit `--no-counters`. For a shorter run, add `--limit 2` and reduce `--trials` to 3.

## Optional C++ tests

```bash
cmake -S . -B build/tests -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build build/tests -j 4
(cd build/tests && OMP_NUM_THREADS=4 ctest --output-on-failure)
```

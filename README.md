## Canny on ece006

Run from the repo root with OpenCV's CMake directory in OpenCV_DIR.
The runner uses only the Python 3 standard library. All image handling,
timing and validation run in C++.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DOpenCV_DIR="$OpenCV_DIR" -DBUILD_TESTING=ON
cmake --build build -j 8
OMP_NUM_THREADS=4 ctest --test-dir build --output-on-failure
python3 bench.py --stages --baseline canny-div2k-comparison.tsv --out results/serial
```

By default this samples 0801.png through 0896.png in steps of five from
build/div2k/DIV2K_valid_HR, with 11 measured trials and one warmup per
method on 1, 2, 4, 8 and 10 physical cores of socket 0. The runner pins
each process to the first N CPUs in --cpus and requests N threads from
both libraries. Missing inputs and mismatches against the matched
reference fail the run. Use a new output directory for each run.

```bash
python3 bench.py --help
python3 bench.py --limit 2 --trials 3 --threads 1,4 --stages
python3 bench.py --step 1 --ours-only --stages
python3 bench.py --threads 1,2 path/to/image.png
```

- trials.tsv records measured milliseconds after grayscale decoding. The
  three methods rotate order. Thresholds are 40 and 90 with L1 magnitude.
  opencv-matched uses the same float binomial blur, Sobel, rounding and
  derivative-input Canny. opencv-canny runs directly on grayscale without
  the explicit blur and can produce different edges.
- --stages adds Gaussian–Sobel, nonmax, serial hysteresis and mask expansion
  times. Matched OpenCV exposes the gradient and derivative Canny calls
  separately. Unavailable fields are NA. --ours-only still runs the matched
  reference once for verification.
- summary.tsv takes the median of per-image medians at each thread count.
  Ratios are medians of paired time ratios. Values above 1 favor our current
  implementation. --baseline pairs by basename, dimensions and thread count.
  Use identical images and settings for that comparison.
- info.txt records Git HEAD, host, settings, checksums and validation results.

The stages remain separate. Nonmax writes two bits per pixel in aligned
groups of 64 columns. Serial hysteresis propagates strong bits into weak
neighbors, including diagonal crossings at word boundaries. The final
parallel pass only expands the finished map into a byte image.

## Target lscpu

```
Architecture:        x86_64
CPU op-mode(s):      32-bit, 64-bit
Byte Order:          Little Endian
CPU(s):              40
On-line CPU(s) list: 0-39
Thread(s) per core:  2
Core(s) per socket:  10
Socket(s):           2
NUMA node(s):        2
Vendor ID:           GenuineIntel
CPU family:          6
Model:               79
Model name:          Intel(R) Xeon(R) CPU E5-2640 v4 @ 2.40GHz
Stepping:            1
CPU MHz:             3400.000
CPU max MHz:         3400.0000
CPU min MHz:         1200.0000
BogoMIPS:            4794.94
Virtualization:      VT-x
L1d cache:           32K
L1i cache:           32K
L2 cache:            256K
L3 cache:            25600K
NUMA node0 CPU(s):   0,2,4,6,8,10,12,14,16,18,20,22,24,26,28,30,32,34,36,38
NUMA node1 CPU(s):   1,3,5,7,9,11,13,15,17,19,21,23,25,27,29,31,33,35,37,39
Flags:               fpu vme de pse tsc msr pae mce cx8 apic sep mtrr pge mca cmov pat pse36 clflush dts acpi mmx fxsr sse sse2 ss ht tm pbe syscall nx pdpe1gb rdtscp lm constant_tsc arch_perfmon pebs bts rep_good nopl xtopology nonstop_tsc cpuid aperfmperf pni pclmulqdq dtes64 monitor ds_cpl vmx smx est tm2 ssse3 sdbg fma cx16 xtpr pdcm pcid dca sse4_1 sse4_2 x2apic movbe popcnt tsc_deadline_timer aes xsave avx f16c rdrand lahf_lm abm 3dnowprefetch cpuid_fault epb cat_l3 cdp_l3 invpcid_single pti ssbd ibrs ibpb stibp tpr_shadow vnmi flexpriority ept vpid ept_ad fsgsbase tsc_adjust bmi1 hle avx2 smep bmi2 erms invpcid rtm cqm rdt_a rdseed adx smap intel_pt xsaveopt cqm_llc cqm_occup_llc cqm_mbm_total cqm_mbm_local dtherm ida arat pln pts flush_l1d

```

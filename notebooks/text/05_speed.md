## 5. Speed and memory (bonus: optimisation)

Measured on an Apple M4 with 16 GB, one 1024×768 photo at a time, including resizing and post-processing. Each row ran in its own process on an idle machine. The cell below repeats the timing on this runtime.

{{speed_table}}

MPS is Apple's GPU. "Peak process MB" includes about 270 MB for Python and its libraries. GMACs are billions of multiply-add operations.

**Why the smaller input is so effective.** The number of patches is $N=(S/14)^2$: 1,024 at 448 px and 576 at 336 px. The cost of the network is roughly $aN+bN^2$, so 44% fewer patches means at least 44% less work. Half precision then halves the weight memory.

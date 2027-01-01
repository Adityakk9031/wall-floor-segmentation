## 5. Speed and memory (bonus: optimisation)

Measured on a free Colab machine with a Tesla T4, one 1024×768 photo at a time, including resizing and post-processing. CUDA rows use the GPU, CPU rows only the processor. Each row ran in its own process. The cell below repeats the timing on this runtime.

{{speed_table}}

**The optimised version (D) is about 1.9 times faster than the main model on both the GPU and the CPU, and uses about 40% less GPU memory. It loses 0.011 mean IoU on the test set.** Half precision applies to the GPU only.

"Peak process MB" is ordinary memory and includes Python and its libraries. GMACs are billions of multiply-add operations.

**Why the smaller input is so effective.** The number of patches is $N=(S/14)^2$: 1,024 at 448 px and 576 at 336 px. The cost of the network is roughly $aN+bN^2$, so 44% fewer patches means at least 44% less work. Half precision then halves the weight memory.

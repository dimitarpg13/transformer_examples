# CUDA Kernels: A Deep Dive

*From the execution model to Tensor Cores, written for people who already know linear algebra, numerics and performance modeling, and want a working picture of how to write fast GPU kernels.*

New to the hardware terms (SM, warp, FMA, register file, FP32 lane, Tensor Core, HBM vs. VRAM vs. global memory)? Start with [§0](#0-vocabulary-the-hardware-on-one-page).

Companion notebook: **`CUDA_Kernels_Deep_Dive.ipynb`**. It runs every kernel shown here (CuPy `RawKernel`, real CUDA C++) and measures it on whatever GPU you have.

---

## Table of contents

0. [Vocabulary: the hardware on one page](#0-vocabulary-the-hardware-on-one-page)
1. [The mental model: a throughput machine](#1-the-mental-model-a-throughput-machine)
2. [Execution hierarchy: grid → cluster → block → warp → thread](#2-execution-hierarchy)
3. [The memory hierarchy](#3-the-memory-hierarchy)
4. [Performance models you can calculate with](#4-performance-models-you-can-calculate-with)
5. [Global memory: coalescing and vectorization](#5-global-memory-coalescing-and-vectorization)
6. [Shared memory: tiling, bank conflicts, swizzling](#6-shared-memory-tiling-bank-conflicts-swizzling)
7. [Occupancy, registers and latency hiding](#7-occupancy-registers-and-latency-hiding)
8. [Warp-level programming](#8-warp-level-programming)
9. [Case study 1: reduction, and why its numerics matter](#9-case-study-1-reduction)
10. [Case study 2: GEMM from 1% to cuBLAS-class](#10-case-study-2-gemm)
11. [Case study 3: softmax, online softmax, and FlashAttention](#11-case-study-3-softmax-online-softmax-flashattention)
12. [Tensor Cores: WMMA → mma.sync → wgmma → tcgen05](#12-tensor-cores)
13. [Asynchrony on Ampere, Hopper and Blackwell](#13-asynchrony-ampere-hopper-blackwell)
14. [Low-precision numerics](#14-low-precision-numerics)
15. [Beyond one kernel: launches, streams, graphs](#15-beyond-one-kernel)
16. [Compilation: PTX, SASS, and arch targets](#16-compilation-ptx-sass-arch-targets)
17. [Profiling and debugging](#17-profiling-and-debugging)
18. [The ecosystem: when not to write raw CUDA](#18-the-ecosystem)
19. [An optimization playbook](#19-an-optimization-playbook)
20. [References](#20-references)

---

## 0. Vocabulary: the hardware on one page

The rest of the guide uses these terms constantly. Numbers are for recent datacenter GPUs (A100 = sm_80, H100 = sm_90, B200 = sm_100); consumer parts differ in the details.

### Streaming Multiprocessor (SM)

The GPU's basic compute building block, and the closest analogue of a CPU core. A GPU is an array of identical SMs (A100: 108, H100: 132, B200: 148) that share one L2 cache and one pool of DRAM, the GPU's own memory (HBM on datacenter parts; see [Memory outside the SM](#memory-outside-the-sm-l2-device-memory-host-memory) below). Each SM has its own schedulers, register file, execution units, shared memory / L1 cache and Tensor Cores, and runs independently of the others.

```
┌──────────────────────── SM ────────────────────────┐
│  4 sub-partitions (SMSPs), each with:              │
│    • 1 warp scheduler (issues 1 instruction/cycle) │
│    • a 64 KB slice of the register file            │
│    • 32 FP32 lanes (16 on A100), INT32 lanes,      │
│      FP64 units, load/store and special-function   │
│      units                                         │
│    • 1 Tensor Core                                 │
│                                                    │
│  Shared by the 4 sub-partitions:                   │
│    • up to ~228 KB SRAM, split L1 / shared memory  │
│    • Blackwell: 256 KB Tensor Memory (TMEM)        │
│  Up to 64 warps = 2048 threads resident at once    │
└────────────────────────────────────────────────────┘
          ↕ all SMs share the L2 cache and HBM
```

A **thread block** always runs on exactly one SM, from start to finish. That is why threads in a block can share shared memory and synchronize with `__syncthreads()`, and threads in different blocks cannot. An SM can host several blocks at once if its registers, shared memory and thread slots allow (occupancy, §7). It differs from a CPU core in two ways: it has no large out-of-order machinery, and it keeps the state of up to 2048 threads in hardware at once (a CPU core keeps 1–2).

### Warp

A group of **32 threads** that the SM schedules and executes as one unit: one instruction is fetched and decoded, then executed for all 32 threads, each on its own registers (**SIMT**, single instruction multiple threads). Warps are formed implicitly from consecutive linearized thread indices (x fastest): threads 0–31 of a block are warp 0, 32–63 warp 1, and so on. A 256-thread block is 8 warps.

Each cycle, each of the 4 schedulers picks one *ready* warp among those resident and issues its next instruction. Because every resident warp's registers stay in the register file, switching between warps costs nothing. That is the mechanism behind latency hiding (§1). Coalescing (§5), divergence (§2) and shuffles (§8) are all decided per warp.

### Thread, lane, "CUDA core": three things people confuse

| Term | What it is | Software or hardware |
|---|---|---|
| **Thread** | one instance of your kernel function, with its own registers and indices | software |
| **Lane** (in a warp) | a thread's position 0–31 within its warp, `threadIdx.x % 32` for 1-D blocks | the slot it occupies |
| **FP32 lane** / "CUDA core" | one FP32 arithmetic unit (below) | hardware |

"CUDA core" is NVIDIA's marketing name for an FP32 lane. It is not a core in the CPU sense: it has no instruction fetch, scheduler or registers of its own. The SM is the core.

### FMA (fused multiply-add)

An **FMA** computes $d = a \times b + c$ as a single operation with **one rounding at the end**:

$$
\text{FMA:} \quad \mathrm{fl}(a b + c) \qquad\text{vs.}\qquad \text{separate multiply and add:} \quad \mathrm{fl}\big(\mathrm{fl}(a b) + c\big).
$$

The exact product $ab$ is kept internally at full width (for fp32, the whole 48-bit significand product), the addition is done on that exact value, and only the result is rounded. IEEE 754 has standardized FMA since 2008. In NVIDIA's machine code (SASS) it appears as `FFMA` (fp32), `DFMA` (fp64) and `HFMA2` (two fp16 FMAs on a pair packed into one 32-bit register). In PTX it is `fma.rn.f32` and its relatives.

**It is the unit of peak throughput.** An [FP32 lane](#fp32-lane) completes one FMA per clock, and an FMA is counted as **2 FLOPs**. That is the "× 2" in every peak-FLOPS formula, for example A100: 108 SMs × 64 lanes × **2** × 1.41 GHz ≈ 19.5 TFLOPS. The inner loops of dot products, GEMMs, convolutions and polynomial evaluation are all `acc += a * b`, one FMA per step. Compiled, `gemm_regtile` performs exactly 512 `fma.rn.f32` per k-tile (8 k-steps × its 8×8 micro-tile). Code made of lone adds or lone multiplies can reach at most half of peak.

**It is a latency chain.** A result is ready about 4 cycles after issue. A single accumulator, `acc = fma(a[k], b[k], acc)`, makes every step wait for the previous one. Fast kernels keep many **independent accumulators** per thread: the 8×8 tile in `gemm_regtile` is 64 independent FMA chains. This is Little's law (§4.2) applied to arithmetic.

**It is more accurate, and it exposes the rounding error of a product.** One rounding instead of two tightens the error bound. More usefully, FMA recovers the exact error of a rounded product:

```cpp
float p = a * b;            // rounded product
float e = fmaf(a, b, -p);   // exactly a*b - p (barring underflow)
```

so `p + e == a*b` exactly. This is Dekker's TwoProduct at the cost of one instruction, and it is the building block of double-float / double-double arithmetic and of compensated dot products (Ogita–Rump–Oishi). It is the multiplication counterpart of the Kahan summation in §9.

**The compiler fuses for you, which changes results.** By default `nvcc` and NVRTC **contract** `a * b + c` into an FMA (`-fmad=true`). GPU results can therefore differ in the last bits from a CPU build that does not contract. Occasionally contraction breaks code that relied on exact cancellation:

```cpp
float r = a * b - a * b;    // may become fmaf(a, b, -(a*b)): the rounding error of a*b, not 0
```

For control:

| You want | Use |
|---|---|
| no contraction anywhere | compile with `-fmad=false` |
| no contraction for one operation | `__fmul_rn(a, b)` and `__fadd_rn(x, y)`, which are never fused |
| a guaranteed FMA | `fmaf(a, b, c)` or `__fmaf_rn(a, b, c)` (also `_rz`, `_ru`, `_rd` rounding variants) |

This is the same family of bitwise-reproducibility issue as the atomics in §9 and the Tensor Core accumulation order below.

**Tensor Cores scale it up to matrices.** A Tensor Core instruction computes $D = AB + C$ on tiles. Each output element is a dot product plus an accumulator, a batch of multiply-adds, hence the name **MMA** (matrix multiply-accumulate). Tensor Core rates are counted the same way, 2 FLOPs per multiply-add.

### Register file

The **register file** is a large on-chip SRAM array in each SM that holds the registers of *every resident thread*. It is the fastest storage on the GPU: arithmetic instructions read their operands from it and write their results back to it directly.

- **Size:** 65 536 registers of 32 bits = **256 KB per SM**, split into four 64 KB banks, one per sub-partition. Across a whole GPU that is 27 MB (A100) or 33 MB (H100), the same order as the L2 cache.
- **Bandwidth:** an FP32 FMA reads three operands. 128 lanes × 3 operands × 4 B per cycle per SM, × 132 SMs × ≈1.75 GHz ≈ **350 TB/s** on H100, about 100× HBM bandwidth. This is why reusing data from registers is the top of every optimization hierarchy (§10.2).
- **Static partitioning:** the compiler fixes the number of registers per thread (at most 255). The SM allocates that many for each thread of a block when the block starts, and holds them until it finishes. Registers per thread × threads per block decide how many blocks fit (occupancy, §7).
- **No dynamic addressing:** registers have no addresses. A per-thread array indexed with a runtime value (`a[i]`) cannot live in registers and goes to *local memory*, which is DRAM-backed. When a kernel needs more registers than allowed, the compiler **spills** to local memory, which `ptxas -v` reports. See [the next entry](#registers-vs-the-per-thread-stack-local-memory).
- Registers are 32-bit. A double occupies a pair, and two FP16/BF16 values can be packed into one (`half2`, `bfloat162`).

Contrast with a CPU: an x86 core has 16 general-purpose and 16–32 vector architectural registers per thread. A GPU thread can have up to 255, and the SM holds registers for 2048 threads simultaneously, which is what makes free warp switching possible.

### Registers vs. the per-thread stack (local memory)

**The register file is not a stack, and it cannot act as one.** A stack needs addresses: a stack pointer that moves, and data reached at offsets from it. GPU registers have no addresses. `ptxas` assigns every value to a fixed physical register at compile time, and instructions name their registers directly (`FFMA R4, R2, R3, R4`). Nothing in the register file can be pushed, popped or indexed at run time.

Allocation is also static for the life of the kernel. If the point of peak register pressure needs 123 registers, every thread receives 123 when its block starts and keeps all of them until the block finishes. Nothing grows or shrinks with function calls, which is why the register count feeds directly into occupancy (§7).

**Each thread does have a stack, in local memory.** "Local" describes the *scope* (private to one thread), not the location. Physically, local memory is ordinary device memory, cached in L1 and L2. What ends up there:

| What | Why it goes to the stack |
|---|---|
| Register spills | the kernel needs more registers than the limit (255, or less under `__launch_bounds__` / `-maxrregcount`) |
| Arrays indexed at run time (`float a[8]; a[i]`) | registers cannot be indexed, so the array needs an address |
| Large structs, variables whose address is taken (`&x`) | anything that needs an address must live in memory |
| Real function calls: `__noinline__`, recursion, function pointers, virtual functions | arguments are passed in registers, but saved registers and call frames go on the stack |

Most device functions are inlined, so a typical kernel has no stack frame at all. `ptxas -v` (or `nvcc -Xptxas -v`) reports `N bytes stack frame, M bytes spill stores, K bytes spill loads` per kernel. In hot code all three should ideally be 0. For recursive code the compiler warns that the stack size cannot be determined statically.

Two hardware details:

- **Local memory is interleaved across threads.** Word *k* of thread 0's stack sits next to word *k* of threads 1, 2, 3, and so on. When all 32 lanes of a warp touch the same stack offset, the common case, the access coalesces like a well-behaved global load.
- **The driver reserves stack space for every thread that could be resident at once**, across the whole GPU. The per-thread size is set with `cudaDeviceSetLimit(cudaLimitStackSize, bytes)`; the default is small, about 1 KB. On an H100, 1 KB × 2048 threads per SM × 132 SMs is about 270 MB, so a large stack limit costs real device memory.

**The CPU analogy holds well.** On a CPU, registers are a small named set and the stack is ordinary memory that happens to be cached. A GPU works the same way, with two differences. Each thread gets far more registers (up to 255), held in hardware for 2048 threads per SM at once. And reaching the stack is expensive whenever it misses L1, so spills that would be harmless on a CPU can matter a lot on a GPU.

### FP32 lane

An **FP32 lane** is one 32-bit floating-point arithmetic pipeline. It completes one FP32 operation (add, multiply, or [FMA](#fma-fused-multiply-add), $a \cdot b + c$ with a single rounding) for one thread per clock cycle. It is pipelined: a result is ready after about 4 cycles, but a new operation can start every cycle.

- **Count:** 32 per sub-partition, 128 per SM, on H100 and B200, so a warp's FMA instruction issues in a single cycle. A100 has 16 per sub-partition (64 per SM), so a warp instruction occupies the lanes for 2 cycles.
- **Peak FP32 throughput** follows directly, counting an FMA as 2 FLOPs:

$$
P_{\text{FP32}} = N_{\text{SM}} \times (\text{lanes per SM}) \times 2 \times f_{\text{clock}}
$$

  where $N_{\text{SM}}$ is the number of SMs. A100: $108 \times 64 \times 2 \times 1.41\ \text{GHz} \approx 19.5$ TFLOPS. H100 SXM: $132 \times 128 \times 2 \times 1.98\ \text{GHz} \approx 67$ TFLOPS.
- **Neighbouring units:** INT32 lanes (integer and address arithmetic), FP64 units (64 per SM on H100; far fewer on consumer GPUs), **SFUs** for transcendental approximations (`__expf`, `rsqrt`; the `MUFU` instruction), and **load/store units** for memory instructions. All of these execute ordinary per-thread instructions and are collectively the "SIMT" or "CUDA core" side of the SM, as opposed to the Tensor Cores.

### Tensor Core

A **Tensor Core** is a fixed-function **matrix-multiply-accumulate** unit inside each SM sub-partition (one per sub-partition, 4 per SM, from Ampere on; Volta and Turing had 8 smaller ones per SM). It computes

$$
D = A B + C, \qquad A \in \mathbb{F}^{m \times k}, \quad B \in \mathbb{F}^{k \times n}, \quad C, D \in \mathbb{F}_{\text{acc}}^{m \times n}
$$

on small tiles as **one collective instruction**, where $\mathbb{F}$ is a low-precision input format and $\mathbb{F}_{\text{acc}}$ is usually FP32. What makes it a distinct kind of hardware:

1. **Granularity: a matrix, not a scalar.** An FP32 lane does one multiply-add per thread per cycle. A Tensor Core does a whole small matrix product. Programs see it through instruction shapes such as `m16n8k16` (Ampere `mma.sync`: a 16×8 output tile with depth 16, i.e. 2048 multiply-adds in one instruction) or `m64nNk16` (Hopper `wgmma`). The hardware executes such an instruction over several cycles.
2. **Throughput.** On A100, one Tensor Core performs 256 dense FP16 multiply-adds per clock, 1024 per SM, against 64 FP32 FMAs per SM on the FP32 lanes: **16× more**. H100 doubles the per-SM, per-clock Tensor Core rate again, which is why its BF16 peak (≈989 TFLOPS) is about 15× its FP32 peak (≈67 TFLOPS). Lower-precision inputs (FP8, FP4) and 2:4 structured sparsity multiply the rate further.
3. **Collective issue.** The operands are spread across the registers of many threads in a fixed layout, and all of them issue the instruction together: a warp of 32 threads on Volta to Ada (`wmma`, `mma.sync`), a warpgroup of 128 threads on Hopper (`wgmma`, which can read operands straight from shared memory), and a single thread on behalf of the whole CTA on Blackwell (`tcgen05.mma`, with the accumulator held in TMEM rather than registers).
4. **Mixed precision by design.** Inputs are FP16, BF16, TF32, FP8, FP6, FP4 or INT8 (depending on the generation). Products are summed in a multi-input adder tree and accumulated into a wider format, usually FP32. The order and intermediate rounding of those sums is implementation-defined, not a sequence of IEEE FP32 FMAs, so results can differ in the last bits from the same product computed on FP32 lanes. For FP8 on Hopper, the DeepSeek-V3 technical report observed that accumulation retained only about 14 bits of precision, and periodically moved partial sums into FP32 on the FP32 lanes to compensate.
5. **It only does MMA.** No elementwise math, no reductions other than the dot products inside the MMA, no control flow. Softmax, activations, scaling and type conversion around a matmul still run on the FP32 lanes and SFUs. This is why fused kernels (FlashAttention, GEMM epilogues) have to keep both kinds of unit busy.

§12 covers how each generation programs Tensor Cores; §14 covers the numerics of low-precision formats.

### Memory outside the SM: L2, device memory, host memory

**Device memory (global memory, VRAM, HBM).** The GPU's own DRAM, physically part of the GPU card or module and separate from the CPU's system RAM. The names overlap:

| Name | Meaning |
|---|---|
| **Global memory** / **device memory** | CUDA's names for it: what `cudaMalloc`, `torch.empty(device="cuda")` and `cp.empty` allocate, and what kernel pointer arguments point into |
| **VRAM** | the everyday name, common for consumer graphics cards |
| **HBM** (High Bandwidth Memory) | the technology used on datacenter GPUs: stacks of DRAM dies inside the GPU package, wired to the GPU die through a silicon interposer. The short, very wide connection is what gives 2–8 TB/s (A100 ≈2.0, H100 ≈3.35, B200 ≈8 TB/s) |
| **GDDR6 / 6X / 7** | the technology used on consumer cards: separate chips on the board around the GPU. Cheaper, with less bandwidth (roughly 0.5–1.8 TB/s on recent high-end cards) |

Every SM can read and write all of device memory, and every access goes through the shared L2 cache. Capacity ranges from 40–80 GB (A100, H100) to about 180–192 GB (B200). B200 is two dies joined by a die-to-die link, each with its own half of the HBM and L2. CUDA still presents it as one device with one address space.

Whether device memory is "fast" depends on the comparison:

- **Next to host memory, it is very fast.** Host-to-device copies cross PCIe (about 64 GB/s per direction for Gen5 x16) or NVLink-C2C on Grace-based systems (about 900 GB/s). HBM is 30–100× faster than PCIe, so data should stay resident on the GPU, with no `cudaMemcpy` in the hot loop.
- **Next to everything on the GPU chip, it is the slowest level**, with ≈500–800 cycles of latency:

| Level | Location | Bandwidth (approx.) |
|---|---|---|
| Register file | in each SM | ≈350 TB/s aggregate (H100) |
| Shared memory / L1 | in each SM | tens of TB/s aggregate |
| L2 cache | on the GPU die, shared by all SMs | ≈10–20 TB/s |
| **Device memory (HBM)** | in the GPU package | **2–8 TB/s** |
| Host memory | on the motherboard, via PCIe / NVLink-C2C | 0.06–0.9 TB/s |

When this guide calls a kernel **memory-bound**, or talks about minimizing HBM or DRAM traffic, it means device memory. The usual roofline (§4) uses its bandwidth as the memory roof.

**L2 cache.** On-die SRAM shared by all SMs (40 MB on A100, 50 MB on H100, ≈126 MB on B200). It caches device memory for every SM and is the point of coherence: atomics on global memory are performed there. Data reused across blocks, such as GEMM operand tiles read by many CTAs, is often served from L2 rather than HBM.

**Host memory.** The CPU's system RAM. Kernels normally cannot dereference ordinary host pointers. Data reaches the GPU through explicit copies or through managed memory (`cudaMallocManaged`), which migrates pages on demand. For asynchronous copies the host buffer must be **pinned** (page-locked, `cudaMallocHost`), so the GPU's DMA engines can read it directly.

---

## 1. The mental model: a throughput machine

A CPU core is built to make **one** instruction stream finish fast. It spends its transistors on large caches, branch predictors, out-of-order windows and speculation, all to *reduce* latency.

A GPU is built to finish **many** instruction streams in aggregate. Latency stays roughly where it is: a DRAM load still costs hundreds of nanoseconds. The GPU *hides* that latency by keeping thousands of threads resident and switching between them for free on every cycle. When one warp stalls on a load, the scheduler issues from another warp that is ready.

The whole discipline of CUDA performance follows from that:

| Principle | Consequence |
|---|---|
| Latency is hidden by parallelism, not removed | You need enough independent work in flight: threads × instruction-level parallelism × bytes per request |
| Arithmetic is cheap, data movement is expensive | Most kernels are memory-bound; the goal is to move fewer bytes, or move them more efficiently |
| Threads execute in lockstep groups of 32 (warps) | Memory access patterns and branches are judged *per warp*, not per thread |
| On-chip memory is small but very fast | Reuse data that has been loaded: registers > shared memory > L2 > HBM |

> **Rule of thumb:** before writing a kernel, work out the minimum bytes it must move and the FLOPs it must do. Divide each by the hardware peak. The larger of the two times is your speed-of-light target. Everything after that is closing the gap.

---

## 2. Execution hierarchy

```mermaid
graph TD
    G["Grid: one kernel launch"]
    C1["Cluster: optional, sm&#95;90 and later<br>CTAs scheduled together on one GPC"]
    B1["Thread block, also called CTA<br>runs on exactly one SM<br>shares shared memory, can call &#95;&#95;syncthreads"]
    W1["Warp: 32 threads<br>unit of scheduling and issue"]
    T1["Thread: own registers<br>and program counter"]
    G --> C1
    C1 --> B1
    B1 --> W1
    W1 --> T1
```

### Threads, blocks, grids

```cpp
__global__ void kernel(float* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;   // global index
    if (i < n) x[i] *= 2.f;
}
kernel<<<num_blocks, threads_per_block, dynamic_smem_bytes, stream>>>(x, n);
```

- A **thread block (CTA)** is placed on one **SM** and stays there until it finishes. Its threads share **shared memory** and can synchronize with `__syncthreads()`. Up to 1024 threads per block.
- Blocks of a grid are **independent**. They run in any order and with no guarantee that they are resident at the same time. This is what lets the same binary scale from a 20-SM laptop GPU to a 148-SM B200. Inter-block communication goes through global memory (atomics, or a second kernel), cooperative launches, or clusters.
- The **grid-stride loop** decouples the grid size from the problem size:

```cpp
for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n;
     i += (long long)blockDim.x * gridDim.x)
    c[i] = a[i] + b[i];
```

A good grid size for a grid-stride kernel is a small multiple of `num_SMs × max_resident_blocks_per_SM`.

### Warps and SIMT

The SM splits each block into **warps** of 32 consecutive threads (by linearized `threadIdx`, x fastest). A warp issues one instruction at a time for all of its active lanes. Modern SMs have **4 sub-partitions (SMSPs)**. Each SMSP has its own warp scheduler, register file slice and execution units, and issues up to one warp-instruction per cycle.

**Divergence.** If lanes of a warp take different branches, the warp executes both paths with lanes masked off:

```cpp
if (threadIdx.x % 2 == 0) a(); else b();   // every warp runs a() AND b(): 50% efficiency
if (threadIdx.x / 32 == 0) a(); else b();  // warp-uniform: no divergence
```

Since Volta, **independent thread scheduling** gives each thread its own program counter. Diverged lanes can interleave, which makes starvation-free intra-warp locks possible. The cost is that **warp-synchronous programming without explicit sync is undefined**. Use the `*_sync` intrinsics with masks, or `__syncwarp()`. Older code that relied on implicit lockstep (`volatile` shared memory in the last warp of a reduction) is broken on modern GPUs.

### Clusters (sm_90+)

Hopper added a level between grid and block: a **thread block cluster** of up to 8 CTAs (16 with a non-portable opt-in on H100/B200). The CTAs of a cluster are guaranteed to be co-scheduled on one GPC. They can read and write each other's shared memory (**distributed shared memory, DSMEM**) and synchronize with `cluster.sync()`. The main uses are TMA multicast (load a tile once, deliver it to several CTAs) and cross-CTA reductions without a trip through global memory.

---

## 3. The memory hierarchy

| Level | Scope | Size (order of magnitude) | Latency (cycles, approx.) | Notes |
|---|---|---|---|---|
| Registers | thread | 64K × 32-bit per SM (256 KB) | ≈0 (operand fetch) | Max 255 per thread. Spills go to "local" memory, which lives in DRAM and is cached |
| Shared memory / L1 | block / SM | up to 228 KB per SM (sm_90/sm_100) | ≈20–30 | Software-managed, 32 banks. Carved out of the same SRAM as L1 |
| Tensor Memory (TMEM) | CTA, sm_100 | 256 KB per SM | — | Blackwell datacenter only: Tensor Core accumulators live here, not in registers |
| L2 | device | 40–126 MB | ≈200–300 | Shared by all SMs. Point of coherence for atomics |
| HBM (global) | device | 40–192 GB | ≈500–800 | 2–8 TB/s |
| Constant | device, cached | 64 KB | fast if warp-uniform | Broadcast when all lanes read the same address |

Reference points (dense, approximate; check the vendor datasheet for your SKU):

| | A100 SXM (sm_80) | H100 SXM (sm_90) | B200 (sm_100) |
|---|---|---|---|
| SMs | 108 | 132 | 148 |
| FP32 lanes / Tensor Cores per SM | 64 / 4 | 128 / 4 | 128 / 4 |
| Peak FP32 (FP32 lanes) | ≈19.5 TFLOPS | ≈67 TFLOPS | — |
| HBM bandwidth | ≈2.0 TB/s | ≈3.35 TB/s | ≈8 TB/s |
| L2 | 40 MB | 50 MB | ≈126 MB |
| Shared memory per SM (max per block) | 164 KB (163 KB) | 228 KB (227 KB) | 228 KB (227 KB) |
| Dense BF16 Tensor Core | ≈312 TFLOPS | ≈989 TFLOPS | ≈2.25 PFLOPS |
| **Ridge point** BF16 FLOP/B | **≈150** | **≈300** | **≈280** |

The last row is the key number. A kernel needs that many FLOPs per byte of HBM traffic before it can become Tensor-Core-bound. Elementwise ops, norms, softmax, and attention decoding with small batches are nowhere close. Their performance is set by bytes moved.

**Memory spaces in code:**

```cpp
__global__ void k(const float* __restrict__ g) {   // global
    float r;                                        // register (unless spilled or dynamically indexed)
    __shared__ float s[256];                        // static shared
    extern __shared__ float dyn[];                  // dynamic shared, size given at launch
    float v = __ldg(&g[0]);                         // read-only data path (const __restrict__ usually suffices)
}
```

A local array indexed with a runtime-variable index (`float a[8]; a[i]`) is placed in **local memory** (DRAM-backed), not registers. Fully unrolled loops with compile-time indices keep it in registers. This is why GEMM micro-kernels unroll everything.

---

## 4. Performance models you can calculate with

### 4.1 Roofline

For a kernel doing $F$ FLOPs and moving $Q$ bytes to and from DRAM, define **arithmetic intensity** $I = F/Q$. Then

$$
P_{\text{attainable}} = \min\left(P_{\text{peak}}, I \cdot B_{\text{peak}}\right),
\qquad
t_{\min} = \max\left(\frac{F}{P_{\text{peak}}}, \frac{Q}{B_{\text{peak}}}\right).
$$

The **ridge point** $I^{\ast} = P_{\text{peak}} / B_{\text{peak}}$ separates memory-bound ($I \lt I^{\ast}$) from compute-bound ($I \gt I^{\ast}$). There is one roof per level of the hierarchy (L2 and shared memory have their own, much higher, bandwidths) and one per instruction type (FP32 SIMT vs Tensor Core).

**Worked intensities (fp32 unless noted):**

| Kernel | FLOPs | Min bytes | $I$ (FLOP/B) |
|---|---|---|---|
| `y = a*x + y` (n) | $2n$ | $12n$ | 0.17 |
| Softmax over $R\times C$ | $\approx 5RC$ | $8RC$ | ≈0.6 |
| LayerNorm | $\approx 8RC$ | $8RC$ | ≈1 |
| GEMM $M=N=K$ | $2N^3$ | $12N^2$ (fp32) | $N/6$ |
| GEMM $N=4096$, bf16 | $2N^3$ | $6N^2$ | ≈1365 |

GEMM's intensity grows linearly with $N$, which is why large matmuls are compute-bound and everything around them is memory-bound. **Fusion** (doing several ops while data is on-chip) is the tool that raises the intensity of the memory-bound parts.

### 4.2 Little's law: how much must be in flight

To sustain bandwidth $B$ against latency $L$, you need $B \cdot L$ bytes outstanding:

$$
\text{bytes in flight} = B \times L \approx 3.35\ \text{TB/s} \times 600\ \text{ns} \approx 2\ \text{MB (H100)}.
$$

Spread across 132 SMs, that is about **15 KB per SM in flight at all times**. One 4-byte load per thread across 2048 resident threads gives 8 KB. **Even full occupancy with scalar loads does not saturate HBM.** You need more bytes per request (`float4`: 16 B per thread), more independent loads per thread (unrolling, ILP), or asynchronous bulk copies (`cp.async`, TMA). This one calculation explains why vectorized loads and multi-element-per-thread kernels matter so much.

The same law applies to arithmetic. With FMA latency of ≈4 cycles and 4 SMSPs each issuing 1 instruction per cycle, you need ≥16 independent FMAs in flight per SM, through more warps or through more independent accumulators per thread.

### 4.3 Speed-of-light accounting

When you benchmark, always report **achieved / peak**:

- memory-bound: effective bandwidth $= Q_{\text{min}} / t$ against a measured device-to-device copy bandwidth (typically 85–92% of the datasheet number);
- compute-bound: achieved FLOP/s against cuBLAS on the same shape and dtype.

"3× faster than my previous version" means nothing if both versions are at 4% of peak.

---

## 5. Global memory: coalescing and vectorization

The memory system serves requests in **32-byte sectors**. L1/L2 cache lines are 128 B (4 sectors). When a warp executes a load, the hardware collects the 32 addresses and fetches the set of distinct sectors they touch.

| Warp access pattern (4-byte elements) | Sectors fetched | Useful bytes / fetched |
|---|---|---|
| `a[i]`: consecutive, aligned | 4 | 100% |
| `a[i + 1]`: consecutive, misaligned | 5 | 80% |
| `a[2*i]`: stride 2 | 8 | 50% |
| `a[8*i]` or wider stride | 32 | 12.5% |
| `a[0]` for all lanes (broadcast) | 1 | fine |
| `a[perm[i]]`: random gather | up to 32 | ≤12.5% |

The notebook measures effective bandwidth against stride. The curve falls by roughly 2× per doubling of stride and then flattens at about 1/8 of peak.

**Design rule:** map `threadIdx.x` to the **contiguous** (fastest-varying) dimension of whatever you read and write. In row-major GEMM, `threadIdx.x` should index columns of C. Getting it backwards (the `gemm_naive_bad` kernel in the notebook) costs an order of magnitude, with identical FLOPs.

**Structure of arrays vs array of structures.** `struct {float x, y, z;} p[n]; p[i].x` is a stride-3 access. Prefer `float x[n], y[n], z[n]`.

**Vectorized access.** `float4` / `int4` loads (`LDG.128`) move 16 B per thread per instruction. That means 4× fewer instructions and 4× more bytes in flight per request (see Little's law). They need 16-byte alignment, which `cudaMalloc`, CuPy and PyTorch allocations provide (256-byte aligned), and `n % 4 == 0` or a scalar tail loop. Blackwell-era CUDA 13 added 32-byte-aligned vector types for 256-bit loads.

**Read-only and streaming hints.** `const __restrict__` lets the compiler use the non-coherent read-only path (`ld.global.nc`). Cache-control intrinsics (`__ldcs`, `__stcs` for streaming, `__ldg`) and L2 persistence windows (`cudaAccessPolicyWindow`) are second-order tools. Use them after the access pattern is right.

---

## 6. Shared memory: tiling, bank conflicts, swizzling

### 6.1 Why tiling works

If each output needs data that many threads also need (GEMM, convolution, stencils, transpose), load it **once per block** into shared memory, `__syncthreads()`, and let every thread read it from there. Global traffic falls by the reuse factor.

The canonical pattern:

```cpp
for (int k0 = 0; k0 < K; k0 += TILE) {
    As[ty][tx] = A[row * K + k0 + tx];      // cooperative, coalesced load
    Bs[ty][tx] = B[(k0 + ty) * N + col];
    __syncthreads();                         // tile fully written before anyone reads
    for (int k = 0; k < TILE; ++k) acc += As[ty][k] * Bs[k][tx];
    __syncthreads();                         // everyone done reading before overwrite
}
```

Both barriers are required. Delete the first one and the result is wrong: threads read tile entries their neighbours have not written yet. A CPU emulation of the notebook's `gemm_smem` with that barrier removed gives errors of order 1 instead of 1e-6.

### 6.2 Banks

Shared memory is split into **32 banks**, each 4 bytes wide; successive 32-bit words go to successive banks:

$$
\text{bank}(\text{addr}) = \left\lfloor \frac{\text{addr}}{4} \right\rfloor \bmod 32 .
$$

In one cycle each bank serves one 32-bit word. If $k$ lanes of a warp hit **different words in the same bank**, the access is replayed $k$ times (a **$k$-way bank conflict**). Lanes reading the **same word** are broadcast and do not conflict.

**Transpose example.** A `float tile[32][32]`, read column-wise by a warp (`tile[lane][c]`):

$$
\text{bank} = (32\cdot \text{lane} + c) \bmod 32 = c \quad\Rightarrow\quad \text{32-way conflict.}
$$

Pad the row to 33 floats: $\text{bank} = (33\cdot\text{lane} + c) \bmod 32 = (\text{lane} + c) \bmod 32$, a permutation of all 32 banks, so the conflict disappears. The notebook times `PAD=0` against `PAD=1`.

For 64- and 128-bit accesses, the hardware processes the warp in 2 or 4 phases (16 or 8 lanes, so 128 B per phase). Conflicts are evaluated per phase.

### 6.3 Swizzling

Padding wastes memory and breaks the 16-byte alignment needed for vector or async copies. The production alternative is an **XOR swizzle**: store logical element $(r, c)$ at physical column $c \oplus f(r)$. For a 32×32 fp32 tile, $c \oplus r$ makes both row and column accesses conflict-free with zero padding. TMA on Hopper and Blackwell implements 32 B / 64 B / 128 B swizzle modes in hardware, and CuTe expresses them as `Swizzle<B, M, S>` layouts. If you read CUTLASS code, the strange index math is almost always a swizzle.

### 6.4 Shared memory configuration

- Static `__shared__` arrays are limited to 48 KB per block. Beyond that, use dynamic shared memory and opt in with `cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes)`.
- On sm_80+ the runtime reserves 1 KB of shared memory per block.
- The L1/shared split is configurable (`cudaFuncAttributePreferredSharedMemoryCarveout`).

### 6.5 `__syncthreads()` in depth

`__syncthreads()` is a **barrier for one thread block**: no thread in the block continues past it until every thread in the block has reached it. It is also a **memory fence**: writes to shared and global memory made before the barrier are visible to every thread in the block after it. Those two guarantees together are what make shared memory usable, because the warps of a block otherwise run independently, at different speeds.

**The two hazards.** A tiled loop (§6.1) needs two barriers per iteration:

- **Read-after-write**, the first barrier: the whole tile must be written before anyone reads it. Without it, a fast warp reads tile entries a slow warp has not written yet. Running `gemm_smem` through a CPU emulation with this barrier removed raised the maximum error from about 1e-6 to about 7.
- **Write-after-read**, the second barrier: everyone must have finished reading before the next iteration overwrites the tile. This bug is nastier because it often passes tests and appears only under different timing. The notebook's softmax `block_max` has a less obvious instance: it calls `__syncthreads()` *before* writing `scratch`, because `scratch` may still be in use from a previous call.

**Rules.**

1. **Every thread of the block must reach the same barrier.** A barrier inside an `if` is legal only when the condition evaluates the same way for the whole block. Otherwise the behaviour is undefined: typically a hang, or silently wrong results.

   ```cpp
   if (threadIdx.x < 128) __syncthreads();   // WRONG: half the block never arrives
   if (blockIdx.x == 0)   __syncthreads();   // fine: uniform across the block
   ```

   Watch out for an early `if (i >= n) return;` at the top of a kernel that synchronizes later. Guard the work instead, as the transpose kernels do: their loads and stores are bounds-checked, and the barrier is unconditional.
2. **Its scope is one block only.** It orders nothing between blocks. For that, end the kernel and launch another (the usual answer), use atomics with `__threadfence()`, use a cooperative launch with `grid.sync()`, or on sm_90+ use `cluster.sync()` within a thread-block cluster.

**Cost.** It compiles to a single `BAR.SYNC` instruction, which is cheap in itself. The real cost is that every warp waits for the slowest one, and the SM may have little else to issue meanwhile. Nsight Compute reports this as **Stall Barrier**. That is part of why reduction v2 (8 barriers, one per halving step) is slower than v3, which does most of its tree with warp shuffles and needs a single `__syncthreads()`. Double buffering in GEMM similarly removes one barrier per iteration and overlaps loads with compute.

**Related primitives.**

| Primitive | What it does |
|---|---|
| `__syncthreads_count(p)`, `_and(p)`, `_or(p)` | barrier plus a block-wide count / AND / OR of a predicate, in one instruction |
| `__syncwarp(mask)` | barrier and fence for the lanes of one warp; needed since Volta, where lanes of a warp can diverge and interleave |
| `__threadfence_block()`, `__threadfence()` | memory ordering only, no waiting, at block or device scope |
| `cooperative_groups::this_thread_block().sync()` | the same as `__syncthreads()`, in the Cooperative Groups API |
| `cuda::barrier` / `mbarrier` (sm_80+) | split arrive and wait: signal arrival, do other work, wait later. Also tracks completion of async copies (`cp.async`, TMA; §13) |
| named barriers (`bar.sync id, nthreads` in PTX) | synchronize a subset of warps, as in warp-specialized producer/consumer kernels |

**Debugging.** `compute-sanitizer --tool racecheck` finds shared-memory races, the symptom of a missing barrier. `--tool synccheck` finds barriers reached by only part of the block.

---

## 7. Occupancy, registers and latency hiding

**Occupancy** = resident warps per SM / maximum warps per SM (64 on sm_80, sm_90 and sm_100; 48 on sm_86/sm_89/sm_120). Residency is limited by whichever resource runs out first:

$$
\text{blocks/SM} = \min\left(
\left\lfloor \frac{T_{\max}}{T_{\text{blk}}} \right\rfloor,
\left\lfloor \frac{R_{\text{SM}}}{W_{\text{blk}} \cdot \lceil 32 r_{\text{thr}} \rceil_{256}} \right\rfloor,
\left\lfloor \frac{S_{\text{SM}}}{S_{\text{blk}} + 1\text{ KB}} \right\rfloor,
B_{\max}
\right)
$$

where $r_{\text{thr}}$ is registers per thread, rounded up to an allocation granularity (per warp, in units of 256 registers on recent architectures), $W_{\text{blk}}$ is warps per block, $R_{\text{SM}} = 65536$, and $B_{\max} = 32$ blocks.

**Worked example** (numbers from `ptxas -v` on the notebook's `gemm_regtile` for sm_80): 123 registers → 128 allocated per thread → 4096 per warp → 8 warps × 4096 = 32 768 per block → **2 blocks/SM = 16 warps = 25% occupancy**. Shared memory (8 KB + 1 KB per block) is not the limiter.

25% sounds bad, but this kernel is fast. **Occupancy is a means, not a goal.** Each thread holds an 8×8 accumulator tile and issues 64 independent FMAs per k-step. That is plenty of ILP, so it does not need many warps to hide FMA latency. Volkov's "Better performance at lower occupancy" (GTC 2010) is the classic argument: registers are the fastest memory you have, and spending them on per-thread reuse often beats spending them on more warps.

Knobs:

- `__launch_bounds__(maxThreadsPerBlock, minBlocksPerSM)` tells the compiler to cap registers so that this residency is achievable. It may cause spills.
- `-maxrregcount=N` caps registers for the whole compilation unit (blunt).
- `cudaOccupancyMaxPotentialBlockSize` / `cudaOccupancyMaxActiveBlocksPerMultiprocessor` compute this for you.
- Check spills: `ptxas -v` reports "bytes spill stores/loads". Any spill in a hot loop deserves attention.

**Diagnosing latency hiding.** In Nsight Compute, look at *Warp State Statistics*. If most cycles are "Stall Long Scoreboard" (waiting on L1TEX: global or local memory), you need more bytes in flight. If they are "Stall MIO Throttle" / "Short Scoreboard", shared memory or special-function units are saturated. "Stall Barrier" means warps wait at `__syncthreads()`, so the work between barriers is unbalanced.

---

## 8. Warp-level programming

Within a warp, threads can exchange registers directly, with no shared memory and no barrier:

| Intrinsic | Semantics |
|---|---|
| `__shfl_sync(mask, v, src)` | read `v` from lane `src` |
| `__shfl_down_sync(mask, v, d)` | read from lane `lane + d` (own value if out of range) |
| `__shfl_xor_sync(mask, v, m)` | read from lane `lane ^ m`: butterfly, every lane gets the result |
| `__ballot_sync(mask, pred)` | 32-bit mask of lanes where `pred` is true |
| `__any_sync`, `__all_sync` | warp-wide vote |
| `__match_any_sync(mask, v)` | lanes holding equal values (for aggregation) |
| `__reduce_add_sync(mask, v)` | hardware integer reduction (sm_80+) |
| `__syncwarp(mask)` | warp-level barrier and memory fence |

Warp reduction, in $\log_2 32 = 5$ steps:

```cpp
__device__ float warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_down_sync(0xffffffffu, v, off);   // lane 0 ends with the total
    return v;
}
```

Use `__shfl_xor_sync` instead when every lane needs the result (an all-reduce, as in softmax).

**Warp-aggregated atomics.** Instead of 32 `atomicAdd`s to one counter, elect a leader with `__ballot_sync` + `__ffs`, have it add `__popc(mask)`, and broadcast the base back. The compiler does this automatically for some simple patterns.

**Cooperative Groups** (`#include <cooperative_groups.h>`) wraps all of this in typed objects (`thread_block`, `tiled_partition<32>`, `cluster_group`, `grid_group`) with `.sync()`, `cg::reduce(tile, v, cg::plus<float>())`, and so on. It is clearer for new code; the raw intrinsics are what it compiles to.

---

## 9. Case study 1: reduction

Sum $n = 2^{24}$ floats. Minimum traffic: $4n$ bytes = 64 MB, about 20 µs on H100. The notebook implements this progression (after Mark Harris's classic "Optimizing Parallel Reduction in CUDA"):

| Version | Idea | What limits it |
|---|---|---|
| v0 `atomicAdd` per element | trivially correct | all atomics serialize on one L2 address |
| v1 smem tree, interleaved (`tid % (2s) == 0`) | one partial per block | divergence: active lanes are spread across all warps; slow modulo |
| v2 smem tree, sequential (`tid < s`) | active lanes contiguous | idle warps retire; but half the threads idle after step 1, plus `log2(256)` barriers |
| v3 grid-stride + `float4` + warp shuffle | each thread sums many elements in registers first; shuffles replace smem; one atomic per block | at or near HBM bandwidth |

The big step is **v3's first loop**. Work per thread is $O(n/P)$ sequential adds, which is free in a memory-bound kernel, and only $O(\log)$ cross-thread steps remain. This is **algorithm cascading**, Brent's theorem in practice.

### Numerics of reduction order

You will see different answers from v0, v2 and v3. All of them are "correct"; they sum in different orders. With unit round-off $u = 2^{-24}$ for fp32:

| Summation order | Worst-case error bound |
|---|---|
| Sequential (v0 is sequential in a nondeterministic order) | $\approx (n-1) u \sum \lvert x_i\rvert$ |
| Pairwise / tree (v1, v2 within a block) | $\approx \lceil \log_2 n \rceil u \sum \lvert x_i\rvert$ |
| Hybrid: serial chunks of length $m$, then a tree (v3) | $\approx (m + \log_2 (n/m)) u \sum \lvert x_i\rvert$ |
| Kahan-compensated serial chunks | $\approx (2u + O(m u^2)) \sum \lvert x_i\rvert$ + tree term |

On uniform $[0,1)$ data with $n \approx 10^5$, a run of these exact kernels gave an absolute error of ≈0.23 for the atomic version against $\approx 3\times10^{-5}$ for the tree versions (true sum ≈ 50 000). That is four orders of magnitude, from summation order alone. The notebook repeats the experiment at $n = 2^{24}$ on the GPU.

Two practical consequences for ML work:

1. **Atomics make results nondeterministic.** Float addition is not associative, and the order atomics land in varies run to run. That is why `torch.use_deterministic_algorithms(True)` disables certain kernels. For bitwise-reproducible reductions, write per-block partials to memory and reduce them in a fixed order (v1/v2 style, or v3 with partials instead of the final atomic).
2. **Accumulate in higher precision than you store.** Every serious bf16/fp16 kernel accumulates in fp32, and so do Tensor Cores. For long reductions, such as loss sums over huge batches or norms of large tensors, compensated or pairwise summation is cheap insurance.

---

## 10. Case study 2: GEMM

$C = AB$ with $A \in \mathbb{R}^{M\times K}$ and $B \in \mathbb{R}^{K\times N}$, row-major, fp32. FLOPs $= 2MNK$.

### 10.1 The progression

| Kernel (in the notebook) | Global intensity | Typical fraction of cuBLAS (fp32) |
|---|---|---|
| `gemm_naive_bad`: `threadIdx.x` → rows of C | uncoalesced, ≈0.25 FLOP/B at best | ≈1–2% |
| `gemm_naive`: `threadIdx.x` → columns of C | coalesced B and C, broadcast A; L1/L2 provide some reuse | ≈5–10% |
| `gemm_smem`: 32×32 shared tiles | $T/4 = 8$ FLOP/B | ≈15–25% |
| `gemm_regtile`: 128×128 block tile, 8×8 per thread | $\frac{BM\cdot BN}{2(BM+BN)} = 32$ FLOP/B | ≈50–75% |
| + warp tiling, double buffering, swizzled smem, autotuning | | ≈85–95% |
| Tensor Cores (TF32 / BF16 / FP8) | | a different roof entirely: 8–30× the FP32 peak |

(The fractions are indicative. The notebook measures the real numbers on your GPU.)

### 10.2 Why register tiling is the big step

In `gemm_smem`, every FMA needs **two shared-memory loads** (`As[ty][k]` is a broadcast, `Bs[k][tx]` is not), so shared-memory bandwidth becomes the roof.

In `gemm_regtile`, each thread loads a column fragment `a[0..7]` and a row fragment `b[0..7]` from shared memory, then performs an **outer product**, 64 FMAs on 16 loaded values:

$$
\text{FMA per smem load} = \frac{T_M T_N}{T_M + T_N} = \frac{64}{16} = 4 \quad\text{(vs. } \tfrac12 \text{ for the smem-tiled kernel).}
$$

That is 8× less shared-memory traffic per FLOP. The PTX confirms what the compiler did: 512 `fma.rn.f32` per k-tile and all fragment loads vectorized to `ld.shared.v4.f32`.

The hierarchy, which every fast GEMM (CUTLASS, Triton, cuBLAS) follows:

```
HBM ──(block tile BM×BK, BK×BN)──▶ shared memory ──(warp tile)──▶ registers ──▶ FMA / MMA
     reuse factor ~ BM, BN               reuse factor ~ warp tile        reuse ~ TM, TN
```

### 10.3 What the remaining 25–50% takes

1. **Warp tiling**: an intermediate level so each warp owns a contiguous sub-tile. This improves smem access patterns and maps directly onto Tensor Core fragments.
2. **Bank-conflict-free layouts**: the simple `tcol * TN + j` mapping in `gemm_regtile` produces 2–4-way conflicts on `Bs` reads, and the transposed store of `A` into `As` is 2-way conflicted. Interleaved thread-to-column mappings or swizzles fix both.
3. **Software pipelining / double buffering**: load tile $k+1$ (into registers, or with `cp.async` straight into a second smem buffer) while computing tile $k$. This hides global latency without needing more warps.
4. **Autotuning** BM, BN, BK, TM, TN, warps and stages per shape and GPU.
5. **Epilogue fusion**: apply bias, activation, scaling or the residual while C is still in registers. In practice this is often worth more than the last 5% of mainloop efficiency.
6. **Split-K / stream-K** for shapes with too few output tiles to fill all SMs (tall-skinny, small M decode GEMMs).

---

## 11. Case study 3: softmax, online softmax, FlashAttention

### 11.1 Three-pass vs. online

$\text{softmax}(x)_i = e^{x_i - m} / \sum_j e^{x_j - m}$ with $m = \max_j x_j$ (subtracting $m$ prevents overflow). The obvious algorithm takes three passes: max, sum, normalize. The unfused framework version launches several kernels and writes intermediates to HBM, so it moves roughly 4–5× the minimum bytes.

**Online softmax** (Milakov & Gimelshein, 2018) computes max and normalizer in **one** pass. Maintain $(m, d)$ with $d = \sum_{j \le i} e^{x_j - m}$:

$$
m_i = \max(m_{i-1}, x_i), \qquad d_i = d_{i-1} e^{m_{i-1} - m_i} + e^{x_i - m_i}.
$$

The key structural fact is that combining two partial states,

$$
(m_1, d_1) \oplus (m_2, d_2) = \left(M, d_1 e^{m_1 - M} + d_2 e^{m_2 - M}\right), \quad M = \max(m_1, m_2),
$$

is **associative and commutative** with identity $(-\infty, 0)$. It is a monoid, so it parallelizes exactly like the sum in §9: per-thread serial pass, warp butterfly with `__shfl_xor_sync`, then across warps through shared memory. The notebook's `softmax_online` does exactly this. Edge case: guard $M = -\infty$ (an empty or fully masked partial), otherwise $e^{-\infty - (-\infty)}$ is NaN.

### 11.2 From online softmax to FlashAttention

Attention for one query row: $o = \sum_j \text{softmax}(s)_j v_j$ with $s_j = q\cdot k_j / \sqrt{d}$. Extend the monoid state with the unnormalized output $\tilde{o}$:

$$
(m, d, \tilde{o}) \oplus (m', d', \tilde{o}') = \left(M, d e^{m-M} + d' e^{m'-M}, \tilde{o} e^{m-M} + \tilde{o}' e^{m'-M}\right), \qquad o = \tilde{o} / d.
$$

Now attention can be computed **one K/V tile at a time**, keeping $(m, d, \tilde{o})$ in registers and never materializing the $N\times N$ score matrix in HBM. That is FlashAttention: an IO-aware tiling made possible by a semiring-like algebraic identity. FA2 improved the work partitioning (parallelism over sequence length, fewer non-matmul FLOPs). FA3 used Hopper's asynchrony (TMA, wgmma, warp specialization, ping-pong scheduling of softmax and matmul) and FP8. FA4 targets Blackwell's TMEM and tcgen05 pipeline.

The general lesson: **find the associative operator, and the parallel algorithm and the fusion follow.** Running variance (Welford / Chan), log-sum-exp, top-k and scan-based kernels (selective SSMs, linear attention) all follow this template.

---

## 12. Tensor Cores

Tensor Cores execute small matrix-multiply-accumulates, $D = AB + C$, as a single warp-level (or larger) instruction.

| Generation | Arch | Programming interface | Granularity | Types (inputs → accum) |
|---|---|---|---|---|
| 1st–2nd | Volta / Turing (sm_70/75) | `wmma::` API, `mma.sync` PTX | warp | FP16 → FP16/FP32; INT8/4 (Turing) |
| 3rd | Ampere (sm_80/86) | `mma.sync`, `ldmatrix` | warp | + TF32, BF16, FP64, sparsity 2:4 |
| 4th | Hopper (sm_90a) | **`wgmma.mma_async`** | warpgroup (4 warps, 128 threads), operands from smem | + FP8 (E4M3, E5M2) |
| 5th | Blackwell (sm_100a) | **`tcgen05.mma`** | issued by a single thread for the CTA (or CTA pair); accumulator in **TMEM** | + FP6, FP4, block-scaled MXFP8/6/4 and NVFP4 |

### 12.1 WMMA: the portable entry point

```cpp
#include <mma.h>
using namespace nvcuda;
wmma::fragment<wmma::matrix_a, 16,16,16, __half, wmma::row_major> a;
wmma::fragment<wmma::matrix_b, 16,16,16, __half, wmma::row_major> b;
wmma::fragment<wmma::accumulator, 16,16,16, float> c;
wmma::fill_fragment(c, 0.f);
for (int k = 0; k < K; k += 16) {
    wmma::load_matrix_sync(a, A + tile_m*16*K + k, K);
    wmma::load_matrix_sync(b, B + k*N + tile_n*16, N);
    wmma::mma_sync(c, a, b, c);
}
wmma::store_matrix_sync(C + tile_m*16*N + tile_n*16, c, N, wmma::mem_row_major);
```

Fragments are **opaque**: the mapping of matrix elements to lanes and registers is unspecified, so you cannot do elementwise work on them portably. The notebook's `gemm_wmma` loads straight from global memory with no shared-memory reuse, so it is far from the Tensor Core roof. Compare it with cuBLAS fp16 (`cp.matmul` on half inputs) to see how much headroom the staging, pipelining and swizzling of §10.3 and §13 recover.

### 12.2 mma.sync and ldmatrix (Ampere)

`mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` has a **documented** fragment layout (PTX ISA, "Matrix Fragments for mma"), so epilogues can operate on registers directly. `ldmatrix.sync.aligned.x4` loads four 8×8 tiles from shared memory into exactly that layout, conflict-free when the smem layout is swizzled. FlashAttention-2 and most Ampere-era custom kernels live at this level.

### 12.3 wgmma (Hopper)

`wgmma.mma_async` is issued by a **warpgroup** of 128 threads. It reads B (and optionally A) **directly from shared memory** through a matrix descriptor, so operands do not have to be staged through registers. It is **asynchronous**: you issue it, keep working, and later `wgmma.commit_group` / `wgmma.wait_group`. Tiles go up to m64n256k16. Combined with TMA loads, this enables **warp specialization**: producer warps only issue TMA copies, and consumer warpgroups only issue MMAs, synchronized through `mbarrier`s in shared memory. `setmaxnreg` moves registers from producers to consumers. These features need the arch-specific target `sm_90a` (see §16).

### 12.4 tcgen05 (Blackwell datacenter)

- A **single thread** issues `tcgen05.mma` on behalf of the CTA. The accumulator lives in **Tensor Memory** (TMEM, 256 KB per SM), freeing registers for epilogue work. Data moves between TMEM and registers with `tcgen05.ld/st`, and TMEM is allocated explicitly (`tcgen05.alloc`).
- **2-CTA MMA** (`cta_group::2`): a CTA pair in a cluster cooperatively executes one larger MMA, with each CTA holding half the operands.
- **Block-scaled formats**: hardware applies per-block scale factors (e.g. one scale per 32 elements for MX formats, per 16 elements with an FP8 scale for NVFP4) inside the MMA.
- Consumer Blackwell (sm_120, RTX 50-series) does **not** have tcgen05 or TMEM. It uses an extended `mma.sync` path. Code written for sm_100a does not run there.

In practice, almost nobody writes wgmma or tcgen05 by hand. Use CUTLASS/CuTe, CuTe DSL, Triton, ThunderKittens or cuTile (§18), which encode the layouts, descriptors and pipelines.

---

## 13. Asynchrony: Ampere, Hopper, Blackwell

The arc of the last three generations is moving data **without occupying threads or registers**, so the SM's issue slots go to math.

### 13.1 `cp.async` (sm_80)

Copies global → shared directly, bypassing registers, and asynchronously:

```cpp
#include <cuda_pipeline.h>
__pipeline_memcpy_async(&smem[i], &gmem[i], 16);   // 4, 8 or 16 bytes
__pipeline_commit();
__pipeline_wait_prior(1);   // wait until at most 1 group is still in flight
__syncthreads();
```

This allows **multi-stage pipelines**: with $S$ smem buffers, tile $k+S-1$ is in flight while tile $k$ is consumed. Register pressure drops too, because data no longer passes through registers.

### 13.2 TMA and mbarrier (sm_90)

The **Tensor Memory Accelerator** is a DMA engine. One thread issues a copy of an entire multi-dimensional tile, described by a `CUtensorMap` (base, shape, strides, box size, swizzle mode) created on the host. The hardware does the address generation, bounds handling (out-of-bounds elements become zeros) and swizzling. Completion is signaled through a **transaction-count `mbarrier`** in shared memory: consumers wait until the expected number of bytes has arrived. TMA can also **multicast** one tile to all CTAs of a cluster, and do reductions on stores (`cp.reduce.async.bulk`).

### 13.3 Persistent and specialized kernels

Modern GEMM and attention kernels are often **persistent**: launch about one CTA per SM, and have each CTA loop over output tiles from a scheduler. This amortizes prologue and epilogue costs and lets the epilogue of tile $i$ overlap the mainloop of tile $i+1$. Blackwell adds **Cluster Launch Control** for hardware-assisted dynamic tile scheduling. Combined with warp specialization, a kernel looks more like a small dataflow machine (producer → MMA → epilogue stages linked by barriers) than a SIMT program.

### 13.4 Programmatic Dependent Launch

On sm_90+, PDL lets kernel $N+1$ start its prologue (smem setup, weight prefetch) while kernel $N$ is finishing, using `cudaGridDependencySynchronize()` / `griddepcontrol`. For chains of small kernels such as LLM decoding, this removes a meaningful fraction of the launch gaps.

---

## 14. Low-precision numerics

| Format | Bits (S/E/M) | Max normal | Rel. precision ($2^{-M}$) | Typical use |
|---|---|---|---|---|
| FP32 | 1/8/23 | 3.4e38 | 1.2e-7 | accumulators, master weights |
| TF32 | 1/8/10 | 3.4e38 | 9.8e-4 | FP32 GEMMs on Tensor Cores (`allow_tf32`) |
| BF16 | 1/8/7 | 3.4e38 | 7.8e-3 | training default |
| FP16 | 1/5/10 | 65504 | 9.8e-4 | inference; needs loss scaling in training |
| FP8 E4M3 | 1/4/3 | 448 | 0.125 | forward activations and weights |
| FP8 E5M2 | 1/5/2 | 57344 | 0.25 | gradients |
| FP4 E2M1 | 1/2/1 | 6 | 0.5 | inference (needs block scaling) |

Low-precision kernels follow a few rules:

- **Accumulate in FP32.** Tensor Cores do this natively. For an FP8 GEMM with K = 8192, accumulating in anything smaller would wipe out the result.
- **Scaling is part of the algorithm.** FP8 needs per-tensor, per-channel or per-block scales (delayed or current scaling). MX and NVFP4 formats put a shared scale on every 16–32-element block, applied inside the MMA on Blackwell. Your kernel's epilogue applies the output scale and the next layer's input quantization. Fusing quantization into the producer kernel saves a full read and write.
- **Transcendentals**: `__expf` / `__logf` / `__sinf` are SFU intrinsics that trade accuracy for speed (and `-use_fast_math` silently turns `expf` into `__expf` and flushes denormals). In memory-bound kernels like softmax, the precise `expf` is essentially free, so use it. `exp2f` with a pre-multiplied $\log_2 e$ is the standard FlashAttention trick.
- **FMA contraction** (`-fmad=true`, the default) fuses `a*b + c` into one rounding. That is usually more accurate, but it changes bitwise results relative to the CPU; see [FMA](#fma-fused-multiply-add) in §0 for the pitfalls and how to control it.

---

## 15. Beyond one kernel

- **Launch overhead** is a few microseconds per kernel. A decode step with hundreds of small kernels can be launch-bound. Remedies are fusion, **CUDA Graphs** (capture a sequence once and replay it with near-zero CPU overhead; `torch.cuda.graphs`, `torch.compile(mode="reduce-overhead")`), PDL and persistent megakernels.
- **Streams** give concurrency between independent kernels and copies. Use pinned host memory (`cudaMallocHost`) for async H2D/D2H.
- **Kernel-level timing**: use CUDA events around the launch, after warm-up, and average many iterations. The first launch includes JIT/module loading. Lock clocks (`nvidia-smi -lgc`) for stable microbenchmarks; boost clocks drift with temperature.
- **Wave quantization**: a grid of $B$ blocks on an SM array that holds $W$ blocks per wave runs in $\lceil B/W \rceil$ waves. 133 tiles on 132 SMs takes two waves, so the last wave runs at 1/132 utilization. This is why tile-size choice depends on matrix shape, and why stream-K exists.

---

## 16. Compilation: PTX, SASS, arch targets

```
.cu ──(NVCC front end / NVRTC)──▶ PTX (virtual ISA, forward-compatible)
                                   │
                                   └─(ptxas, ahead of time or driver JIT)──▶ SASS (real ISA for one SM version)
```

- **PTX** is a stable virtual ISA, and the driver can JIT it for newer GPUs. **SASS** is the actual machine code, specific to one architecture family. A fatbinary usually carries SASS for the targets you care about plus PTX for the newest one, for forward compatibility.
- `-gencode arch=compute_90,code=sm_90` builds SASS for sm_90. Arch-**specific** features (wgmma, setmaxnreg on Hopper; tcgen05 on Blackwell) need the **`a`** suffix (`sm_90a`, `sm_100a`), which produces code that is *not* forward-compatible. CUDA 12.9 introduced **family-specific `f`** targets (e.g. `sm_100f`) that run across one architecture family.
- Inspect what you got: `nvcc -Xptxas -v` (registers, smem, spills), `cuobjdump -sass`, `nvdisasm`, or Compiler Explorer (godbolt.org) with NVCC. Compile with `-lineinfo` so Nsight Compute maps SASS back to source lines.
- **Runtime compilation** (NVRTC) is what CuPy `RawKernel`, PyTorch `load_inline`/`torch.cuda.jiterator`, and the companion notebook use. Code is compiled for the exact GPU at first use and cached.

Useful SASS vocabulary: `LDG`/`STG` (global), `LDS`/`STS` (shared), `LDGSTS` (`cp.async`), `UTMALDG` (TMA), `HMMA`/`IMMA` (Tensor Core MMA), `FFMA`, `MUFU` (SFU transcendental), `BAR.SYNC`, `SHFL.BFLY`/`SHFL.DOWN`, `.128` suffix = vectorized 16-byte access.

---

## 17. Profiling and debugging

### 17.1 Two tools, two questions

| Tool | Question | Command |
|---|---|---|
| **Nsight Systems** (`nsys`) | *Where* does the time go across the whole program? CPU/GPU timeline, launch gaps, memcpys, NCCL, streams | `nsys profile --stats=true -o prof python train.py` |
| **Nsight Compute** (`ncu`) | *Why* is this one kernel slow? | `ncu --set full -k regex:gemm -c 3 -o rep python bench.py` |

Always start with `nsys`. It is common to optimize a kernel that turns out to be 3% of the step.

### 17.2 Reading an Nsight Compute report

1. **GPU Speed Of Light**: compute (SM) % and memory % of peak. If both are low, it is a latency or occupancy problem, or the grid is too small. If one is high, you know which roof you are against.
2. **Memory Workload Analysis**: bytes per level, L1/L2 hit rates, and **sectors per request** (ideal: 4 for 32 lanes × 4 B). Shared-memory bank conflicts are reported directly.
3. **Warp State Statistics**: stall reasons (see §7).
4. **Occupancy**: theoretical vs achieved, and the limiting resource.
5. **Source / SASS view** (needs `-lineinfo`): per-line stall sampling. This is where "this loop is waiting on that load" becomes visible.

Handy raw metrics (`ncu --metrics ...`):

```
sm__throughput.avg.pct_of_peak_sustained_elapsed
dram__throughput.avg.pct_of_peak_sustained_elapsed
l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum
smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct
sm__warps_active.avg.pct_of_peak_sustained_active          # achieved occupancy
```

### 17.3 Correctness tooling

- `compute-sanitizer --tool memcheck` (out-of-bounds, misaligned), `--tool racecheck` (shared-memory races, i.e. a missing `__syncthreads`), `--tool synccheck` (illegal barrier use, e.g. `__syncthreads` in divergent code), `--tool initcheck` (reads of uninitialized global memory).
- `CUDA_LAUNCH_BLOCKING=1` makes errors surface at the faulting launch instead of a later synchronize.
- Always check `cudaGetLastError()` after launches in C++. In Python frameworks, errors appear at the next sync.
- Test against a float64 reference with tolerances derived from the error analysis, not a magic `1e-5`. Test non-multiple-of-tile sizes and tiny sizes (n = 1, 5, 31, 33).

---

## 18. The ecosystem

Raw CUDA C++ is the right tool when you need full control, or when you are learning. For production kernels, it is usually not the most productive layer:

| Layer | What it is | When to use it |
|---|---|---|
| **cuBLAS / cuBLASLt, cuDNN, cuFFT, CUB, Thrust** | vendor libraries | standard ops. cuBLASLt for GEMM + epilogue fusion; CUB for scan, sort, reduce primitives |
| **Triton** | Python DSL, *block-level* programs; the compiler handles intra-block layout, smem and pipelining | the default for custom fused kernels in PyTorch land (`torch.compile` generates Triton) |
| **CUTLASS / CuTe (C++)** | templates for GEMM/conv mainloops and epilogues. CuTe's layout algebra (shape : stride, composition, swizzles) is worth learning on its own | peak-performance GEMM, attention and grouped-GEMM variants; direct access to wgmma/tcgen05/TMA |
| **CuTe DSL (Python, CUTLASS 4)** | CuTe abstractions with Python authoring and JIT | CUTLASS-level control without C++ template compile times |
| **CUDA Tile / cuTile Python** | NVIDIA's tile-based model, introduced in CUDA 13.1: a new virtual ISA (Tile IR) plus a Python DSL; later releases added a C++ form and interop with SIMT libraries | Triton-like productivity on NVIDIA's official stack; Ampere, Ada and Blackwell targets |
| **ThunderKittens, TileLang, Gluon** | tile-centric research and production DSLs | attention and other kernels with fine-grained Hopper/Blackwell control |
| **CuPy RawKernel, PyTorch `load_inline`, Numba-CUDA, `cuda.core`** | ways to JIT raw CUDA from Python | prototyping and teaching (the notebook uses CuPy) |

A reasonable workflow: prototype the algorithm in PyTorch → write it in Triton → if it is a hot GEMM- or attention-shaped kernel and Triton leaves performance on the table, go to CUTLASS/CuTe → raw CUDA/PTX only for the parts nothing else expresses.

---

## 19. An optimization playbook

1. **Measure end to end first** (`nsys`). Find the kernels that matter.
2. **Compute the speed of light** for each: minimum bytes, FLOPs, and therefore memory- or compute-bound.
3. **Memory-bound?**
   - Coalesce. `threadIdx.x` goes on the contiguous dimension.
   - Vectorize (16-byte loads), and do several elements per thread.
   - **Fuse** with neighbors to eliminate HBM round-trips. This is usually the biggest win.
   - Reduce bytes: lower-precision storage, recomputation instead of materialization.
4. **Compute-bound?**
   - Use Tensor Cores (TF32/BF16/FP8) if the numerics allow.
   - Tile hierarchically (smem → warp → registers) to raise on-chip reuse.
   - Pipeline loads (`cp.async`/TMA, multiple stages) to hide latency.
5. **Latency-bound** (neither roof near): more parallelism (grid size, split-K), more ILP, more bytes in flight, check the occupancy limiter, kill spills.
6. **Small and launch-bound**: CUDA Graphs, fusion, persistent kernels, PDL.
7. **Verify** against a high-precision reference on awkward sizes, and run `compute-sanitizer`.
8. **Report % of speed of light**, not just speedups.

### Quick checklist for a new kernel

- [ ] 64-bit index math where `n` can exceed $2^{31}$
- [ ] Bounds checks or a tail loop; tested on non-multiple sizes
- [ ] Coalesced global access for every load *and* store
- [ ] `__syncthreads()` before reading and before overwriting shared memory; never inside divergent code
- [ ] Every warp-collective (`__shfl_*_sync`, wmma) executed by all lanes named in the mask
- [ ] No bank conflicts in the hot loop (or a known, accepted degree)
- [ ] `ptxas -v`: no spills; registers and occupancy understood
- [ ] FP32 accumulation; summation order and determinism understood
- [ ] Benchmarked after warm-up with events; compared to the roofline and to the library equivalent

---

## 20. References

**Official documentation**
- CUDA C++ Programming Guide: https://docs.nvidia.com/cuda/cuda-c-programming-guide/
- CUDA C++ Best Practices Guide: https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/
- PTX ISA (mma, wgmma, tcgen05, cp.async.bulk, mbarrier): https://docs.nvidia.com/cuda/parallel-thread-execution/
- Hopper and Blackwell tuning guides: https://docs.nvidia.com/cuda/hopper-tuning-guide/ and https://docs.nvidia.com/cuda/blackwell-tuning-guide/
- Nsight Compute profiling guide: https://docs.nvidia.com/nsight-compute/ProfilingGuide/

**Classic and essential reading**
- M. Harris, *Optimizing Parallel Reduction in CUDA*: https://developer.download.nvidia.com/assets/cuda/files/reduction.pdf
- V. Volkov, *Better Performance at Lower Occupancy*, GTC 2010
- S. Williams, A. Waterman, D. Patterson, *Roofline: An Insightful Visual Performance Model*, CACM 2009
- S. Boehm, *How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance*: https://siboehm.com/articles/22/CUDA-MMM
- M. Milakov, N. Gimelshein, *Online normalizer calculation for softmax*, arXiv:1805.02867
- T. Dao et al., *FlashAttention* (1, 2, 3): arXiv:2205.14135, 2307.08691, 2407.08608
- N. Higham, *Accuracy and Stability of Numerical Algorithms*, ch. 4 (summation)

**Libraries and DSLs**
- CUTLASS and CuTe: https://github.com/NVIDIA/cutlass
- Triton: https://triton-lang.org
- ThunderKittens: https://github.com/HazyResearch/ThunderKittens
- CUDA Tile / cuTile Python: see the CUDA 13.1+ release notes and https://developer.nvidia.com/blog/focus-on-your-algorithm-nvidia-cuda-tile-handles-the-hardware
- GPU MODE lectures and kernel-writing community: https://github.com/gpu-mode

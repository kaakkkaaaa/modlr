# Part 10: GPU programming

A GPU runs one small function, a kernel, on thousands of threads at once. Mojo writes kernels as ordinary `def` functions and launches them from host code through a `DeviceContext`. This part goes from finding your GPU to a matrix multiplication that runs more than twice as fast as the naive version, and shows how to check every kernel against the CPU.

_Estimated time: 8–10 hours · Prerequisites: Parts 1–9, a supported GPU (NVIDIA, AMD or Apple silicon)_

Guide: [Part 10](https://claude.ai/artifact/76skpa3yrc1XGsrGXB4qf5#part-10)

The GPU APIs come from the `max` package, not `std`. Add it before step 10.1: `pixi add "max=26.7.*"` (the stable MAX release that pairs with Mojo 1.2.0).

## Goals

- Set up the `max` package, detect a GPU, and explain SMs, warps, SIMT and the GPU memory hierarchy.
- Write kernels, launch them with 1D, 2D or 3D grids, and compute each thread's index with bounds checks.
- Move data with `HostBuffer` and `DeviceBuffer`, and use `synchronize()` correctly with the asynchronous stream.
- Index 1D and 2D data through `TileTensor` views and pass correctly typed arguments to kernels.
- Cooperate inside a block with shared memory, `barrier()`, warp shuffles, block reductions and atomics.
- Optimize a matmul with coalescing, shared-memory tiling and register tiling, and measure it honestly.
- Find the common GPU bugs (wrong grid, missing guard, missing synchronize, races) and know which debugging tools your GPU supports.

## Steps

| Done | Step | Topic | My file |
|:---:|---|---|---|
| [ ] | 10.1 | Setup and finding your GPU | `s01_setup.mojo` |
| [ ] | 10.2 | How a GPU works | `s02_how_gpu_works.mojo` |
| [ ] | 10.3 | Your first kernel | `s03_first_kernel.mojo` |
| [ ] | 10.4 | Grid and block dimensions | `s04_grid_block.mojo` |
| [ ] | 10.5 | Host memory and device memory | `s05_host_device_memory.mojo` |
| [ ] | 10.6 | Vector addition, end to end | `s06_vector_add.mojo` |
| [ ] | 10.7 | TileTensor and layouts | `s07_tiletensor.mojo` |
| [ ] | 10.8 | Kernel arguments, origins and compile-time checks | `s08_kernel_args.mojo` |
| [ ] | 10.9 | Shared memory and `barrier()` | `s09_shared_memory.mojo` |
| [ ] | 10.10 | Block and warp operations | `s10_block_warp.mojo` |
| [ ] | 10.11 | Atomics and race conditions | `s11_atomics.mojo` |
| [ ] | 10.12 | Matrix multiplication, step by step | `s12_matmul.mojo` |
| [ ] | 10.13 | Debugging and correctness | `s13_debugging.mojo` |
| [ ] | 10.14 | Where to go next | `s14_next.mojo` |

File names are suggestions. Keep them as valid identifiers (letters, digits, `_`, no leading digit) so they stay importable.

## Notes

<!-- What clicked, what confused me, links. One subsection per step works well. -->

## Checkpoint

Answer in your own words before opening the answers in the guide.

1. A kernel processes 5,000 elements with blocks of 256 threads. What do you pass as `grid_dim`, how many threads run, and what must the kernel contain?

   > _My answer:_

2. Why does `ctx.enqueue_function[k](buf, n, grid_dim=4, block_dim=256)` fail to compile when `n` is an `Int`, and how do you fix it?

   > _My answer:_

3. This host code prints zeros some of the time. Why? `ctx.enqueue_function[k](...)`, then `ctx.enqueue_copy(dst_buf=host, src_buf=dev)`, then `print(host[0])`.

   > _My answer:_

4. What two guarantees does `barrier()` give, and what goes wrong if you put it inside `if thread_idx.x < 128:` in a block of 256 threads?

   > _My answer:_

5. In a row-major matrix kernel, why should `thread_idx.x` select the column rather than the row?

   > _My answer:_

6. Write the body of a kernel that counts how many elements of a 1D `Int32` input are negative, into a one-element counter. Then name a faster design.

   > _My answer:_

7. Why did the shared-memory tiled matmul not beat the coalesced one on the M3 Pro, while the block-tiled one was about 1.7 times as fast?

   > _My answer:_

8. Exercise: write a kernel that computes `out[i] = in[i] - mean` for a 1,000,000-element vector, with the mean computed on the GPU. How many kernels do you need, and why? Verify against the CPU.

   > _My answer:_

## Docs

- [Get started with GPU programming](https://max.modular.com/gpu/intro-tutorial/)
- [Intro to GPUs](https://max.modular.com/gpu/architecture/)
- [GPU programming fundamentals](https://max.modular.com/gpu/fundamentals/)
- [GPU block and warp operations and synchronization](https://max.modular.com/gpu/block-and-warp/)
- [GPU debugging](https://max.modular.com/gpu/debugging/)
- [GPU errors](https://max.modular.com/develop/debugging-gpu/)
- [Hardware compatibility](https://max.modular.com/gpu/hardware-compatibility/)
- [Optimize custom ops for GPUs with Mojo](https://max.modular.com/develop/custom-ops-matmul/)
- [Mojo GPU Puzzles](https://puzzles.modular.com/)

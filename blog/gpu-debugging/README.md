*Written December 2026 for Mojo 1.2.0. Every program and tool output in this post comes from a real run on NVIDIA GPUs in Google Colab: a Tesla T4 for the programs and sanitizers, and an L4 for the debugger session. The setup was CUDA driver 580.82.07, `compute-sanitizer` 2025.3.1 and `cuda-gdb` 13.0. Long sanitizer reports are trimmed where marked.*

When a CPU program has a bug, it usually tells you. It crashes, prints a stack trace, or fails a test. GPU programs are less polite. A kernel can read memory it doesn't own and still return the right answer. It can lose most of its work and finish without complaint. It can wait forever for threads that are waiting somewhere else.

Today we'll look at four bugs that come up in almost every GPU codebase. For each one we'll write a small Mojo program that reproduces it, run it on an NVIDIA GPU, find the cause, and fix it. Along the way we'll use the two tools NVIDIA provides for this: `compute-sanitizer`, which watches every memory access and barrier, and `cuda-gdb`, a debugger that can stop inside a running kernel.

## Why GPU Bugs Are Harder

Four things make GPU debugging different from CPU debugging:

- **Thousands of threads run the same code at once.** A bug might affect only 24 of them, or only the last block, or only the threads whose index happens to collide.
- **Work is queued, so errors arrive late.** `ctx.enqueue_function(...)` doesn't run your kernel and wait. It puts the kernel in a queue and returns immediately. If the kernel fails, you usually hear about it at `ctx.synchronize()`, which may be many lines after the real mistake.
- **Out-of-bounds access rarely crashes.** Reading or writing slightly past the end of a GPU buffer usually just touches whatever happens to be there.
- **Timing matters.** Threads that share data can interleave differently from one run to the next. You'll see that below: seven runs of the same buggy kernel gave six different wrong answers.

Here is the map we'll fill in:

| Symptom | Likely cause | Tool that finds it |
|---|---|---|
| Tests pass, but nearby data gets corrupted | More threads than data, no bounds check | `compute-sanitizer --tool memcheck` |
| Wrong values in some positions | Index math | `cuda-gdb` (stop inside the kernel, print the index) |
| Program hangs, or barrier errors | Threads disagree about which barrier to wait at | `compute-sanitizer --tool synccheck`, or `cuda-gdb` |
| Counts or sums too small, and different every run | Several threads updating one value | `compute-sanitizer --tool racecheck` |

## The Toolbox

### compute-sanitizer

`compute-sanitizer` ships with the CUDA toolkit. It runs your program with extra checks around every memory access and barrier, and reports problems **even when the output is correct**. Build your Mojo program into a binary first, then put the sanitizer in front of it:

```bash
mojo build my_kernel.mojo -o my_kernel
compute-sanitizer --tool memcheck  ./my_kernel   # out-of-bounds and invalid memory access
compute-sanitizer --tool racecheck ./my_kernel   # shared-memory data races
compute-sanitizer --tool synccheck ./my_kernel   # misused barriers
compute-sanitizer --tool initcheck ./my_kernel   # reads of uninitialized device memory
```

For `memcheck`, also set `MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT=0`. By default, Mojo reserves one large block of GPU memory and hands out buffers from inside it. An overrun then lands in memory your program still owns, and the sanitizer can't tell anything is wrong. Setting the variable to `0` makes each buffer a separate allocation.

### cuda-gdb

`mojo debug --cuda-gdb` starts NVIDIA's debugger on your program. With `--break-on-launch` it stops at the first line of every kernel, which is the only practical way to catch a kernel that runs for microseconds:

```bash
mojo debug --cuda-gdb --break-on-launch my_kernel.mojo
```

In this mode Mojo compiles with optimizations off and full debug info (the debugger log shows it running `mojo run -O0 --debug-level=full`), so local variables stay visible. Once you're stopped inside a kernel, these are the commands you'll use most:

| Command | What it does |
|---|---|
| `info cuda threads` | List the GPU threads and the line each is on |
| `cuda thread (0,1,0)` | Look through the eyes of thread x=0, y=1 |
| `break my_kernel.mojo:18` | Stop when any thread reaches line 18 |
| `continue` / `next` / `step` | Run on / one line / into a call |
| `print i` | Show a local variable |

**A warning about older GPUs:** on a Tesla T4 (compute capability 7.5), Mojo 1.2.0's debug builds failed. Both `mojo build -g` and `mojo debug --cuda-gdb` stopped with `ptxas ... error: Feature 'Defining labels in .section' requires PTX ISA .version 7.0 or later`. The same session worked on an L4 (compute capability 8.9). If you're on Colab, pick an L4 or newer for debugging.

Now let's break some kernels.

## Bug 1: More Threads Than Data

The most common GPU bug starts with a reasonable decision. You want 1000 threads, but threads come in blocks, and block sizes are usually powers of two like 256. So you round up:

```
blocks  = (1000 + 256 - 1) // 256 = 4
threads = 4 × 256 = 1024
```

Now there are **24 threads too many**. Here is a kernel that scales a vector and forgets about them:

```mojo
def scale_unguarded(
    y: Pointer[Scalar[dtype], MutAnyOrigin],
    x: Pointer[Scalar[dtype], MutAnyOrigin],
    factor: Float32,
):
    var i = block_idx.x * block_dim.x + thread_idx.x
    y[unsafe_offset=i] = x[unsafe_offset=i] * factor  # no check on i
```

Global thread IDs 1000 to 1023 write past the end of `y`. Those are threads 232 to 255 of block 3. To make the damage visible, the example allocates `y` with 64 extra slots after the real data. Those slots stand in for "some other buffer of yours that happens to live next door". They're filled with a sentinel value, `-1.0`, and checked after the kernel runs:

```mojo
var y = ctx.enqueue_create_buffer[dtype](N + PAD)  # 1000 outputs + 64 neighbours
y.enqueue_fill(SENTINEL)
```

On a Tesla T4:

```
Running on: Tesla T4 (cuda)
N = 1000, launching 4 blocks x 256 threads = 1024 threads
unguarded: results correct = True, neighbour values overwritten = 24 of 64
guarded  : results correct = True, neighbour values overwritten = 0 of 64
```

Read the first result line carefully. **All 1000 results are correct**, so a test that checks the results passes. Meanwhile 24 neighbouring values were silently overwritten, one per extra thread. In a real program that neighbour could be your model weights, or another layer's activations.

### Catching it with memcheck

Run with `--exact` and the example allocates exactly 1000 elements, with no padding, so the extra threads go past the end of the real allocation. Under `memcheck`:

```
$ mojo build out_of_bounds.mojo -o out_of_bounds
$ MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT=0 \
    compute-sanitizer --tool memcheck ./out_of_bounds --exact
========= COMPUTE-SANITIZER
Running on: Tesla T4 (cuda)
N = 1000, launching 4 blocks x 256 threads = 1024 threads
========= Invalid __global__ read of size 4 bytes
=========     at out_of_bounds_scale_unguarded6A6AoA6A_1981193a78ec4f62+0x80
=========     by thread (232,0,0) in block (3,0,0)
=========     Access to 0x78ae07001fa0 is out of bounds
=========     and is 1 bytes after the nearest allocation at 0x78ae07001000 of size 4,000 bytes
=========
  ... the same report for threads (233,0,0) to (255,0,0) in block (3,0,0) ...
========= Program hit CUDA_ERROR_LAUNCH_FAILED (error 719) due to "unspecified launch failure" on CUDA API call to cuEventQuery.
  ...
========= ERROR SUMMARY: 29 errors
```

Each part of the report helps:

- **Invalid __global__ read of size 4 bytes:** a kernel read one `Float32` it doesn't own. It's a *read* because `x[i]` is evaluated before the write to `y[i]`.
- **by thread (232,0,0) in block (3,0,0):** the exact culprit. Block 3, thread 232 is global ID 3 × 256 + 232 = 1000, the first thread with no data.
- **of size 4,000 bytes:** the 1000-float buffer it overran.
- **29 errors:** 24 bad reads (one per extra thread), plus follow-on errors from the launch that the sanitizer then aborted.

Now the catch. Run `memcheck` on the *padded* version (without `--exact`), which really does overwrite 24 values:

```
unguarded: results correct = True, neighbour values overwritten = 24 of 64
guarded  : results correct = True, neighbour values overwritten = 0 of 64
========= ERROR SUMMARY: 0 errors
```

**Zero errors.** `memcheck` checks *addresses*, not intentions. Those 24 writes landed inside an allocation, so as far as the tool can tell they're legal. A sanitizer catches an overrun only when the address falls outside every allocation.

### The fix

Every thread checks that it has real work before touching memory:

```mojo
def scale_guarded(
    y: Pointer[Scalar[dtype], MutAnyOrigin],
    x: Pointer[Scalar[dtype], MutAnyOrigin],
    factor: Float32,
    n: Int32,  # kernel args need a fixed-width type, not Int
):
    var i = block_idx.x * block_dim.x + thread_idx.x
    if i < Int(n):  # the extra 24 threads do nothing
        y[unsafe_offset=i] = x[unsafe_offset=i] * factor
```

There's a small Mojo detail here: the length is passed as `Int32`, not `Int`. In Mojo 1.2.0 a kernel argument must have a fixed width, and if you pass an `Int` the compiler says so: *"Int and UInt do not conform to DevicePassable; use a fixed-width type such as Int32 or Int64 instead"*.

**Rule:** if the number of threads you launch isn't exactly the size of your data, every kernel needs `if i < n`. Don't count on a tool to catch it for you.

## Bug 2: Index Math That Only Works for Square Shapes

GPU memory is one long line. A 2D matrix stored *row-major* lays its rows end to end, so element `[row, col]` lives at:

```
index = row × cols + col
```

`cols` is the length of a row, so this skips `cols` elements for each row above. It's easy to type `rows` instead:

```mojo
def add_100_buggy(
    y: Pointer[Scalar[dtype], MutAnyOrigin],
    x: Pointer[Scalar[dtype], MutAnyOrigin],
    rows: Int32,
    cols: Int32,
):
    var row = Int(thread_idx.y)
    var col = Int(thread_idx.x)
    if row < Int(rows) and col < Int(cols):
        var i = row * Int(rows) + col  # BUG: a row is `cols` long, not `rows`
        y[unsafe_offset=i] = x[unsafe_offset=i] + 100.0
```

The input holds `0, 1, 2, …`, so the correct output is `100, 101, 102, …`. On a Tesla T4:

```
Running on: Tesla T4 (cuda)
buggy kernel, 4x4: PASS
      100  101  102  103
      104  105  106  107
      108  109  110  111
      112  113  114  115
buggy kernel, 3x5: FAIL
      100  101  102  103  104
      105  106  107  108  109
      110    0    0    0    0
fixed kernel, 3x5: PASS
      100  101  102  103  104
      105  106  107  108  109
      110  111  112  113  114
```

On a square matrix `rows == cols`, so the bug can't show up. If your tests only use square shapes, this bug ships.

On the 3×5 matrix, let's trace where each row starts:

| row | correct start (`row × 5`) | buggy start (`row × 3`) |
|---|---|---|
| 0 | 0 | 0 |
| 1 | 5 | 3 |
| 2 | 10 | 6 |

Each row lands too early and overlaps the row before it. The buggy kernel only ever touches indices 0 to 10, so positions 11 to 14 are never written and keep their initial `0`. Because the read and the write use the same wrong index, the overlapping cells happen to get correct values, which makes the output look *almost* right.

### No sanitizer will find this

`memcheck` on this program reports `ERROR SUMMARY: 0 errors`. Every access is inside the buffer, just in the wrong place. This is what a debugger is for.

### Finding it with cuda-gdb

Here is the real session on an L4, abridged. The program launches the buggy kernel twice (4×4, then 3×5), so the first `continue` skips past the 4×4 launch:

```
$ mojo debug --cuda-gdb --break-on-launch index_math.mojo
(cuda-gdb) run
Running on: NVIDIA L4 (cuda)
CUDA thread hit application kernel entry function breakpoint,
  index_math_add_100_buggy_…<<<(1,1,1),(4,4,1)>>> (…) at index_math.mojo:14
(cuda-gdb) continue
buggy kernel, 4x4: PASS
  ...
CUDA thread hit application kernel entry function breakpoint,
  index_math_add_100_buggy_…<<<(1,1,1),(5,3,1)>>> (…) at index_math.mojo:14
(cuda-gdb) break index_math.mojo:18
Breakpoint 1 at 0x7fffa9274170: file index_math.mojo, line 18.
(cuda-gdb) continue
CUDA thread hit Breakpoint 1, … at index_math.mojo:18
18          y[unsafe_offset=i] = x[unsafe_offset=i] + 100.0
(cuda-gdb) info cuda threads
  BlockIdx ThreadIdx To BlockIdx ThreadIdx Count  ...  Line
*  (0,0,0)   (0,0,0)     (0,0,0)   (4,2,0)    15  ...    18
(cuda-gdb) cuda thread (0,1,0)
(cuda-gdb) print row
$1 = {1}
(cuda-gdb) print col
$2 = {0}
(cuda-gdb) print i
$3 = {3}
(cuda-gdb) cuda thread (0,2,0)
(cuda-gdb) print i
$4 = {6}
```

What each step tells us:

- The launch line `<<<(1,1,1),(5,3,1)>>>` confirms we're in the second launch: one block of 5 × 3 threads (x = column, y = row).
- `info cuda threads` shows all 15 threads stopped at line 18, the line that uses `i`.
- `cuda thread (0,1,0)` switches to column 0, row 1, the first element of the second row. Its correct index is 1 × 5 + 0 = **5**, but `print i` shows **3**.
- The first element of row 2 should be at **10**, and the debugger shows **6**.

Values print in braces (`{3}`) because a Mojo scalar is a small SIMD struct. Once you've seen `3` where you expected `5`, the bug is obvious. The general technique: **pick one specific thread, work out by hand what its index should be, and compare it with what the debugger shows.**

**Rule:** test with shapes where every dimension is different and none are powers of two (3×5, 7×13). Most of the time, square power-of-two shapes hide bugs instead of exposing them.

## Bug 3: Threads That Wait at Different Barriers

`barrier()` means *"wait here until every thread in my block has arrived"*. The rule for using it is simple: every thread in the block must reach the same sequence of barriers. The CUDA programming guide says a barrier inside a branch is only allowed when the condition is the same for every thread in the block; otherwise execution "is likely to hang or produce unintended side effects".

What actually happens is the interesting part. I tried several versions of this mistake on a Tesla T4. **The ones where threads skipped a barrier and then exited ran fine.** A thread that has finished doesn't block anyone. That included the classic "return early from a reduction loop" version, which no tool flagged either. Things went wrong when the threads that skipped a barrier **went on to wait at a later one**. These are the two that broke.

### The hang: a loop whose length differs per thread

Each thread needs a different number of rounds of work: 1, 2, 3 or 4. In every round, the block stages one value per thread in shared memory, and each thread reads its neighbour's value. At the end, thread 0 adds up everyone's result. The natural way to write it loops `my_rounds` times:

```mojo
var my_rounds = 1 + tid % MAX_ROUNDS
var acc = Scalar[dtype](0)
for r in range(my_rounds):  # BUG: the loop length differs per thread...
    staged[unsafe_offset=tid] = x[unsafe_offset=r * TPB + tid]
    barrier()  # ...so threads reach this barrier a different number of times
    acc += staged[unsafe_offset=(tid + 1) % TPB]
    barrier()

staged[unsafe_offset=tid] = acc
barrier()  # threads that finished early wait here, at a different barrier
if tid == 0:
    ...  # thread 0 adds up all 256 results
```

Threads with 1 round leave the loop after 2 barriers and wait at the final one. Threads with 4 rounds are still inside the loop, waiting at their 3rd. Each group waits for the other, and neither moves. On the T4:

```
$ timeout 60 ./uneven_barrier --hang
Running on: Tesla T4 (cuda)
Running the uneven-loop version. It may hang: press Ctrl+C.
$ echo $?
124        # killed by `timeout` after 60 seconds
```

Running it under `synccheck` doesn't help: the sanitizer waits on the same stuck kernel and was killed by `timeout` too. **A sanitizer can only report a kernel that finishes.** For a real hang, attach `cuda-gdb`, press Ctrl+C, and run `info cuda threads`. The threads will be stopped on different barrier lines, which is your clue.

### The silent one: half a warp at an extra barrier

```mojo
if tid % 2 == 0:
    barrier()  # BUG: only the even threads of each warp wait here
barrier()
```

This one doesn't hang. On the T4, `./uneven_barrier --divergent` finishes and prints its result. Without a tool you'd never know anything was wrong. `synccheck` knows:

```
$ compute-sanitizer --tool synccheck ./uneven_barrier --divergent
========= COMPUTE-SANITIZER
Running on: Tesla T4 (cuda)
========= Barrier error detected. Divergent thread(s) in warp.
=========     at uneven_barrier_divergent_barrie6A6A_89a94146ddbed005+0x60
=========     by thread (65,0,0) in block (0,0,0)
=========
========= Barrier error detected. Divergent thread(s) in warp.
  ...
========= Target application returned an error
========= ERROR SUMMARY: 128 errors
```

That's **128 errors, one for each odd thread** that the barrier expected to see. Under the sanitizer, the program itself also fails.

### The fix

Keep the *barriers* the same for every thread, and put the condition on the *work*:

```mojo
for r in range(MAX_ROUNDS):  # every thread runs every round...
    staged[unsafe_offset=tid] = x[unsafe_offset=r * TPB + tid]
    barrier()
    if r < my_rounds:  # ...and only the work is conditional
        acc += staged[unsafe_offset=(tid + 1) % TPB]
    barrier()
```

```
$ ./uneven_barrier --fixed
Running on: Tesla T4 (cuda)
--fixed: finished, total = 640.0

$ compute-sanitizer --tool synccheck ./uneven_barrier --fixed
--fixed: finished, total = 640.0
========= ERROR SUMMARY: 0 errors
```

(640 = 64 threads each for 1, 2, 3 and 4 rounds: 64 × (1 + 2 + 3 + 4).)

**Rule:** an `if` may decide what a thread *computes*, never which barriers it *reaches*. Watch for barriers inside `if`s, inside loops with per-thread trip counts, and after `return`, `break` or `continue`. "It didn't hang on my GPU" proves nothing; run `synccheck`.

## Bug 4: Many Threads, One Counter

A histogram counts how many values fall into each bin. The obvious GPU version gives each thread one value and has it bump the right counter in shared memory:

```mojo
var b = Int(data[unsafe_offset=tid])
bins[unsafe_offset=b] += 1  # BUG: read, add, write -- 128 threads per bin collide
```

We feed it 1024 values spread evenly over 8 bins, so every bin should end up at 128. On the T4:

```
Running on: Tesla T4 (cuda)
racy  : HostBuffer([3, 3, 3, 3, 3, 3, 3, 3])  (expected 128 in every bin)
atomic: HostBuffer([128, 128, 128, 128, 128, 128, 128, 128])  (expected 128 in every bin)
```

The racy version counted **3**, not 128. Over seven runs (three of them under the sanitizers) it printed 3, 4, 3, 2, 8, 14 and 9. That's typical of a race: the answer is wrong, and *how* wrong depends on timing.

### Why `+= 1` loses updates

`bins[b] += 1` looks like one operation, but the hardware does three:

1. **read** `bins[b]` into a register
2. **add** 1 in the register
3. **write** the register back to `bins[b]`

Threads that run together do these steps together. They all read `0`, all compute `1`, and all write `1`, so all but one of their increments disappear. This is a **data race**: the result depends on how the threads' reads and writes happen to interleave.

A barrier doesn't help. The barriers in this kernel separate *phases* (zero the bins, count, copy out). They don't make the single line that 1024 threads run at once safe.

### Catching it with racecheck

```
$ compute-sanitizer --tool racecheck ./histogram
========= COMPUTE-SANITIZER
Running on: Tesla T4 (cuda)
========= Error: Race reported between Write access at histogram_histogram_racy_Poin6A6AoA6A6A_e517f0cbfd68ebac+0xc0
=========     and Read access at histogram_histogram_racy_Poin6A6AoA6A6A_e517f0cbfd68ebac+0xa0 [736 hazards]
=========     and Write access at histogram_histogram_racy_Poin6A6AoA6A6A_e517f0cbfd68ebac+0xc0 [96 hazards]
=========
racy  : HostBuffer([8, 8, 8, 8, 8, 8, 8, 8])  (expected 128 in every bin)
atomic: HostBuffer([128, 128, 128, 128, 128, 128, 128, 128])  (expected 128 in every bin)
========= RACECHECK SUMMARY: 1 hazard displayed (1 error, 0 warnings)
```

- **Write access … +0xc0 and Read access … +0xa0:** the write and the read halves of `bins[b] += 1`, both in `histogram_racy`. The atomic version isn't mentioned at all.
- **736 hazards (write vs. read):** read-after-write conflicts, where a thread may read a stale count.
- **96 hazards (write vs. write):** write-after-write conflicts, where one thread's write overwrites another's.
- **1 error:** one racy line of code. The hazard counts vary between runs (another run reported 928 read hazards), because they depend on how the threads interleaved.

Two things are worth knowing. `racecheck` only covers **shared** memory. And `synccheck` reports **0 errors** on this program, because the barriers themselves are fine. A clean `synccheck` plus a failing `racecheck` tells you the problem is the data, not the synchronization.

### The fix: atomics

An **atomic** operation does read-add-write as one indivisible step, so no other thread can slip in between. In Mojo 1.2.0 that's `Atomic.fetch_add` from `std.atomic`:

```mojo
from std.atomic import Atomic

var b = Int(data[unsafe_offset=tid])
_ = Atomic.fetch_add(bins.unsafe_offset(b), 1)  # one indivisible step
```

`bins.unsafe_offset(b)` is a pointer to bin `b`, and `fetch_add` adds 1 to it atomically. It returns the old value, which we don't need here. Every bin now reads 128, on every run.

Atomics aren't free. When many threads hit the *same* address, the hardware handles them one after another. For a histogram with few bins and lots of data, a common next step is to give each warp its own private counters and merge them at the end. Correctness comes first, though, and atomics get you there.

**Rule:** whenever several threads *write* the same location, ask "what orders these writes?" If the answer is "nothing", use an atomic, give each thread its own slot, or restructure the work as a reduction.

## A Checklist for Every Kernel

Before trusting a kernel's output, go through these:

1. **Bounds:** does the launch have more threads than data? Then every kernel needs `if i < n` (and `row < rows and col < cols` in 2D).
2. **Shapes:** have you tested non-square, non-power-of-two sizes?
3. **Barriers:** does every thread reach the same barriers, the same number of times? Look at `if`s, loops with per-thread trip counts, and early `return`s.
4. **Shared writes:** can two threads write the same shared location in the same phase?
5. **Initialization:** is shared memory set before it's read? It starts with whatever was left there.
6. **Tools:** run `memcheck` (with `MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT=0`), `racecheck` and `synccheck` once on every new kernel. Keep in mind what each of them *can't* see.

## The Full Code

Here is every example program in full, so you can copy one into a file and run it.

### `out_of_bounds.mojo` (Bug 1: more threads than data)

```mojo
from std.sys import has_accelerator, argv
from max.gpu import thread_idx, block_idx, block_dim
from max.gpu.host import DeviceContext

comptime dtype = DType.float32
comptime N = 1000  # elements we actually care about
comptime TPB = 256  # threads per block
comptime BLOCKS = (N + TPB - 1) // TPB  # round up: 4 blocks = 1024 threads
comptime PAD = 64  # a "neighbour" region that sits right after our data
comptime SENTINEL = Float32(-1.0)


def scale_unguarded(
    y: Pointer[Scalar[dtype], MutAnyOrigin],
    x: Pointer[Scalar[dtype], MutAnyOrigin],
    factor: Float32,
):
    var i = block_idx.x * block_dim.x + thread_idx.x
    y[unsafe_offset=i] = x[unsafe_offset=i] * factor  # no check on i


def scale_guarded(
    y: Pointer[Scalar[dtype], MutAnyOrigin],
    x: Pointer[Scalar[dtype], MutAnyOrigin],
    factor: Float32,
    n: Int32,  # kernel args need a fixed-width type, not Int
):
    var i = block_idx.x * block_dim.x + thread_idx.x
    if i < Int(n):  # the extra 24 threads do nothing
        y[unsafe_offset=i] = x[unsafe_offset=i] * factor


def run(ctx: DeviceContext, guarded: Bool, pad: Int = PAD) raises:
    # One allocation holds our N outputs followed by `pad` "neighbour" values.
    # In a real program the neighbour would be some other buffer of yours.
    var y = ctx.enqueue_create_buffer[dtype](N + pad)
    y.enqueue_fill(SENTINEL)
    var x = ctx.enqueue_create_buffer[dtype](N + pad)
    x.enqueue_fill(1.0)

    if guarded:
        ctx.enqueue_function[scale_guarded](
            y, x, Float32(2.0), Int32(N), grid_dim=BLOCKS, block_dim=TPB
        )
    else:
        ctx.enqueue_function[scale_unguarded](
            y, x, Float32(2.0), grid_dim=BLOCKS, block_dim=TPB
        )
    ctx.synchronize()

    with y.map_to_host() as h:
        var results_ok = True
        for i in range(N):
            if h[i] != 2.0:
                results_ok = False
        var clobbered = 0
        for i in range(N, N + pad):
            if h[i] != SENTINEL:
                clobbered += 1
        var name = "guarded  " if guarded else "unguarded"
        if pad == 0:
            print(t"{name} (exact-size buffers): results correct = {results_ok}")
        else:
            print(
                t"{name}: results correct = {results_ok}, "
                t"neighbour values overwritten = {clobbered} of {pad}"
            )


def main() raises:
    comptime if not has_accelerator():
        print("No GPU found")
    else:
        var ctx = DeviceContext()
        print(t"Running on: {ctx.name()} ({ctx.api()})")
        print(t"N = {N}, launching {BLOCKS} blocks x {TPB} threads = {BLOCKS * TPB} threads")
        if len(argv()) > 1 and argv()[1] == "--exact":
            # No padding: the extra threads now go past the real allocation.
            # Run this one under compute-sanitizer --tool memcheck.
            run(ctx, guarded=False, pad=0)
            run(ctx, guarded=True, pad=0)
        else:
            run(ctx, guarded=False)
            run(ctx, guarded=True)
```

### `index_math.mojo` (Bug 2: index math)

```mojo
from std.sys import has_accelerator
from max.gpu import thread_idx
from max.gpu.host import DeviceContext

comptime dtype = DType.float32


def add_100_buggy(
    y: Pointer[Scalar[dtype], MutAnyOrigin],
    x: Pointer[Scalar[dtype], MutAnyOrigin],
    rows: Int32,
    cols: Int32,
):
    var row = Int(thread_idx.y)
    var col = Int(thread_idx.x)
    if row < Int(rows) and col < Int(cols):
        var i = row * Int(rows) + col  # BUG: a row is `cols` long, not `rows`
        y[unsafe_offset=i] = x[unsafe_offset=i] + 100.0


def add_100_fixed(
    y: Pointer[Scalar[dtype], MutAnyOrigin],
    x: Pointer[Scalar[dtype], MutAnyOrigin],
    rows: Int32,
    cols: Int32,
):
    var row = Int(thread_idx.y)
    var col = Int(thread_idx.x)
    if row < Int(rows) and col < Int(cols):
        var i = row * Int(cols) + col  # skip `cols` elements per row
        y[unsafe_offset=i] = x[unsafe_offset=i] + 100.0


def run(ctx: DeviceContext, rows: Int, cols: Int, fixed: Bool) raises:
    var n = rows * cols
    var x = ctx.enqueue_create_buffer[dtype](n)
    var y = ctx.enqueue_create_buffer[dtype](n)
    y.enqueue_fill(0)
    with x.map_to_host() as h:
        for i in range(n):
            h[i] = Float32(i)

    if fixed:
        ctx.enqueue_function[add_100_fixed](
            y, x, Int32(rows), Int32(cols), grid_dim=1, block_dim=(cols, rows)
        )
    else:
        ctx.enqueue_function[add_100_buggy](
            y, x, Int32(rows), Int32(cols), grid_dim=1, block_dim=(cols, rows)
        )
    ctx.synchronize()

    with y.map_to_host() as h:
        var ok = True
        for i in range(n):
            if h[i] != Float32(i) + 100.0:
                ok = False
        var name = "fixed" if fixed else "buggy"
        print(t"{name} kernel, {rows}x{cols}: {'PASS' if ok else 'FAIL'}")
        for r in range(rows):
            var line = String("    ")
            for c in range(cols):
                var cell = String(Int(h[r * cols + c]))
                line += " " * (5 - cell.byte_length()) + cell
            print(line)


def main() raises:
    comptime if not has_accelerator():
        print("No GPU found")
    else:
        var ctx = DeviceContext()
        print(t"Running on: {ctx.name()} ({ctx.api()})")
        run(ctx, 4, 4, fixed=False)  # square: the bug is invisible
        run(ctx, 3, 5, fixed=False)  # not square: the bug shows up
        run(ctx, 3, 5, fixed=True)
```

### `uneven_barrier.mojo` (Bug 3: threads waiting at different barriers)

```mojo
from std.sys import has_accelerator, argv
from std.memory import stack_allocation
from max.gpu import thread_idx
from max.gpu.sync import barrier
from max.gpu.host import DeviceContext
from max.gpu.memory import AddressSpace

comptime dtype = DType.float32
comptime TPB = 256
comptime MAX_ROUNDS = 4


# Each thread needs a different number of rounds of work: 1, 2, 3 or 4.
# In every round, the block stages one value per thread in shared memory and
# each thread adds its right-hand neighbour's value. At the end, thread 0
# adds up every thread's result.
def staged_sum_buggy(
    total: Pointer[Scalar[dtype], MutAnyOrigin],
    x: Pointer[Scalar[dtype], MutAnyOrigin],
):
    var staged = stack_allocation[TPB, Scalar[dtype], address_space=AddressSpace.SHARED]()
    var tid = Int(thread_idx.x)
    var my_rounds = 1 + tid % MAX_ROUNDS
    var acc = Scalar[dtype](0)
    for r in range(my_rounds):  # BUG: the loop length differs per thread...
        staged[unsafe_offset=tid] = x[unsafe_offset=r * TPB + tid]
        barrier()  # ...so threads reach this barrier a different number of times
        acc += staged[unsafe_offset=(tid + 1) % TPB]
        barrier()

    staged[unsafe_offset=tid] = acc
    barrier()  # threads that finished early wait here, at a different barrier
    if tid == 0:
        var s = Scalar[dtype](0)
        for i in range(TPB):
            s += staged[unsafe_offset=i]
        total[unsafe_offset=0] = s


def staged_sum(
    total: Pointer[Scalar[dtype], MutAnyOrigin],
    x: Pointer[Scalar[dtype], MutAnyOrigin],
):
    var staged = stack_allocation[TPB, Scalar[dtype], address_space=AddressSpace.SHARED]()
    var tid = Int(thread_idx.x)
    var my_rounds = 1 + tid % MAX_ROUNDS
    var acc = Scalar[dtype](0)
    for r in range(MAX_ROUNDS):  # every thread runs every round...
        staged[unsafe_offset=tid] = x[unsafe_offset=r * TPB + tid]
        barrier()
        if r < my_rounds:  # ...and only the work is conditional
            acc += staged[unsafe_offset=(tid + 1) % TPB]
        barrier()

    staged[unsafe_offset=tid] = acc
    barrier()
    if tid == 0:
        var s = Scalar[dtype](0)
        for i in range(TPB):
            s += staged[unsafe_offset=i]
        total[unsafe_offset=0] = s


# A smaller variant: odd and even threads of the same warp disagree about
# whether to wait at the first barrier, then everyone meets at the second.
def divergent_barrier(
    total: Pointer[Scalar[dtype], MutAnyOrigin],
    x: Pointer[Scalar[dtype], MutAnyOrigin],
):
    var tid = Int(thread_idx.x)
    if tid % 2 == 0:
        barrier()  # BUG: only the even threads of each warp wait here
    barrier()
    if tid == 0:
        total[unsafe_offset=0] = x[unsafe_offset=0]


def main() raises:
    comptime if not has_accelerator():
        print("No GPU found")
    else:
        var mode = argv()[1] if len(argv()) > 1 else "--fixed"
        var ctx = DeviceContext()
        print(t"Running on: {ctx.name()} ({ctx.api()})")
        var x = ctx.enqueue_create_buffer[dtype](MAX_ROUNDS * TPB)
        x.enqueue_fill(1.0)  # all ones, so the expected total is 640
        var total = ctx.enqueue_create_buffer[dtype](1)
        total.enqueue_fill(0)

        if mode == "--hang":
            print("Running the uneven-loop version. It may hang: press Ctrl+C.")
            ctx.enqueue_function[staged_sum_buggy](total, x, grid_dim=1, block_dim=TPB)
        elif mode == "--divergent":
            ctx.enqueue_function[divergent_barrier](total, x, grid_dim=1, block_dim=TPB)
        else:
            ctx.enqueue_function[staged_sum](total, x, grid_dim=1, block_dim=TPB)
        ctx.synchronize()

        with total.map_to_host() as h:
            print(t"{mode}: finished, total = {h[0]}")
```

### `histogram.mojo` (Bug 4: many threads, one counter)

```mojo
from std.sys import has_accelerator
from std.atomic import Atomic
from std.memory import stack_allocation
from max.gpu import thread_idx
from max.gpu.sync import barrier
from max.gpu.host import DeviceContext
from max.gpu.memory import AddressSpace

comptime N = 1024  # one block of 1024 threads, one value each
comptime BINS = 8


def histogram_racy(
    counts: Pointer[Int32, MutAnyOrigin],
    data: Pointer[Int32, MutAnyOrigin],
):
    var bins = stack_allocation[BINS, Int32, address_space=AddressSpace.SHARED]()
    var tid = Int(thread_idx.x)
    if tid < BINS:
        bins[unsafe_offset=tid] = 0
    barrier()

    var b = Int(data[unsafe_offset=tid])
    bins[unsafe_offset=b] += 1  # BUG: read, add, write -- 128 threads per bin collide
    barrier()

    if tid < BINS:
        counts[unsafe_offset=tid] = bins[unsafe_offset=tid]


def histogram_atomic(
    counts: Pointer[Int32, MutAnyOrigin],
    data: Pointer[Int32, MutAnyOrigin],
):
    var bins = stack_allocation[BINS, Int32, address_space=AddressSpace.SHARED]()
    var tid = Int(thread_idx.x)
    if tid < BINS:
        bins[unsafe_offset=tid] = 0
    barrier()

    var b = Int(data[unsafe_offset=tid])
    _ = Atomic.fetch_add(bins.unsafe_offset(b), 1)  # one indivisible step
    barrier()

    if tid < BINS:
        counts[unsafe_offset=tid] = bins[unsafe_offset=tid]


def run(ctx: DeviceContext, atomic: Bool) raises:
    var data = ctx.enqueue_create_buffer[DType.int32](N)
    var counts = ctx.enqueue_create_buffer[DType.int32](BINS)
    counts.enqueue_fill(0)
    with data.map_to_host() as h:
        for i in range(N):
            h[i] = Int32(i % BINS)  # every bin should end up with 128

    if atomic:
        ctx.enqueue_function[histogram_atomic](counts, data, grid_dim=1, block_dim=N)
    else:
        ctx.enqueue_function[histogram_racy](counts, data, grid_dim=1, block_dim=N)
    ctx.synchronize()

    with counts.map_to_host() as h:
        var name = "atomic" if atomic else "racy  "
        print(t"{name}: {h}  (expected 128 in every bin)")


def main() raises:
    comptime if not has_accelerator():
        print("No GPU found")
    else:
        var ctx = DeviceContext()
        print(t"Running on: {ctx.name()} ({ctx.api()})")
        run(ctx, atomic=False)
        run(ctx, atomic=True)
```

## Running the Examples

Each bug has its own program in this folder:

| File | Bug | Flags |
|---|---|---|
| `out_of_bounds.mojo` | More threads than data | none: padded buffers with a canary check; `--exact`: exact-size buffers, for `memcheck` |
| `index_math.mojo` | Row-major index uses `rows` instead of `cols` | none |
| `uneven_barrier.mojo` | Threads waiting at different barriers | `--fixed` (default), `--hang` (hangs: use `timeout` or Ctrl+C), `--divergent` (for `synccheck`) |
| `histogram.mojo` | Shared-memory `+= 1` race vs. `Atomic.fetch_add` | none |

You need an NVIDIA GPU with the CUDA toolkit for the tools. On Google Colab, `compute-sanitizer` and `cuda-gdb` are already in `/usr/local/cuda/bin`, and Mojo installs with `pip install mojo==1.2.0 max==26.7.0`. Use an L4 or newer if you want the debugger. Then:

```bash
mojo run histogram.mojo                                    # just run it
mojo build histogram.mojo -o histogram                     # build a binary...
compute-sanitizer --tool racecheck ./histogram             # ...and check it
mojo debug --cuda-gdb --break-on-launch index_math.mojo    # step through it
```

All four programs print which GPU they ran on as their first line.

GPU bugs come down to a short list: threads with no data, indices pointing at the wrong place, threads waiting at different barriers, and threads writing over each other. Once you can recognize the symptom of each, you know which tool to reach for.

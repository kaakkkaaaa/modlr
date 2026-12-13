*Long-form study notes, written December 2026 for Mojo 1.2.0. Every program, sanitizer and debugger output below comes from a real run on NVIDIA GPUs in Google Colab: a Tesla T4 for the programs and sanitizers, and an L4 for the debugger. The setup was CUDA driver 580.82.07, `compute-sanitizer` 2025.3.1 and `cuda-gdb` 13.0. Long sanitizer reports are trimmed where marked with "…".*

GPU programs rarely tell you when they're wrong. A kernel can read memory it doesn't own and still print the right answer. It can lose most of its work and finish without complaint. It can wait forever for threads that are waiting somewhere else.

This post goes through **four everyday bugs**, one small step at a time, using examples simple enough to check in your head:

1. **More threads than data**: doubling a list of 1000 numbers
2. **Index math that only works for square shapes**: adding 100 to a 3×5 grid
3. **Threads waiting at different barriers**: summing rounds of different lengths
4. **Many threads, one counter**: counting values into bins

By the end, you should be able to look at a misbehaving GPU program, guess from the symptom alone which of the four bugs it probably is, pick the tool that confirms it, find the exact thread and line responsible, and fix it.

## 1. Background: Five Ideas You Need First

### Idea 1: two processors, two memories

A Mojo GPU program runs on two processors:

- The **host** (the CPU) runs `main()`. It creates buffers, fills them, launches kernels and checks results.
- The **device** (the GPU) runs only the **kernel**, the function you pass to `ctx.enqueue_function[...]`.

Each has its own memory. A "buffer" here means a block of GPU memory: a long row of numbers with a fixed length.

```
  Host (CPU)                         Device (GPU)
  runs main()     -- launch kernel -->   runs the kernel
  creates buffers                    thousands of threads
  checks results  <-- copy back ----     GPU memory
```

### Idea 2: one function, many threads, one ID each

When you launch a kernel, the GPU runs it many times at once. Each copy is a **thread**. Threads come in groups called **blocks**. You choose how many threads go in a block (`block_dim`) and how many blocks there are (`grid_dim`). Each thread works out which piece of the work is its own from three values:

```
global id = block_idx.x × block_dim.x + thread_idx.x
#           which block   block size    position inside the block
```

For example, with blocks of 256 threads, thread 232 of block 3 has global ID 3 × 256 + 232 = **1000**. Keep that number in mind for Bug 1.

For 2D work, threads also have a `thread_idx.y`. It's usually used as the row, while `thread_idx.x` is the column.

Inside a block, the hardware runs threads in groups of 32 called **warps**. The 32 threads of a warp generally run the same instruction at the same time, which matters for Bugs 3 and 4.

### Idea 3: work is queued, so errors arrive late

`enqueue_function` doesn't run your kernel right away. It puts the kernel in a queue and returns immediately. The host only waits at `ctx.synchronize()`, so if the kernel crashes, the error usually appears there, a few lines after the real cause.

### Idea 4: going past the end usually doesn't crash

Reading or writing slightly past the end of a GPU buffer normally just touches whatever happens to be stored there. There's no error and no crash. Your output can be perfect while your program damages something else.

### Idea 5: tests check answers, tools check behaviour

A test compares outputs with expected values. You need tests, but three of the four bugs in this post can pass one. The tools in the next section watch *how* the kernel ran instead: which addresses it touched, which barriers it waited at, and which threads wrote the same memory.

## 2. The Toolbox: a Sanitizer and a Debugger

### compute-sanitizer

NVIDIA's `compute-sanitizer` comes with the CUDA toolkit. It runs your program with extra checks around every memory access and every barrier, then prints a report. Think of a referee watching the whole match and writing down every foul.

To use it, build your Mojo program into a binary first, then put the sanitizer in front of it:

```bash
mojo build my_kernel.mojo -o my_kernel
compute-sanitizer --tool memcheck  ./my_kernel
compute-sanitizer --tool racecheck ./my_kernel
compute-sanitizer --tool synccheck ./my_kernel
```

| Tool | Looks for | Used in |
|---|---|---|
| `memcheck` | Reads and writes outside any allocation | Bug 1 |
| `synccheck` | Barriers that threads disagree about | Bug 3 |
| `racecheck` | Threads touching the same **shared** memory with nothing ordering them | Bug 4 |
| `initcheck` | Reads of GPU memory that was never written | not used here |

**One setting for memcheck:** by default, Mojo reserves one big block of GPU memory and hands out your buffers from inside it. If you run past the end of one buffer, you land in memory the program still owns, so memcheck sees nothing wrong. Set `MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT=0` to turn that pool off. Then every buffer is a separate allocation.

### cuda-gdb

A debugger pauses your program so you can look around, like pausing a film and studying one frame. `cuda-gdb` can pause *inside* a kernel and let you see what any single thread sees.

```bash
mojo debug --cuda-gdb --break-on-launch my_kernel.mojo
```

`--break-on-launch` stops at the first line of every kernel. A kernel is over in microseconds, so without this you'd never get the chance to pause it. In this mode Mojo compiles with optimizations off and full debug information, so your local variables stay visible.

| Command | What it does |
|---|---|
| `info cuda threads` | List the GPU threads and the line each one is on |
| `cuda thread (0,1,0)` | Switch to the thread with x=0, y=1 |
| `break file.mojo:18` | Stop when any thread reaches line 18 |
| `continue` / `next` / `step` | Run on / run one line / go into a function call |
| `print i` | Show a variable. Mojo numbers print in braces, like `{3}` |

**A warning about older GPUs:** on a Tesla T4, Mojo 1.2.0's debug builds failed. Both `mojo build -g` and `mojo debug --cuda-gdb` stopped with `Feature 'Defining labels in .section' requires PTX ISA .version 7.0 or later`. The same session worked on an L4. If you're using Colab, pick an L4 or newer for debugging.

### Getting an NVIDIA GPU

On Google Colab, both tools are already in `/usr/local/cuda/bin`, and Mojo installs with:

```bash
pip install mojo==1.2.0 max==26.7.0
export PATH=/usr/local/cuda/bin:$PATH
```

## 3. Bug 1: More Threads Than Data

### The task

We have a list of **1000 numbers**, and we want to double each one. We'll use one thread per number. Easy.

### Where it goes wrong: rounding up

Threads come in blocks, and block sizes are usually powers of two like 256. 1000 isn't a multiple of 256, so we round up to get enough blocks to cover every number:

```
blocks  = (1000 + 256 - 1) // 256 = 4      # "divide, rounding up"
threads = 4 × 256              = 1024     # 24 more threads than numbers
```

Rounding up is the right thing to do, but it creates threads that have no number to work on. Here is how many extra threads you get for a few other sizes:

| Numbers (N) | Threads per block | Blocks | Threads launched | Extra threads |
|---|---|---|---|---|
| 1000 | 256 | 4 | 1024 | **24** |
| 1000 | 128 | 8 | 1024 | **24** |
| 100 | 32 | 4 | 128 | **28** |
| 5000 | 256 | 20 | 5120 | **120** |
| 1024 | 256 | 4 | 1024 | 0 |

Only an exact multiple has no extra threads. Here is the last block of the 1000-number launch, drawn one character per thread and 32 per row, so each row is one warp:

```
block 3, threads 0–255      ■ = has a number    x = no number

warp 0  ■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■   threads   0– 31
warp 1  ■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■   threads  32– 63
  ...
warp 6  ■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■   threads 192–223
warp 7  ■■■■■■■■xxxxxxxxxxxxxxxxxxxxxxxx   threads 224–255
                ^ thread 232 = global ID 1000, the first with no number
```

### The code

Lines 13–19 of `out_of_bounds.mojo`:

```mojo
def scale_unguarded(
    y: Pointer[Scalar[dtype], MutAnyOrigin],
    x: Pointer[Scalar[dtype], MutAnyOrigin],
    factor: Float32,
):
    var i = block_idx.x * block_dim.x + thread_idx.x
    y[unsafe_offset=i] = x[unsafe_offset=i] * factor  # no check on i
```

Line 18 computes the global ID from Idea 2. Line 19 reads `x[i]`, multiplies it, and writes `y[i]`. Every thread runs it, including the 24 that have no number, so threads 1000–1023 write past the end of `y`.

### Making the damage visible

Going past the end doesn't crash, so the example puts something there for the extra threads to damage. It gives `y` 64 extra slots after the 1000 real ones and fills those slots with `-1.0`. That's a **canary**: a known value you can check later. After the kernel runs, the program counts how many canaries changed:

```mojo
var y = ctx.enqueue_create_buffer[dtype](N + pad)
y.enqueue_fill(SENTINEL)
```

Those 64 slots stand in for "some other buffer of yours that happens to sit next door". In a real program, that could be model weights or another layer's results.

### What you see on a Tesla T4

```
Running on: Tesla T4 (cuda)
N = 1000, launching 4 blocks x 256 threads = 1024 threads
unguarded: results correct = True, neighbour values overwritten = 24 of 64
guarded  : results correct = True, neighbour values overwritten = 0 of 64
```

Look at **results correct = True**. All 1000 doubled numbers are right, so a test that checks them passes. At the same time, 24 neighbouring values were silently replaced, one for each extra thread.

### Catching it with memcheck

With the `--exact` flag, the example allocates exactly 1000 numbers with no padding, so the extra threads really do go past the end of the allocation:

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
  … the same report for threads (233,0,0) to (255,0,0) in block (3,0,0) …
========= Program hit CUDA_ERROR_LAUNCH_FAILED (error 719) due to "unspecified launch failure" on CUDA API call to cuEventQuery.
  …
========= ERROR SUMMARY: 29 errors
```

Each part of the report helps:

- **Invalid __global__ read of size 4 bytes:** a kernel read 4 bytes it doesn't own. That's one `Float32`. CUDA calls kernels `__global__` functions. It's a *read* because `x[i]` on the right-hand side runs before the write to `y[i]`.
- **by thread (232,0,0) in block (3,0,0):** the exact thread. 3 × 256 + 232 = 1000, the first thread with no number.
- **of size 4,000 bytes:** the buffer it went past: 1000 floats × 4 bytes.
- **29 errors:** 24 bad reads, one per extra thread, plus follow-on errors after the sanitizer stopped the broken launch.

### The catch: memcheck checks addresses, not intentions

Here is `memcheck` on the **padded** version, the one that really did overwrite 24 values:

```
unguarded: results correct = True, neighbour values overwritten = 24 of 64
guarded  : results correct = True, neighbour values overwritten = 0 of 64
========= ERROR SUMMARY: 0 errors
```

**Zero errors.** Those writes landed inside an allocation, so as far as the tool can tell they're legal. A sanitizer only catches an overrun when the address is outside every allocation. That's why the real fix has to be in your code.

### The fix

Lines 22–30 of `out_of_bounds.mojo`:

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

Each thread first checks that it has a number. The 24 extra ones skip the work. In the warp picture above, the `x` threads now do nothing at all.

**Why `Int32` and not `Int`?** In Mojo 1.2.0 a kernel argument must have a fixed size. If you pass an `Int`, the compiler says: *"Int and UInt do not conform to DevicePassable; use a fixed-width type such as Int32 or Int64 instead"*.

**What to remember from Bug 1:** if the number of threads isn't exactly the size of the data, every kernel needs `if i < n`. "Results correct" doesn't mean nothing else was damaged, and memcheck only sees overruns that leave an allocation.

## 4. Bug 2: Index Math That Only Works for Square Shapes

### The task

We want to add 100 to every cell of a small grid (a matrix) of numbers. One thread handles each cell: `thread_idx.y` is the row and `thread_idx.x` is the column.

### How a grid lives in memory

Memory is one long line, so a grid is stored **row-major**: row 0, then row 1, then row 2, end to end. To find cell `[row, col]`, skip all the rows above it (each one is `cols` long), then move `col` steps along:

```
index = row × cols + col
```

For a grid with 3 rows and 5 columns, row 1 starts at index 5 and row 2 starts at index 10:

```
grid view                memory view
row 0:  0  1  2  3  4    [ 0  1  2  3  4 | 5  6  7  8  9 | 10 11 12 13 14 ]
row 1:  5  6  7  8  9        row 0           row 1            row 2
row 2: 10 11 12 13 14
```

### The code

Lines 8–18 of `index_math.mojo`:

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

This kernel even has the bounds check from Bug 1 (line 16). The mistake is on line 17: it multiplies by `rows` instead of `cols`. It's a one-word typo that's easy to miss in a code review.

### What you see on a Tesla T4

The input holds `0, 1, 2, …`, so the correct output is `100, 101, 102, …`.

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

### Why the square test passed

In a square grid `rows` and `cols` are the same number, so the typo changes nothing. If every test uses a square shape, this bug ships.

### Why the 3×5 grid ends in zeros

Let's work out where each row starts:

| row | should start at (row × 5) | buggy start (row × 3) | buggy row covers |
|---|---|---|---|
| 0 | 0 | 0 | 0–4 |
| 1 | 5 | **3** | 3–7 |
| 2 | 10 | **6** | 6–10 |

Now count how many threads write each memory box:

```
index:   0  1  2  3  4  5  6  7  8  9 10 11 12 13 14
writes:  1  1  1  2  2  1  2  2  1  1  1  0  0  0  0
                  ^^^^^     ^^^^              ^^^^^^^^^^^
                  twice     twice             never written
```

Each row starts too early and overlaps the row before it, so boxes 3, 4, 6 and 7 are written twice. No thread ever reaches boxes 11–14, so they keep their starting value, 0. The overlapping boxes still get the right numbers, because each thread reads and writes the same wrong box. That's what makes the output look *almost* right.

Now try the same typo on paper with **5 rows × 3 columns** (the program doesn't run this shape). The multiplier is now too *big*: 5 instead of 3. Row `r` starts at `r × 5`, so the rows spread out and leave gaps:

```
index:   0  1  2  3  4  5  6  7  8  9 10 11 12 13 14 | 15 16 17 … 20 21 22
writes:  1  1  1  0  0  1  1  1  0  0  1  1  1  0  0 |  1  1  1 …  1  1  1
         row 0          row 1          row 2           row 3      row 4
                                                       ^ past the end of a 15-number buffer
```

Rows 3 and 4 land **past the end** of the buffer. The same typo turns into a Bug 1 in disguise.

### No sanitizer will find the 3×5 case

`memcheck` on this program on the T4 reports `ERROR SUMMARY: 0 errors`. In the 3×5 case every access is inside the buffer, just in the wrong place. Tools check where memory is, not where it *should* be. This is what a debugger is for.

### Finding it with cuda-gdb

Here is the real session on an L4, abridged. The program launches the buggy kernel twice, first 4×4 and then 3×5, so the first `continue` skips past the 4×4 launch. Lines starting with `#` are my notes.

```
$ mojo debug --cuda-gdb --break-on-launch index_math.mojo
(cuda-gdb) run
Running on: NVIDIA L4 (cuda)
CUDA thread hit application kernel entry function breakpoint,
  index_math_add_100_buggy_…<<<(1,1,1),(4,4,1)>>> (…) at index_math.mojo:14
# stopped at the start of the 4x4 launch: (4,4,1) = 4 columns x 4 rows
(cuda-gdb) continue
buggy kernel, 4x4: PASS
  …
CUDA thread hit application kernel entry function breakpoint,
  index_math_add_100_buggy_…<<<(1,1,1),(5,3,1)>>> (…) at index_math.mojo:14
# now in the 3x5 launch: 5 columns (x) by 3 rows (y)
(cuda-gdb) break index_math.mojo:18
Breakpoint 1 at 0x7fffa9274170: file index_math.mojo, line 18.
(cuda-gdb) continue
CUDA thread hit Breakpoint 1, … at index_math.mojo:18
18          y[unsafe_offset=i] = x[unsafe_offset=i] + 100.0
# line 18 runs after i was computed on line 17
(cuda-gdb) info cuda threads
  BlockIdx ThreadIdx To BlockIdx ThreadIdx Count  …  Line
*  (0,0,0)   (0,0,0)     (0,0,0)   (4,2,0)    15  …    18
# all 15 threads are waiting at line 18
(cuda-gdb) cuda thread (0,1,0)
# switch to column 0, row 1: the first cell of row 1
(cuda-gdb) print row
$1 = {1}
(cuda-gdb) print col
$2 = {0}
(cuda-gdb) print i
$3 = {3}
# expected 1 x 5 + 0 = 5. Got 3. Found it.
(cuda-gdb) cuda thread (0,2,0)
(cuda-gdb) print i
$4 = {6}
# expected 2 x 5 + 0 = 10. Got 6. Same mistake.
```

Values print in braces (`{3}`) because a Mojo scalar is a small SIMD struct.

This method works for any index bug: **pick one specific thread, work out by hand what its index should be, then ask the debugger what it actually is.** The first thread where the two disagree leads you to the line.

### The fix

Line 30 of `index_math.mojo`, in `add_100_fixed`:

```mojo
        var i = row * Int(cols) + col  # skip `cols` elements per row
```

**What to remember from Bug 2:** test with shapes where every size is different and none are powers of two, like 3×5 or 7×13. Square shapes hide index bugs. When values are wrong but still in bounds, sanitizers stay silent, so use the debugger and compare one thread's index with what you expect.

## 5. Bug 3: Threads Waiting at Different Barriers

### What a barrier is

`barrier()` means **"wait here until every thread in my block has arrived"**. Threads use it to finish one step (for example, putting values into shared memory) before anyone starts the next step (reading what the others put there).

Think of a group hike with the rule "at each checkpoint, wait until everyone has arrived". It works as long as everyone visits the same checkpoints in the same order. Now suppose some hikers skip a checkpoint and wait at the next one, while the rest are still waiting at the earlier one. Each group waits for the other forever.

**Shared memory** is a small, fast memory that every thread in a block can read and write. It's the reason barriers exist: without one, you might read a neighbour's slot before the neighbour has written it.

### The task

Each thread needs a different amount of work. Thread 0 does 1 round, thread 1 does 2, thread 2 does 3, thread 3 does 4, and then the pattern repeats across all 256 threads. In every round:

1. every thread puts one number into shared memory (`staged`),
2. the block waits,
3. each thread adds its right-hand neighbour's number to its total.

At the end, thread 0 adds up everyone's totals. With all inputs equal to 1, the answer should be 64 × (1 + 2 + 3 + 4) = **640**.

### The code

Lines 22–37 of `uneven_barrier.mojo`:

```mojo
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
```

The loop runs `my_rounds` times, which is a different number for each thread. Every pass through the loop has two barriers (lines 27 and 29), and there's one more after the loop (line 32).

### Stepping through it

Take four threads, one for each round count, and move each of them to its next barrier. If they're all at the **same** barrier, everyone is released. If not, they're stuck.

Each cell is the line number of the barrier a thread is waiting at:

| Thread | Rounds | Step 1 | Step 2 | Step 3 |
|---|---|---|---|---|
| 0 | 1 | 27 | 29 | **32** |
| 1 | 2 | 27 | 29 | 27 |
| 2 | 3 | 27 | 29 | 27 |
| 3 | 4 | 27 | 29 | 27 |
| | | released | released | **stuck** |

At step 3, thread 0 has left the loop and waits at the final barrier on line 32. The other three are waiting at line 27 for their second round. Thread 0 won't come back to line 27, and the others won't reach line 32 until they get past line 27. Nobody can move.

### What happened on the Tesla T4

```
$ timeout 60 ./uneven_barrier --hang
Running on: Tesla T4 (cuda)
Running the uneven-loop version. It may hang: press Ctrl+C.
$ echo $?
124        # 124 means `timeout` had to kill it after 60 seconds
```

The kernel never finished. Running it under `synccheck` didn't help either: the sanitizer waited on the same stuck kernel until `timeout` killed it. **A sanitizer can only report on a kernel that ends.** For a real hang, start the program under `cuda-gdb`, press Ctrl+C when it stops making progress, and run `info cuda threads`. Threads stopped on *different* barrier lines are your clue.

### The surprising part: many versions of this bug don't hang

The CUDA programming guide says a barrier inside a branch is only allowed if every thread in the block takes the branch the same way. Otherwise, execution "is likely to hang or produce unintended side effects". The key word is "likely". On the T4 I tried several variants:

| Variant | Plain run | synccheck |
|---|---|---|
| Threads `return` early from a loop with a barrier in it | finished, correct answer | 0 errors |
| Whole warps skip a barrier, then the kernel ends | finished | 0 errors |
| Half of each warp waits at an extra barrier, then everyone meets at the next one | finished | **128 barrier errors** |
| Loop length differs per thread, then a later barrier (the code above) | **hangs** | **hangs too** |

The pattern: a thread that has **finished** doesn't hold anyone up. Trouble starts when threads that skipped a barrier go on to **wait at a later one**. That's undefined behaviour. It can hang, appear to work, or fail on a different GPU or driver.

### The silent variant, caught by synccheck

Lines 70–73 of `uneven_barrier.mojo`:

```mojo
    var tid = Int(thread_idx.x)
    if tid % 2 == 0:
        barrier()  # BUG: only the even threads of each warp wait here
    barrier()
```

```
$ compute-sanitizer --tool synccheck ./uneven_barrier --divergent
========= COMPUTE-SANITIZER
Running on: Tesla T4 (cuda)
========= Barrier error detected. Divergent thread(s) in warp.
=========     at uneven_barrier_divergent_barrie6A6A_89a94146ddbed005+0x60
=========     by thread (65,0,0) in block (0,0,0)
=========
========= Barrier error detected. Divergent thread(s) in warp.
  …
========= Target application returned an error
========= ERROR SUMMARY: 128 errors
```

- **Divergent thread(s) in warp:** the threads of one warp disagreed about this barrier. Some waited, some didn't.
- **by thread (65,0,0):** an odd thread, one that skipped the barrier its warp-mates were waiting at.
- **128 errors:** one for each of the 128 odd threads.

Without the sanitizer, this version finishes and prints a result, and you'd never know anything was wrong.

### The fix: same barriers for everyone, conditional work

Lines 48–53 of `uneven_barrier.mojo`:

```mojo
    for r in range(MAX_ROUNDS):  # every thread runs every round...
        staged[unsafe_offset=tid] = x[unsafe_offset=r * TPB + tid]
        barrier()
        if r < my_rounds:  # ...and only the work is conditional
            acc += staged[unsafe_offset=(tid + 1) % TPB]
        barrier()
```

Every thread now goes around the loop 4 times and meets every barrier. Threads that need fewer rounds just skip the *adding*. Stepping through it again, all four threads are at the same line at every step: lines 50 and 53 four times each, then line 56 after the loop. Nobody gets stuck.

```
$ ./uneven_barrier --fixed
Running on: Tesla T4 (cuda)
--fixed: finished, total = 640.0

$ compute-sanitizer --tool synccheck ./uneven_barrier --fixed
--fixed: finished, total = 640.0
========= ERROR SUMMARY: 0 errors
```

**What to remember from Bug 3:** an `if` may decide what a thread *computes*, never which barriers it *reaches*. Watch for barriers inside `if`s, inside loops whose length depends on the thread, and after an early `return`, `break` or `continue`. "It didn't hang on my GPU" proves nothing, so run synccheck.

## 6. Bug 4: Many Threads, One Counter

### The task

A **histogram** counts how many values fall into each bin, like tallying votes. We have 1024 values, each between 0 and 7, spread evenly, so each of the 8 bins should end up with **128**. We use one thread per value: look at your value, and add 1 to that bin.

### The code

Lines 17–28 of `histogram.mojo`:

```mojo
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
```

- **Lines 17–21:** make 8 counters in shared memory, have threads 0–7 set them to 0, and wait. This part is correct.
- **Lines 23–24:** each thread reads its value and adds 1 to that bin.
- **Lines 25–28:** wait, then threads 0–7 copy the counts out.

### What you see on a Tesla T4

```
Running on: Tesla T4 (cuda)
racy  : HostBuffer([3, 3, 3, 3, 3, 3, 3, 3])  (expected 128 in every bin)
atomic: HostBuffer([128, 128, 128, 128, 128, 128, 128, 128])  (expected 128 in every bin)
```

The racy version counted **3**, not 128. Over seven runs, three of them under the sanitizers, it printed **3, 4, 3, 2, 8, 14 and 9**. Wrong, and differently wrong each time: that's the signature of a race.

### Why `+= 1` loses counts

`bins[b] += 1` looks like one action, but the hardware does three:

1. **read** the current count into the thread's private register
2. **add** 1 in the register
3. **write** the register back

The threads of a warp do these steps together. So they all read the same old count, all add 1, and all write back the same new count, and many increments become one. Here are four threads voting for bin 3:

**With `+= 1`, all four at once:**

| Step | Thread A | Thread B | Thread C | Thread D | `bins[3]` |
|---|---|---|---|---|---|
| start | | | | | 0 |
| read | reads 0 | reads 0 | reads 0 | reads 0 | 0 |
| add | has 1 | has 1 | has 1 | has 1 | 0 |
| write | writes 1 | writes 1 | writes 1 | writes 1 | **1** |

Four votes went in, and the counter says 1.

**With `Atomic.fetch_add`, one at a time:**

| Step | Who | What happens | `bins[3]` |
|---|---|---|---|
| start | | | 0 |
| 1 | Thread A | read 0, add, write 1, all as one step | 1 |
| 2 | Thread B | read 1, add, write 2 | 2 |
| 3 | Thread C | read 2, add, write 3 | 3 |
| 4 | Thread D | read 3, add, write 4 | **4** |

**Do the barriers help?** No. The barrier on line 21 makes sure the bins are zero before counting starts, and the one on line 25 makes sure counting is done before the counts are copied out. Neither makes line 24 safe when 1024 threads run it at once. A barrier separates *phases*. It doesn't protect one line from many threads.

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

- **histogram_racy … +0xc0 and +0xa0:** the write half and the read half of `+= 1`, both in the racy kernel. The atomic kernel isn't mentioned.
- **Write vs. Read [736 hazards]:** *read-after-write* conflicts, where a thread may read a count that's about to be replaced.
- **Write vs. Write [96 hazards]:** *write-after-write* conflicts, where one thread's write wipes out another's.
- **1 error:** one racy line of code. The hazard counts change from run to run (another run reported 928 read hazards), because they depend on how the threads happened to interleave.

Two more facts help you read results. `racecheck` only watches **shared** memory. And `synccheck` on this program reports **0 errors**, because the barriers themselves are fine. A clean synccheck plus a failing racecheck means the problem is the data, not the barriers.

### The fix: an atomic add

Lines 41–42 of `histogram.mojo`:

```mojo
    var b = Int(data[unsafe_offset=tid])
    _ = Atomic.fetch_add(bins.unsafe_offset(b), 1)  # one indivisible step
```

- `Atomic` comes from `std.atomic` (`from std.atomic import Atomic`).
- `bins.unsafe_offset(b)` is a pointer to bin `b`.
- `fetch_add` does read-add-write as **one indivisible step**, so no other thread can slip in between. It returns the old value, which we throw away with `_ =`.

Every bin now reads 128 on every run.

Atomics aren't free. When many threads hit the same counter, the hardware handles them one after another. With only 8 bins and lots of data, a faster next step is to give each warp its own private counters and add them up at the end. Correctness comes first, though, and atomics get you there.

**What to remember from Bug 4:** whenever several threads *write* the same place, ask "what puts these writes in order?". If the answer is "nothing", use an atomic, give each thread its own slot, or add the numbers up as a reduction.

## 7. Questions People Usually Have

**Which tool do I run first?**
Start from the symptom:

| Symptom | Likely bug | Reach for |
|---|---|---|
| Tests pass, but nearby data gets corrupted | More threads than data | `memcheck` |
| Wrong numbers, but still in bounds | Index math | `cuda-gdb` |
| The program hangs | Threads at different barriers | `cuda-gdb` (Ctrl+C, `info cuda threads`) |
| Counts too small, different every run | Many threads, one counter | `racecheck` |

On a new kernel, run all three sanitizers once anyway. It takes a minute.

**Why didn't memcheck catch the padded overrun in Bug 1?**
Because the address was inside an allocation. memcheck knows where allocations start and end, not which part of an allocation you meant to use.

**Why is the race answer so far off (3 instead of 128), not just slightly off?**
Lots of threads run the read-add-write together, so a whole group of increments collapses into one. With 1024 threads and only 8 bins, almost all of them collide.

**If the early-return version worked on the T4, is it fine?**
No. It's still undefined behaviour according to CUDA's rules. It worked on that GPU with that driver. A different GPU, driver or compiler version is allowed to hang or give wrong answers.

**Do I need a debug build for the sanitizer?**
No. The sanitizer works on a normal `mojo build`. Debug information is for the debugger, so it can show variable names and line numbers.

**Can I use these tools on a Mac or an AMD GPU?**
`compute-sanitizer` and `cuda-gdb` are NVIDIA-only. The examples themselves run on other GPUs, and two of the tricks work everywhere: the canary from Bug 1, and checking the GPU result against a simple CPU version.

## 8. A Checklist for Every Kernel

1. **Bounds:** are there more threads than data? Then `if i < n` (or `row < rows and col < cols`).
2. **Shapes:** have you tested non-square, non-power-of-two sizes?
3. **Barriers:** does every thread reach the same barriers, the same number of times?
4. **Shared writes:** can two threads write the same shared location in the same phase?
5. **Initialization:** is shared memory set before it's read? It starts with leftover values.
6. **Tools:** run `memcheck` (with the pool turned off), `racecheck` and `synccheck`, and remember what each one can't see.

## 9. Glossary

- **Host / device:** the CPU and the GPU. Each has its own memory.
- **Kernel:** the function that runs on the GPU, once per thread.
- **Thread, block, warp:** one running copy of the kernel; a group of threads that can share memory and barriers; a hardware group of 32 threads that run together.
- **Global ID:** `block_idx.x × block_dim.x + thread_idx.x`, a thread's position across all blocks.
- **Buffer, allocation:** a block of GPU memory with a fixed size.
- **Out of bounds:** an index past the end (or before the start) of a buffer.
- **Canary:** a known value placed next to your data so you can check later whether anything overwrote it.
- **Row-major:** storing a grid row after row, so `[row, col]` is at `row × cols + col`.
- **Shared memory:** small, fast memory that all threads in a block can use. It starts with leftover values.
- **Barrier:** `barrier()`, which waits until every thread in the block gets there.
- **Deadlock / hang:** threads waiting for each other forever.
- **Data race:** a result that depends on the timing of threads touching the same data with nothing ordering them.
- **Read-after-write / write-after-write hazard:** a read that may see an old value / a write that may wipe out another.
- **Atomic operation:** a read-modify-write that the hardware does as one step.
- **Undefined behaviour:** something the rules make no promises about. It can work, fail, or change between GPUs.
- **Sanitizer / debugger:** a tool that watches a whole run and reports problems / a tool that pauses a run so you can inspect it.

## 10. The Full Code

Here is every example program in full, so you can copy one into a file and run it. The line numbers quoted earlier in the post refer to these files.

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

```bash
mojo run histogram.mojo                                    # just run it
mojo build histogram.mojo -o histogram                     # build a binary...
compute-sanitizer --tool racecheck ./histogram             # ...and check it
mojo debug --cuda-gdb --break-on-launch index_math.mojo    # step through it
```

GPU bugs come down to a short list: threads with no data, indices pointing at the wrong place, threads waiting at different barriers, and threads writing over each other. Once you can recognize the symptom of each one, you know which tool to reach for.

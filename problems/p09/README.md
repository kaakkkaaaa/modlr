# Puzzle 09: GPU Debugging Workflow

Three small GPU programs, each selected with a flag. The first writes through a buffer, the second is a sliding-window sum, and the third is a shared-memory filter. Each one is arranged so a run shows a different kind of failure: a buffer that used to have no elements, a kernel that is never launched, and a `barrier()` that not every thread can reach.

## At a glance

| | |
|---|---|
| **Cases** | `--first-case`, `--second-case`, `--third-case` |
| **Data** | 4 floats (`SIZE = 4`) |
| **Launch** | `grid_dim = 1` block, `block_dim = 4` threads |
| **Threads launched** | 4 |
| **New ideas** | a host buffer shorter than the launch, a kernel that is defined but never enqueued, a `barrier()` inside a branch |
| **File** | `p09.mojo` |

`main` reads one argument from `argv()`. No argument, or any other word, prints the usage line and returns.

## 1. First case: the buffer length

`add_10` is the puzzle 01 kernel. Thread `i` writes `a[i] + 10`.

```mojo
def add_10(
    output: Pointer[Scalar[dtype], MutAnyOrigin],
    a: Pointer[Scalar[dtype], MutAnyOrigin],
):
    var i = thread_idx.x;
    output[unsafe_offset=i] = a[unsafe_offset=i] + 10.0;
```

The launch is one block of four threads, so the kernel touches four elements. The line that is commented out allocates an input buffer of length 0:

```mojo
# var input_buf = ctx.enqueue_create_buffer[dtype](0);
```

Four threads then read and write past the end of that allocation. The live code allocates `SIZE` elements and fills them with 0 before the launch, so each thread reads 0 and writes 10.

```mojo
var input_buf = ctx.enqueue_create_buffer[dtype](SIZE);
input_buf.enqueue_fill(0);
var result_buf = ctx.enqueue_create_buffer[dtype](SIZE);
result_buf.enqueue_fill(0);

ctx.enqueue_function[add_10](
    result_buf,
    input_buf,
    grid_dim=BLOCKS_PER_GRID,
    block_dim=THREADS_PER_BLOCK
);
ctx.synchronize();
```

The host never writes `0, 1, 2, 3` into the input, so the result is four 10s, not `10, 11, 12, 13`.

```text
First Case: Try to identify what's wrong without looking at the code.

result: HostBuffer([10.0, 10.0, 10.0, 10.0])
```

## 2. Second case: the kernel is never launched

`process_sliding_window` is meant to add a window of three neighbors for each index. On input `[0, 1, 2, 3]` the edges have only two values:

| Thread | Window | Sum |
|---:|---|---:|
| 0 | `0 + 1` | 1 |
| 1 | `0 + 1 + 2` | 3 |
| 2 | `1 + 2 + 3` | 6 |
| 3 | `2 + 3` | 5 |

That is the list the host prints as expected: `[1.0, 3.0, 6.0, 5.0]`.

The host builds those buffers and those `TileTensor`s, then synchronizes and reads `output_buf`. It never calls `enqueue_function` on `process_sliding_window`. `output_buf` still holds the zeros from `enqueue_fill`, so the comparison fails.

```text
This program computes sliding windo sums for each position...

Input array: [0, 1, 2, 3]
Computing sliding window sums (window size = 3)...
Each position should sum its neighbors: [left + center + right]
Actual result: HostBuffer([0.0, 0.0, 0.0, 0.0])
Expected: [1.0, 3.0, 6.0, 5.0]
[FAIL] Test PASSED - Sliding window sums are incorrect!
Check the window indexing logic...
```

The kernel body has a second limit. `ITER` is 2, and the loop is `for offset in range(ITER)`, so each thread adds only two indexes (`thread_id - 1` and `thread_id`), not the three the message describes. Launching the kernel as written would still miss the expected sums. A window of three needs the offsets `-1, 0, 1`.

## 3. Third case: a barrier not every thread reaches

`collaborative_filter` allocates a shared workspace of `SIZE - 1` slots, three floats. Threads 0, 1, and 2 load `a[thread_id]` into it. Thread 3 does not.

```mojo
if thread_id < SIZE - 1:
    shared_workspace[thread_id] = rebind[Scalar[dtype]](a[thread_id]);
barrier();

if thread_id < SIZE - 1:
    if thread_id > 0:
        shared_workspace[thread_id] += shared_workspace[thread_id - 1] * 0.5;
    barrier();

barrier();
```

The first `barrier()` sits outside the `if`, so all four threads arrive. The second `barrier()` sits inside `if thread_id < SIZE - 1`. Threads 0, 1, and 2 wait there. Thread 3 skips it and goes on to the third `barrier()`. A barrier is a meeting point for every thread in the block. The block cannot pass a barrier that one thread never reaches, so `ctx.synchronize()` does not return.

```text
Third Case: Advanced collaborative filtering with shared memory...
WARNING: This may hang - use Ctrl+C to stop if needed

Input array: [1, 2, 3, 4]
Applying collaborative filter using shared memory...
Each thread cooperates with neighbors for smoothing...
Waiting for GPU computation to complete...
```

Stop that run with Ctrl+C. The same rule is in [puzzle 08](../p08/README.md): keep `barrier()` outside any condition that only some threads take.

## Run

This folder is its own Pixi project. It pins Mojo 1.2.0 and MAX 26.7.0 on the stable MAX channel. `max` has to be installed here: a bare `mojo` binary does not provide `max.gpu`.

```bash
cd problems/p09
pixi install
pixi run mojo p09.mojo --first-case
pixi run mojo p09.mojo --second-case
pixi run mojo p09.mojo --third-case
```

`pixi install` is once. `--third-case` is the run that can hang.

With no flag, the program prints:

```text
Usage: pixi run mojo p09 [--first-case | --second-case] | --third-case]
```

### Run on a Colab GPU

The project also has tasks that run the puzzle on a Google Colab GPU, using the [Google Colab CLI](https://developers.googleblog.com/en/introducing-the-google-colab-cli/) that `pixi install` sets up. Every puzzle folder uses the same Colab machine, named `mojo`, so you start it once and then run any puzzle on it.

```bash
pixi run colab-up            # start a T4 GPU machine, install Mojo 1.2.0 + MAX 26.7.0 on it
pixi run colab-run           # upload p09.mojo and run it there
pixi run colab-status        # running machines and compute units left
pixi run colab-down          # stop the machine when you're done
```

- The first `colab` command asks you to sign in to Google. On the consent screen, tick every permission. If only your name and email are granted, the CLI stops with a "Scope has changed" error.
- `pixi run colab-up L4` picks another GPU. L4, A100, H100 and G4 need a paid Colab plan.
- Run `colab-up` once. A second run while the machine is up tries to create another machine with the same name. Check with `pixi run colab-status`.
- `colab-down` matters: a running machine keeps using your Colab quota.
- `colab-run` launches `p09.mojo` with no flag, so the remote program prints the usage line. The three cases above are the local commands.

---

Previous: [Puzzle 08: Shared memory](../p08/README.md)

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

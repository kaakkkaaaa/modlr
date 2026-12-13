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

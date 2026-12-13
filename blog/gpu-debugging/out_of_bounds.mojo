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

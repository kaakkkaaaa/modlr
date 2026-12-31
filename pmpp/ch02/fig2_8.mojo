# Figure 2.8: Memory management - allocate, copy, and free device memory
# This demonstrates the basic pattern for GPU memory management

from max.gpu.host import DeviceContext

# ========================== KERNEL CODE ==========================


def vec_add(
    a_h: MutPointer[Float32, MutUntrackedOrigin],
    b_h: MutPointer[Float32, MutUntrackedOrigin],
    c_h: MutPointer[Float32, MutUntrackedOrigin],
    n: Int,
    ctx: DeviceContext,
) raises:
    comptime dtype = DType.float32;

    # Allocate device memory
    var a_d = ctx.enqueue_create_buffer[dtype](n);
    var b_d = ctx.enqueue_create_buffer[dtype](n);
    var c_d = ctx.enqueue_create_buffer[dtype](n);

    # Copy data from host to device
    ctx.enqueue_copy(a_d, a_h);
    ctx.enqueue_copy(b_d, b_h);

    # Kernel invocation code would go here

    # Copy result from device to host
    ctx.enqueue_copy(c_h, c_d);

    # Note: Device buffers are automatically freed when they go out of scope
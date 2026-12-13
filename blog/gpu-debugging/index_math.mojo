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

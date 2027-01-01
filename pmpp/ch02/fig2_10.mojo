# Figure 2.10: GPU kernel for vector addition
# Compute vector sum C = A + B
# Each thread performs pairwise addition

from max.gpu import global_idx

# ========================== KERNEL CODE ==========================


def vec_add(
    a: MutPointer[Float32, MutUnsafeUntrackedOrigin],
    b: MutPointer[Float32, MutUnsafeUntrackedOrigin],
    c: MutPointer[Float32, MutUnsafeUntrackedOrigin],
    n: Int,
):
    """GPU kernel for vector addition.

    Each thread computes one element of the output vector.

    Args:
        a: Input vector A (device).
        b: Input vector B (device).
        c: Output vector C (device).
        n: Number of elements in the vectors.
    """
    # Calculate global thread index
    var i = global_idx.x;

    # Boundary check
    if i < n:
        c.unsafe_offset(i)[] = a.unsafe_offset(i)[] + b.unsafe_offset(i)[];
from toolkit import extract_ints, corrected, mean_of

def main():
    var s = "a 1 b 2 c 3";
    try:
        var list = extract_ints(s);
        print(list);
    except e:
        print(e);

    print(t"noon, default: {corrected(24.5, 12)}");
    print(t"noon, bigger: {corrected(24.5, 12, offset=2.0)}");

    var raw: List[Float64] = [22.1, 24.5, 19.8];
    var hours = [9, 12, 16];
    var fixed = List[Float64]();
    for r, h in zip(raw, hours):
        fixed.append(corrected(r, h));
    print(t"corrected: {fixed}");
    print(t"mean after correction: {round(mean_of(fixed), 2)}");
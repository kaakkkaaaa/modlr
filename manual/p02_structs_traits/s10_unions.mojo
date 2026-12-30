union Shape(Copyable, Equatable, Writable):
    case empty();
    case circle(Float64);
    case rect(Float64, Float64);
    case square(Float64);

    def area(self) -> Float64:
        match self:
            case .empty():
                return 0.0;
            case .circle(r):
                return 3.14159 * r * r;
            case .rect(w, h):
                return w * h;
            case .square(side):
                return side * side;
    
    def scale(mut self, k: Float64):
        match self:
            case .circle(ref r):
                r *= k;
            case .rect(ref w, ref h):
                w *= k;
                h *= k;
            case .square(ref side):
                side *= k;
            case .empty():
                pass
    

def corners(shape: Shape) -> Int:
    match shape:
        case .rect(_, _) | .square(_):
            return 4;
        case _:
            return 0;


def main():
    var shapes: List[Shape] = [.rect(2.0, 3.0), .circle(1.0), .square(4.0), .empty()];
    for s in shapes:
        print(s, "area:", s.area(), "corners:", corners(s));
    
    var s = Shape.rect(1.0, 2.0);
    s.scale(10.0);
    print(s);
    if case .rect(w, h) = s:
        print("width", w, "height", h);
    
    s = .empty();
    print(s, s == Shape.empty(), s == Shape.square(1.0));
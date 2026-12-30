enum Direction(Writable):
    case north;
    case east;
    case south;
    case west;

    def turn_right(self) -> Direction:
        match self:
            case .north:
                return .east;
            case .east:
                return .south;
            case .south:
                return .west;
            case .west:
                return .north;
    
    def is_vertical(self) -> Bool:
        match self:
            case .north | .south:
                return True;
            case _ :
                return False;

enum Precision(Writable):
    case single;
    case double;

    def __init__(out self, bits: Int):
        if bits <= 32:
            self = .single;
        else:
            self = .double;


def describe(d: Direction) -> String:
    match d:
        case .north:
            return "up";
        case .south:
            return "down";
        case _:
            return "sideways";


def main() raises:
    var heading = Direction.north;
    print(heading, describe(heading));
    heading = heading.turn_right();
    print(heading, describe(heading), heading.is_vertical());
    print(describe(.south));
    var d2 : Direction = .west;
    print(d2 == Direction.west, d2 != heading);
    var copy = d2;
    print(copy, repr(copy));
    print(Precision(16), Precision(64));
    var visits: Dict[Direction, Int] = {};
    var path: List[Direction] = [.north, .east, .north, .north];
    for step in path:
        visits[step] = visits.get(step, 0) + 1
    print(visits[.north], visits[.east], Direction.south in visits)
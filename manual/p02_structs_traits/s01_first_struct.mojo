struct MyPair:
    var first: Int;
    var second: Int;

    def __init__(out self, first: Int, second: Int):
        self.first = first;
        self.second = second;


def main():
    var mine = MyPair(2, 4);
    print(mine.first, mine.second);
    mine.first = 10;
    print(mine.first + mine.second);
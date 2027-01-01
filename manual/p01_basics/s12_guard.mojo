# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, kaakkkaaaa. All rights reserved.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions:
# https://llvm.org/LICENSE.txt
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #

def parse_port(text: String) -> Optional[Int]:
    guard text.byte_length() > 0 else:
        return None;                   # Boolean guard: leave early
    try:
        var port = Int(text);
        guard 0 < port < 65536 else:
            return None;
        return port;
    except:
        return None;


def key_of(line: String) -> String:
    guard case .some(eq) = line.find("=") else:
        return "(no key)";
    return String(line[byte=:eq]);      # `eq` is still in scope here


def require_positive(n: Int) raises -> Int:
    guard n > 0 else:
        raise Error(t"expected a positive number, got {n}");
    return n;


def describe[size: Int]():
    comptime guard size > 0 else:
        print("empty buffer");
        return
    print("buffer of", size, "bytes");


def main():
    for text in ["8080", "", "99999", "http"]:
        print(t"'{text}' -> {parse_port(text)} ");
    
    print(key_of("port=80"), key_of("garbage"));

    # guard inside a loop: `continue` skips to the next line
    var lines: List[String] = ["port=80", "garbage", "port=x", "port=443"];
    var total = 0;
    for line in lines:
        guard case .some(eq) = line.find("=") else:
            print("skip (no '='):", line);
            continue;
        guard case .some(port) = parse_port(String(line[byte=eq + 1:])) else:
            print("skip (bad port):", line);
            continue;
        total += port;
    print("total:", total);

    try:
        print(require_positive(5));
        print(require_positive(-2));
    except e:
        print("Error:", e);
    
    describe[0]();
    describe[16]();

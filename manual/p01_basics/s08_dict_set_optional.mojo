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

from std.collections import Set

def find_index(items: List[Int], target: Int) -> Optional[Int]:
    for i in range(len(items)):
        if items[i] == target:
            return i;
    return None;

def main() raises:
    # ----- Dict -----
    var capitals: Dict[String, String] = {
        "California": "Sacramento",
        "Hawaii": "Honolulu",
    };
    capitals["Oregon"] = "Salem"   # insert or update
    print(len(capitals), capitals["Hawaii"]);    # [] raises if key missing
    print("Texas" in capitals);
    print(capitals.get("Texas", "unknown"));     # no raise, returns default
    print(capitals.get("Oregon"), capitals.get("Texas"));   # Optional[String]

    for state in capitals:        # keys, in insertion order
        print(state, end="; ");
    print();
    for item in capitals.items(): # key/value entries
        print(t"{item.value}, {item.key}");
    
    var removed = capitals.pop("Hawaii");
    print("removed", removed, "->", len(capitals), "left");

    var empty_scores: Dict[String, Int] = {};
    empty_scores["ada"] = 1;
    print(empty_scores);
    var lengths = {state: state.byte_length() for state in capitals}
    print(lengths);

    # ----- Set -----
    var i_like  = {"sushi", "ice cream", "tacos", "pho"};
    var you_like = {"burgers", "tacos", "salad", "ice cream"};
    print(i_like.intersection(you_like));
    var nums: Set[Int] = {1, 2, 3};
    nums.add(3);
    nums.add(4);
    print(len(nums), 2 in nums);
    var no_tags = Set[String]();
    print(len(no_tags));

    # ----- Optional -----
    var maybe: Optional[Int] = None;
    print(maybe.or_else(0));
    maybe = 42;
    if maybe:
        print("value:", maybe.value());
    if maybe is not None:
        print("not None");
    
    var greeting: Optional[String] = None;
    print(greeting.or_else("Hello"));
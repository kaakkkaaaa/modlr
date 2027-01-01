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

def greet(name: String) -> String:
    """
    Returns a greeting for `name`.

    Args:
        name: Who to greet.
    Returns:
        The greeting text.
    """
    return "Hello, " + name + "!";

def farewell(name: String) -> String:
    """
    Return a farewell for `name`.

    Args:
        name: Who to farewell.
    Returns:
        The farewell text.
    """
    return "Goodbye, " + name + "!";

def main():
    print("Hello, World!");
    print(greet("Kaká")); # a trailing comment
    print(farewell(""))

    # Break long expressions inside (), [], or {}.
    var long_text = (
        "Adjacent string literals"
        " are joined into one string."
    );
    print(long_text);
    print("a", "b", 3, sep="-", end="!\n");
    print("a", "b", 3, sep=",", end="!\n");
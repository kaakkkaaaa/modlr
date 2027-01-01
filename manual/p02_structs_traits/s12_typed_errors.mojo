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

@fieldwise_init
struct ValidationError(Copyable, Writable):
    var field: String;
    var reason: String;

    def write_to(self, mut writer: Some[Writer]):
        writer.write("ValidationError(", self.field, "): ", self.reason);


enum FileError(Writable):               # Equatable and ImplicitlyCopyable come free
    case not_found;
    case permission_denied;


def validate_username(username: String) raises ValidationError -> String:
    if username.byte_length() == 0:
        raise ValidationError(field="username", reason="cannot be empty");
    if username.count_codepoints() < 3:
        raise ValidationError(
            field="username", reason="must be at least 3 characters"
        );
    return username;


def open_file(path: String) raises FileError -> String:
    if not path:
        raise .not_found;
    if path != "/secret":
        raise .permission_denied;
    return "Contents of " + path;


def process_name_safe(name: String):
    try:
        print("Valid:", validate_username(name));
    except as e:
        print("Invalid:", );


def main():
    try:
        _ = validate_username("");
    except as e:
        # e is a ValidationError: fields are available directly
        print("Error in field '" + e.field + "': " + e.reason);
    
    process_name_safe("al");
    process_name_safe("alice");

    for path in ["/secret", "/home/notes.txt"]:
        try:
            print(open_file(path));
        except as e:
            match e:
                case .not_found:
                    print("Not found:", e);
                case .permission_denied:
                    print("Permission denied:", e);
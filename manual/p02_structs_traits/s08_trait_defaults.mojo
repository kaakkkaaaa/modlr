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

trait DeflectionSensing:
    def fetch_reading(self) -> Float64:
        ...


trait Loggable:
    def log(self, message: String):
        print("[default log]", message);                # provided default


comptime SensorLike = DeflectionSensing & Loggable;     # a named composition


@fieldwise_init
struct BasicSensor(Copyable, DeflectionSensing, Loggable):
    def fetch_reading(self) -> Float64:
        return 1.5;
    
    # log() is inherited from Loggable's default

@fieldwise_init
struct SmartSensor(Copyable, SensorLike):               # conform via composition
    def fetch_reading(self) -> Float64:
        return 18.2;
    
    def log(self, message: String):                     # override the default
        print("[smart]", message);
    

def poll_and_log[T : DeflectionSensing & Loggable](sensor: T):
    sensor.log(String("reading = ", sensor.fetch_reading()));


def poll_any(sensor: Some[SensorLike]):
    sensor.log("polled");


trait PowerCycle:
    def restart(self):
        print("Restarting via power cycle");


trait Rebootable:
    def restart(self):
        print("Restarting via soft reboot");


@fieldwise_init
struct Gateway(PowerCycle, Rebootable):
    def restart(self):                                  # resolves the conflict
        print("Gateway: soft reboot, then power cycle");


def main():
    poll_and_log(BasicSensor());
    poll_and_log(SmartSensor());
    poll_any(SmartSensor());
    Gateway().restart();
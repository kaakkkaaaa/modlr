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
    
    comptime absolute_tolerance: Float64 = 0.05;    # shared constant

    def within_tolerance(self) -> Bool:             # provided (default) method
        return abs(self.fetch_reading()) <= Self.absolute_tolerance;


trait CalibratableDeflectionSensing(DeflectionSensing):     # refinement
    def calibrate(mut self):
        ...


trait Pausable:
    comptime max_pause_seconds: Float64;                    # required value

    def pause(self):
        pass                                                # default no-op


@fieldwise_init
struct CapacitiveSensor(Copyable, DeflectionSensing):
    def fetch_reading(self) -> Float64:
        return 21.5;


@fieldwise_init
struct EddyCurrentSensor(CalibratableDeflectionSensing, Copyable):
    var offset: Float64;

    def fetch_reading(self) -> Float64:
        return 0.03 + self.offset;
    
    def calibrate(mut self):
        self.offset = 0.0;


@fieldwise_init
struct Timer(Copyable, Pausable):
    comptime max_pause_seconds: Float64 = 30.0;


def averaged_poll[
    SensorType: DeflectionSensing, //
](sensor: SensorType, samples: Int) -> Float64:
    var total: Float64 = 0.0;
    for _ in range(samples):
        total += sensor.fetch_reading();
    return total / Float64(samples);


def averaged_poll_2(sensor: Some[DeflectionSensing], samples: Int) -> Float64:
    var total: Float64 = 0.0;
    for _ in range(samples):
        total += sensor.fetch_reading();
    return total / Float64(samples);


def compare_readings[
    SensorType: DeflectionSensing
](a: SensorType, b: SensorType) -> Float64:
    return a.fetch_reading() - b.fetch_reading();


def main():
    var cap = CapacitiveSensor();
    var eddy = EddyCurrentSensor(offset=0.5);
    print("cap avg:", averaged_poll(cap, 10));
    print("eddy avg:", averaged_poll_2(eddy, 4));
    print("eddy in tolerance?", eddy.within_tolerance());
    eddy.calibrate();
    print("after calibrate?", eddy.within_tolerance());
    print("diff:", compare_readings(cap, CapacitiveSensor()));
    var t = Timer();
    t.pause();
    print("Timer max pause:", Timer.max_pause_seconds);
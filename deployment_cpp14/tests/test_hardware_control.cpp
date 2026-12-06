#include "hardware_control.hpp"
#include "tracking_bench_guard.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
using namespace deployment;
int main(int argc, char **argv) {
  if (argc == 2 && std::string(argv[1]) == "--emit-commands") {
    std::cout << command_frame(1, "ARM", 0, 75)
              << command_frame(2, "RUN", .1, 90)
              << command_frame(3, "STOP", 0, 75);
    return 0;
  }
  if (argc == 2 && std::string(argv[1]) == "--verify-acks") {
    std::string line;
    unsigned count = 0;
    while (std::getline(std::cin, line)) {
      Ack a;
      assert(parse_ack(line, a) && a.reason == 0);
      assert(a.armed == (count < 2));
      count++;
    }
    assert(count == 3);
    return 0;
  }
  assert(!bench_wire_ok(command_frame(7,"RUN",.09,74),7));
  for(int servo=70;servo<=80;++servo)
    assert(bench_wire_ok(command_frame(7,"RUN",.10,servo),7,true));
  assert(!bench_wire_ok(command_frame(7,"RUN",.10,69),7,true));
  assert(!bench_wire_ok(command_frame(7,"RUN",.10,81),7,true));
  assert(!bench_wire_ok(command_frame(7,"RUN",.100001,75),7,true));
  assert(!bench_wire_ok(command_frame(8,"RUN",.09,74),7,true));
  assert(bench_wire_ok(command_frame(7,"STOP",0,75),7,true));
  Telemetry sample{};
  sample.enc_interval_ms=10;sample.servo_deg=75;
  sample.delta_ticks=7;sample.speed=bench_count_speed(sample);
  sample.gyro_dps=.13*180/pi;
  assert(!bench_sample_ok(sample));
  assert(bench_sample_ok(sample,false,false,true));
  assert(!bench_sample_ok(sample,true,false,false));
  assert(bench_sample_ok(sample,true,false,true));
  sample.gyro_dps=.161443*180/pi;
  assert(bench_sample_ok(sample,false,false,true));
  sample.gyro_dps=.21*180/pi;
  assert(std::string(bench_sample_violation(sample,false,false,true))=="yaw_rate");
  GroundYawPersistence yaw_guard;
  for(double gyro:{.1875,-.3125,-.0625,1.875,-1.5625,-4.3125,2.8125,
                   -4.5625,8.0625,-5.875,9.25}) {
    sample.sequence++;sample.imu_ms+=40;sample.gyro_dps=gyro;
    assert(bench_sample_ok(sample,false,false,true));
    assert(!yaw_guard.update(sample));
  }
  GroundYawPersistence sustained;
  sample.gyro_dps=.13*180/pi;
  for(int i=0;i<3;++i) {
    sample.sequence++;sample.imu_ms+=40;
    assert(sustained.update(sample)==(i==2));
    if(i==0)assert(!sustained.update(sample)); // duplicate does not count
  }
  sample.gyro_dps=0;
  sample.delta_ticks=15;sample.speed=bench_count_speed(sample);
  assert(!bench_sample_ok(sample,false,true,true));
  assert(bench_sample_ok(sample,false,true,true,true));
  assert(!bench_sample_ok(sample,true,true,true,true));
  assert(!bench_sample_ok(sample,false,true,false,true));
  assert(ground_speed_windows_ok(52*Config{}.metres_per_count/.04,95*Config{}.metres_per_count/.08,true));
  assert(!ground_speed_windows_ok(.121,.10,true));
  assert(!ground_speed_windows_ok(.10,.121,true));
  assert(!ground_speed_windows_ok(.10,NAN,true));
  assert(!ground_speed_windows_ok(.10,.10,false));
  sample.delta_ticks=16;sample.speed=bench_count_speed(sample);
  assert(!bench_sample_ok(sample,false,true,true,true));
  sample.delta_ticks=7;sample.speed=bench_count_speed(sample)+.01;
  assert(std::string(bench_sample_violation(sample,false,true,true))=="speed_count_mismatch");
  sample.speed=bench_count_speed(sample);sample.servo_deg=81;
  assert(!bench_sample_ok(sample,false,true,true));
  Pose p{};
  assert(first_ground_pose_ok(p,0,0,0));
  p.x=.25;p.y=.05;p.yaw=.15;
  assert(first_ground_pose_ok(p,0,0,0));
  p.x=.251;assert(!first_ground_pose_ok(p,0,0,0));
  p.x=.1;p.y=.051;assert(!first_ground_pose_ok(p,0,0,0));
  p.y=0;p.yaw=.151;assert(!first_ground_pose_ok(p,0,0,0));
  p.yaw=0;p.x=-.011;assert(!first_ground_pose_ok(p,0,0,0));
  p.x=NAN;assert(!first_ground_pose_ok(p,0,0,0));
  HardwareLimits l;
  auto c = hardware_command(.1, .3962, 0, .05, .1962, l);
  assert(std::abs(c.speed - .11) < 1e-10 && c.servo == 75 && !c.clipped);
  auto left = hardware_command(.1, .1962, 22.835397 * pi / 180, .05, .1962, l);
  assert(left.servo == 105);
  auto right =
      hardware_command(.1, .1962, -22.835397 * pi / 180, .05, .1962, l);
  assert(right.servo == 45);
  l.max_steering = 5.5 * pi / 180;
  auto quant = hardware_command(.1, .1962, l.max_steering, .05, .1962, l);
  assert(std::abs(quant.steering) <= l.max_steering + 1e-10);
  l = HardwareLimits{};
  double previous = wheel_angle(46), upper = previous + .04;
  auto rate =
      hardware_command(.1, .1962, upper, .05, .1962, l, previous - .04, upper);
  assert(rate.steering - previous <= .04 + 1e-10 && rate.servo != 51);
  auto clip = hardware_command(.149, 2, 0, .05, 0, l);
  assert(clip.clipped && clip.speed == l.max_speed);
  bool fail = false;
  try {
    hardware_command(.1, NAN, 0, .05, 0, l);
  } catch (...) {
    fail = true;
  }
  assert(fail);
  auto f = command_frame(3, "RUN", c.speed, c.servo);
  assert(f.find("CTL,1,3,RUN,0.110000,75,") == 0);
  Ack a;
  std::string payload = "ACK,1,3,1,0,120,3";
  assert(parse_ack(checked_frame(payload), a) && a.seq == 3 && a.armed &&
         a.last_seq == 3);
  auto bad = checked_frame(payload);
  bad[6] = '9';
  assert(!parse_ack(bad, a));
  std::cout << "Hardware conversion/calibration and CTL/ACK CRC PASS\n";
}

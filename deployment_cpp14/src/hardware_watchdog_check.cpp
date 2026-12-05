// Neutral-command-only integration test. No CasADi, model, or learning.
#include "hardware_control.hpp"
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstring>
#include <fcntl.h>
#include <iostream>
#include <poll.h>
#include <stdexcept>
#include <sys/file.h>
#include <sys/ioctl.h>
#include <termios.h>
#include <unistd.h>

namespace {
using namespace deployment;
using Clock = std::chrono::steady_clock;
using Ms = std::chrono::milliseconds;
volatile std::sig_atomic_t interrupted = 0;
void on_signal(int) { interrupted = 1; }
void require(bool ok, const char *message) {
  if (!ok) throw std::runtime_error(message);
}
class Bench {
  int fd = -1;
  bool owned = false, confirmed = false, discard = false;
  std::uint32_t seq = UINT32_MAX;
  std::string line;
  Clock::time_point last_tel{};
  Telemetry latest{};
  std::size_t healthy = 0;
  Odometry odom;
  bool monitor = false, manual_motion = false;
  std::size_t stationary_samples = 0, overspeed_samples = 0;
  double peak_abs_speed = 0;
  bool speed_observation = false, observation_started = false;
  std::size_t motion_samples = 0, moving_samples = 0;
  std::int32_t ticks_at_start = 0, ticks_latest = 0;
  Clock::time_point last_speed_print{};

  void send(const std::string &frame) {
    require(owned, "serial not owned");
    std::size_t pos = 0;
    const auto deadline = Clock::now() + Ms(20);
    while (pos < frame.size()) {
      require(Clock::now() < deadline, "serial write deadline");
      const auto n = ::write(fd, frame.data() + pos, frame.size() - pos);
      if (n > 0) pos += static_cast<std::size_t>(n);
      else {
        require(n < 0 && (errno == EAGAIN || errno == EINTR), "serial write failed");
        pollfd p{fd, POLLOUT, 0};
        ::poll(&p, 1, 1);
      }
    }
  }

  // Read whole chunks, retain partial lines, and never run any controller.
  // On shutdown ignore telemetry health so STOP ACK can still be accepted.
  bool pump(Clock::time_point deadline, std::uint32_t expected, Ack *out,
            bool shutdown = false) {
    if (!shutdown) require(!interrupted, "operator interrupted");
    if (Clock::now() >= deadline) return false;
    pollfd p{fd, POLLIN, 0};
    int ready = ::poll(&p, 1, 2);
    if (ready < 0 && errno == EINTR) return false;
    require(ready >= 0 && !(p.revents & (POLLERR | POLLHUP | POLLNVAL)),
            "serial disconnected");
    bool matched = false;
    if (p.revents & POLLIN) {
      char bytes[4096];
      auto n = ::read(fd, bytes, sizeof(bytes));
      if (n < 0 && (errno == EAGAIN || errno == EINTR)) return false;
      require(n > 0, "serial read failed");
      for (ssize_t i = 0; i < n; ++i) {
        char c = bytes[i];
        if (c == '\n') {
          // Consume a complete frame BEFORE validating it. If a safety
          // check throws, the next STOP ACK must not inherit its contents.
          const bool valid_line = !discard;
          std::string frame;
          frame.swap(line);
          discard = false;
          if (valid_line) {
            if (frame.compare(0, 4, "ACK,") == 0) {
              Ack a{};
              if (parse_ack(frame, a)) {
                std::cout << frame << '\n';
                if (out && a.seq == expected && Clock::now() <= deadline && !matched) {
                  *out = a;
                  matched = true;
                }
              }
            } else if (frame.compare(0, 9, "UARTDIAG,") == 0) {
              std::cout << frame << '\n';
            } else if (!shutdown && monitor && frame.compare(0, 4, "TEL,") == 0) {
              Telemetry t{};
              std::string status;
              require(parse(frame, t, status) && t.protocol_version == 2,
                      "invalid TEL2");
              require(t.system_status == 5 && t.system_error == 0 &&
                      odom.update(t, status), "unhealthy telemetry");
              const bool stationary = std::abs(t.speed) <= .02 &&
                  std::abs(t.gyro_dps * pi / 180) <= .1;
              require(manual_motion || stationary, "vehicle not stationary");
              require(t.pwm == 0 && t.servo_deg == 75,
                      "non-neutral reported output");
              if (!healthy || t.imu_ms != latest.imu_ms) {
                last_tel = Clock::now();
                ++healthy;
                stationary_samples = stationary ? stationary_samples + 1 : 0;
                if (speed_observation) {
                  ++motion_samples;
                  ticks_latest = t.total_ticks;
                  if (std::abs(t.speed) > .02) ++moving_samples;
                  peak_abs_speed = std::max(peak_abs_speed,std::abs(t.speed));
                  if (std::abs(t.speed) > .15) ++overspeed_samples;
                  const auto now = Clock::now();
                  if (motion_samples == 1 || now-last_speed_print >= Ms(250)) {
                    last_speed_print = now;
                    std::cout<<"encoder_sample: vx_mps="<<t.speed
                             <<" peak_abs_mps="<<peak_abs_speed
                             <<" total_ticks="<<t.total_ticks
                             <<" delta_ticks="<<t.delta_ticks
                             <<" enc_ms="<<t.enc_ms
                             <<" enc_interval_ms="<<t.enc_interval_ms
                             <<" over_limit_samples="<<overspeed_samples
                             <<'\n'<<std::flush;
                  }
                }
              }
              latest = t;
            }
          }
        } else if (c != '\r' && !discard) {
          if (line.size() < 512) line += c;
          else { line.clear(); discard = true; }
        }
      }
    }
    if (!shutdown && monitor && healthy)
      require(Clock::now() - last_tel <= Ms(120), "telemetry timeout");
    return matched;
  }
  Ack command(const std::string &action, bool shutdown = false) {
    if (!shutdown) require(!interrupted, "operator interrupted");
    const auto id = ++seq;
    const auto frame = command_frame(id, action, 0, 75);
    confirmed = false;
    send((action == "STOP" ? "\r\n" : "") + frame);
    std::cout << "tx_" << action << '=' << id << '\n';
    const auto deadline = Clock::now() + Ms(100);
    Ack a{};
    while (Clock::now() < deadline) {
      if (pump(deadline, id, &a, shutdown)) return a;
    }
    throw std::runtime_error("ACK timeout: " + action);
  }
  void observe(Ms duration) {
    const auto deadline = Clock::now() + duration;
    const auto before = healthy;
    while (Clock::now() < deadline) pump(deadline, 0, nullptr);
    require(healthy > before, "no fresh telemetry during observation");
  }
public:
  void open(const std::string &device) {
    fd = ::open(device.c_str(), O_RDWR | O_NOCTTY | O_NONBLOCK);
    require(fd >= 0, "cannot open serial");
    require(::flock(fd, LOCK_EX | LOCK_NB) == 0, "serial already owned");
    termios t{};
    require(tcgetattr(fd, &t) == 0, "tcgetattr failed");
    cfmakeraw(&t);
    require(cfsetispeed(&t, B115200) == 0 && cfsetospeed(&t, B115200) == 0,
            "baud setup failed");
    t.c_cflag |= CLOCAL | CREAD;
    t.c_cflag &= ~(CSTOPB | CRTSCTS);
    require(tcsetattr(fd, TCSANOW, &t) == 0, "tcsetattr failed");
    require(::ioctl(fd, TIOCEXCL) == 0, "cannot reserve serial");
    owned = true;
    require(tcflush(fd, TCIFLUSH) == 0, "input flush failed");
  }
  void stop() {
    if (!owned || confirmed) return;
    // Retry only the idempotent STOP, never an ARM or positive RUN.
    for (int attempt=0; attempt<2; ++attempt) {
      try {
        const Ack a = command("STOP", true);
        require(a.reason == 0 && !a.armed, "STOP not confirmed");
        confirmed = true;
        std::cout << "final_stop_confirmed=1\n";
        return;
      } catch (const std::runtime_error &) {
        if (attempt == 1) throw;
        std::cerr << "stop_ack_retry=1\n";
      }
    }
  }
  void run() {
    const Ack sync = command("STOP");
    require(sync.reason == 0 && !sync.armed, "initial STOP not confirmed");
    seq = sync.last_seq;
    monitor = true;
    observe(Ms(200));
    require(healthy >= 3, "insufficient stationary telemetry");
    const Ack arm = command("ARM");
    require(arm.armed && arm.reason == 0 && arm.last_seq == arm.seq,
            "ARM not accepted");
    const Ack run = command("RUN");
    require(run.armed && run.reason == 0 && run.last_seq == run.seq,
            "neutral RUN not accepted");
    std::cout << "neutral_run_accepted=1\n";
    const auto silent_start = Clock::now();
    // Intentionally no transmit here; telemetry continues to be monitored.
    observe(Ms(450));
    const double silence_ms = std::chrono::duration<double, std::milli>(
        Clock::now() - silent_start).count();
    const Ack probe = command("RUN");  // neutral only, must be rejected
    const auto mcu_ms = static_cast<std::uint32_t>(probe.ms - run.ms);
    std::cout << "silence_host_ms=" << silence_ms << '\n'
              << "silence_mcu_ms=" << mcu_ms << '\n'
              << "probe_armed=" << probe.armed << '\n'
              << "probe_reason=" << probe.reason << '\n'
              << "healthy_samples=" << healthy << '\n';
    require(mcu_ms >= 300 && mcu_ms <= 1000, "unexpected MCU elapsed time");
    require(!probe.armed && probe.reason == 3 && probe.last_seq == run.seq,
            "watchdog probe did not confirm disarmed");
  }
  void run_overspeed() {
    // Only neutral commands, even if an old/unlatched firmware accepts ARM.
    // Bounded retries for the initial STOP only; never retry ARM/RUN.
    Ack sync{};
    bool synced = false;
    for (int i=0; i<3 && !synced; ++i) {
      try {
        sync=command("STOP");
        synced=sync.reason==0 && !sync.armed;
      } catch (const std::runtime_error &) {
        if (interrupted || i==2) throw;
      }
    }
    require(synced,"initial STOP not confirmed");
    seq=sync.last_seq;
    monitor=true;
    observe(Ms(200));
    require(stationary_samples>=3,"insufficient stationary telemetry");
    const auto arm=command("ARM");
    require(arm.armed && arm.reason==0 && arm.last_seq==arm.seq,
            "ARM not accepted; reset MCU only with actuators disconnected");
    auto last=command("RUN");
    require(last.armed && last.reason==0 && last.last_seq==last.seq,
            "neutral RUN not accepted");
    manual_motion=true;
    observation_started=speed_observation=true;
    ticks_at_start=ticks_latest=latest.total_ticks;
    std::cout<<"neutral_run_accepted=1\n"
             <<"Manually turn the freely supported wheel, motor and servo power OFF. "
               "Stop turning when the latch detection is reported.\n"<<std::flush;
    const auto deadline=Clock::now()+Ms(15000);
    bool latched=false;
    while (Clock::now()<deadline) {
      // Maintain ARM with neutral RUN, with healthy telemetry throughout.
      observe(Ms(65));
      if (Clock::now()>=deadline) break;
      const auto a=command("RUN");
      const auto interval=static_cast<std::uint32_t>(a.ms-last.ms);
      require(interval>0 && interval<250,"neutral RUN interval unsafe/ambiguous");
      if (!a.armed && a.reason==2 && a.last_seq==last.seq) {
        latched=true;
        break;
      }
      require(a.armed && a.reason==0 && a.last_seq==a.seq,
              "unexpected RUN rejection (not overspeed latch)");
      last=a;
    }
    speed_observation=false;
    require(latched,"no overspeed latch within 15s");
    std::cout<<"latch_detected=1\n"
             <<"Stop rotating the wheel now.\n"<<std::flush;
    // STOP cannot clear the speed latch; wait for stationary samples after it.
    stop();
    stationary_samples=0;
    const auto stopped_deadline=Clock::now()+Ms(5000);
    while (stationary_samples<3 && Clock::now()<stopped_deadline)
      pump(stopped_deadline,0,nullptr);
    require(stationary_samples>=3,"wheel not stationary after STOP");
    manual_motion=false;
    const auto probe=command("ARM"); // zero/neutral only
    std::cout<<"arm_probe_armed="<<probe.armed<<'\n'
             <<"arm_probe_reason="<<probe.reason<<'\n';
    require(!probe.armed && probe.reason==2 && probe.last_seq==last.seq,
            "STOP cleared latch or ARM probe not rejected");
    std::cout<<"latch_persists_after_stop=1\n";
  }
  void report_overspeed_observation() const {
    std::cout<<"encoder_observation_started="<<observation_started
             <<"\nencoder_observation_samples="<<motion_samples
             <<"\nencoder_moving_samples="<<moving_samples
             <<"\npeak_abs_tel_speed_mps="<<peak_abs_speed
             <<"\noverspeed_tel_samples="<<overspeed_samples
             <<"\nencoder_ticks_at_start="<<ticks_at_start
             <<"\nencoder_ticks_latest="<<ticks_latest<<'\n'<<std::flush;
  }
  ~Bench() {
    if (owned && !confirmed) {
      try { send("\r\n" + command_frame(++seq, "STOP", 0, 75)); }
      catch (...) {}
    }
    if (owned) ::ioctl(fd, TIOCNXCL);
    if (fd >= 0) ::close(fd);
  }
};
}

int main(int argc, char **argv) {
  std::string device = "/dev/ttyACM0";
  bool disconnected = false, overspeed_check = false;
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--device" && i + 1 < argc) device = argv[++i];
    else if (arg == "--confirm-disconnected") disconnected = true;
    else if (arg == "--overspeed-check") overspeed_check = true;
    else if (arg == "--help") {
      std::cout << "hardware_watchdog_check --confirm-disconnected [--device /dev/ttyACM0] [--overspeed-check]\n"
                   "Motor AND servo power must be disconnected; logic stays powered.\n"
                   "Only neutral ARM/RUN/STOP are supported.\n";
      return 0;
    } else {
      std::cerr << "Unknown/incomplete argument: " << arg << '\n';
      return 1;
    }
  }
  if (!disconnected) {
    std::cerr << "Disconnect motor and servo power; explicit --confirm-disconnected required.\n";
    return 1;
  }
  std::signal(SIGINT, on_signal);
  std::signal(SIGTERM, on_signal);
  Bench bench;
  try {
    bench.open(device);
    if (overspeed_check) bench.run_overspeed();
    else bench.run();
    bench.stop();
    if (overspeed_check) bench.report_overspeed_observation();
    std::cout << (overspeed_check ? "result=PASS_OVERSPEED_LATCH\n"
                                  : "result=PASS_NEUTRAL_DISARM\n");
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "failure=" << e.what() << '\n';
    try { bench.stop(); }
    catch (const std::exception &stop_error) {
      std::cerr << "final_stop_confirmed=0\nstop_error=" << stop_error.what() << '\n';
    }
    if (overspeed_check) bench.report_overspeed_observation();
    std::cout << "result=FAIL\n";
    return 2;
  }
}

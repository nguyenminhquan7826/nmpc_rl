// Fixed low-speed, wheels-raised bench pulse. No NMPC or learning.
#include "hardware_control.hpp"
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstring>
#include <fcntl.h>
#include <iostream>
#include <iomanip>
#include <poll.h>
#include <stdexcept>
#include <sys/file.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#ifdef __linux__
#include <sys/sysmacros.h>
#endif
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
  bool monitor = false, pulse = false, settling = false;
  bool speed020 = false;
  double requested_speed = .03;
  unsigned stable_high_speed = 0;
  std::size_t stationary_samples = 0, pulse_samples = 0;
  double peak_abs_speed = 0, peak_count_speed = 0, peak_window_speed = 0;
  double max_speed_disagreement = 0, sum_speed = 0;
  std::int64_t count_change = 0;
  static constexpr double metres_per_count = 2*pi*.0325/(11*4*19*(38./13.));
  static std::int64_t ticks(std::int32_t a,std::int32_t b) {
    const auto d=static_cast<std::uint32_t>(a)-static_cast<std::uint32_t>(b);
    return d<=0x7fffffffU ? static_cast<std::int64_t>(d) :
                          static_cast<std::int64_t>(d)-4294967296LL;
  }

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
              require(t.enc_interval_ms>0 && t.enc_interval_ms<=100,
                      "invalid encoder interval");
              const double count_v=t.delta_ticks*metres_per_count/(t.enc_interval_ms*.001);
              const auto dc=healthy?ticks(t.total_ticks,latest.total_ticks):0;
              const auto dt=healthy?static_cast<std::uint32_t>(t.enc_ms-latest.enc_ms):0;
              const double window_v=dt?dc*metres_per_count/(dt*.001):0;
              const bool stationary = std::abs(t.speed)<=.02 &&
                  std::abs(count_v)<=.02 && std::abs(window_v)<=.02 &&
                  std::abs(t.gyro_dps*pi/180)<=.1 && t.pwm==0 && t.servo_deg==75;
              require(t.servo_deg==75 && t.pwm>=0,"unexpected actuator report");
              if (pulse || settling) {
                std::cout<<"sample,"<<t.enc_ms<<','<<t.total_ticks<<','
                         <<t.delta_ticks<<','<<t.enc_interval_ms<<','<<t.speed<<','
                         <<count_v<<','<<window_v<<','<<t.pwm<<','
                         <<(pulse?"pulse":"settling")<<'\n';
                peak_abs_speed=std::max(peak_abs_speed,std::abs(t.speed));
                peak_count_speed=std::max(peak_count_speed,std::abs(count_v));
                peak_window_speed=std::max(peak_window_speed,std::abs(window_v));
                max_speed_disagreement=std::max(max_speed_disagreement,std::abs(t.speed-count_v));
              }
              if(speed020&&(pulse||settling)) {
                require(t.speed<.24 && count_v<.24 && window_v<.24 &&
                        t.speed>=-.01 && count_v>=-.01 && window_v>=-.01 &&
                        std::abs(t.speed-count_v)<=.005 && std::abs(t.gyro_dps*pi/180)<=.1,
                        "0.20m/s bench speed/count/yaw guard");
              }
              if (pulse) {
                ++pulse_samples;sum_speed+=t.speed;count_change+=dc;
                require((speed020||(t.speed<.10 && count_v<.10 && window_v<.10)) &&
                        t.speed>=-.01 && count_v>=-.01 && window_v>=-.01,
                        "host speed/direction guard");
                require(std::abs(t.speed-count_v)<=.005,
                        "encoder speed/count mismatch");
                if(speed020&&requested_speed==.1999) {
                  const bool stable=window_v>=.18&&window_v<=.22&&t.speed>=.17&&t.speed<=.23;
                  stable_high_speed=stable?stable_high_speed+1:0;
                }
              } else if (!settling) require(stationary,"vehicle not stationary");
              last_tel=Clock::now();
              ++healthy;
              stationary_samples=stationary?stationary_samples+1:0;
              latest=t;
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
  Ack command(const std::string &action, bool shutdown = false,
              double speed = 0) {
    if (!shutdown) require(!interrupted, "operator interrupted");
    const auto id = ++seq;
    require(speed==0 || (pulse && action=="RUN" && speed==requested_speed &&
            (speed==.03||(speed020&&(speed==.08||speed==.12||speed==.16||speed==.1999)))), 
            "non-bench command refused");
    const auto frame = command_frame(id, action, speed, 75);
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
  explicit Bench(bool high=false):speed020(high) {}
  void open(const std::string &device) {
    if(speed020) {
#ifdef __linux__
      struct stat st{};
      require(device=="/dev/ttyACM0"&&::lstat(device.c_str(),&st)==0&&S_ISCHR(st.st_mode)&&
              major(st.st_rdev)==166&&minor(st.st_rdev)==0,"speed020 requires physical /dev/ttyACM0");
#else
      throw std::runtime_error("speed020 requires Linux physical UART");
#endif
    }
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
    Ack sync{};
    bool synced=false;
    for(int i=0;i<3&&!synced;++i) {
      try { sync=command("STOP");synced=sync.reason==0&&!sync.armed; }
      catch(const std::runtime_error &) {if(interrupted||i==2)throw;}
    }
    require(synced,"initial STOP not confirmed");
    seq=sync.last_seq;monitor=true;
    observe(Ms(240));
    require(stationary_samples>=3,"insufficient stationary telemetry");
    const auto arm=command("ARM");
    require(arm.armed&&arm.reason==0&&arm.last_seq==arm.seq,"ARM rejected");
    std::cout<<"sample,enc_ms,total_ticks,delta_ticks,interval_ms,tel_mps,count_mps,window_mps,pwm,phase\n";
    if(speed020) {
      std::cout<<"host_guard_mps=0.24\n";
      pulse=true;
      for(double target:{.03,.08,.12,.16,.1999}) {
        requested_speed=target;
        stable_high_speed=0;
        std::cout<<"request_mps="<<target<<'\n';
        const auto deadline=Clock::now()+Ms(target==.1999?800:500);
        do {
          const auto a=command("RUN",false,target);
          require(a.armed&&a.reason==0&&a.last_seq==a.seq,"speed020 RUN rejected");
          const auto next=std::min(deadline,Clock::now()+Ms(60));
          while(Clock::now()<next)pump(next,0,nullptr);
        } while(Clock::now()+Ms(100)<deadline);
        while(Clock::now()<deadline)pump(deadline,0,nullptr);
      }
      const bool stable=stable_high_speed>=3;
      pulse=false;stop();
      require(stable&&count_change>0,"speed020 did not settle in target speed band");
      return;
    }
    std::cout<<"request_mps=0.03\nhost_guard_mps=0.10\n";
    pulse=true;
    const auto deadline=Clock::now()+Ms(400);
    // Do not issue another positive command near the end of the pulse.
    do {
      const auto a=command("RUN",false,.03);
      if(!a.armed && a.reason==2) {
        std::cout<<"mcu_range_or_latch_rejection=1\n";
        throw std::runtime_error("MCU rejected RUN; inspect speed_fault_latched");
      }
      require(a.armed&&a.reason==0&&a.last_seq==a.seq,"RUN rejected");
      const auto next=std::min(deadline,Clock::now()+Ms(60));
      while(Clock::now()<next) pump(next,0,nullptr);
    } while(Clock::now()+Ms(100)<deadline);
    while(Clock::now()<deadline) pump(deadline,0,nullptr);
    pulse=false;
    stop();
    require(pulse_samples>=3 && count_change>0,"insufficient forward encoder movement");
  }
  void confirm_stationary() {
    pulse=false;
    if(!monitor || !confirmed)return;
    settling=true;stationary_samples=0;
    const auto deadline=Clock::now()+Ms(2000);
    while(stationary_samples<3 && Clock::now()<deadline)
      pump(deadline,0,nullptr);
    require(stationary_samples>=3,"stationary output not confirmed");
    std::cout<<"stationary_report_confirmed=1\n";
  }
  void report() const {
    std::cout<<std::setprecision(10)
             <<"pulse_samples="<<pulse_samples
             <<"\npeak_abs_tel_speed_mps="<<peak_abs_speed
             <<"\npeak_abs_count_speed_mps="<<peak_count_speed
             <<"\npeak_abs_window_speed_mps="<<peak_window_speed
             <<"\nmax_tel_count_difference_mps="<<max_speed_disagreement
             <<"\npulse_encoder_counts="<<count_change
             <<"\npulse_encoder_distance_m="<<count_change*metres_per_count
             <<"\nmean_pulse_tel_speed_mps="<<(pulse_samples?sum_speed/pulse_samples:0)
             <<"\npeak_tel_wheel_rpm="<<peak_abs_speed*60/(pi*.065)
             <<"\nspeed020_stable_samples="<<stable_high_speed
             <<"\noverspeed_latch_not_required=1\n";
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

int main(int argc,char **argv) {
  std::string device="/dev/ttyACM0";
  bool confirmed=false,speed020=false;
  for(int i=1;i<argc;++i) {
    const std::string arg=argv[i];
    if(arg=="--device" && i+1<argc) device=argv[++i];
    else if(arg=="--confirm-wheels-raised-and-cutoff-ready") confirmed=true;
    else if(arg=="--speed020") speed020=true;
    else if(arg=="--help") {
      std::cout<<"hardware_motor_bench --confirm-wheels-raised-and-cutoff-ready [--device /dev/ttyACM0]\n"
                "Secure raised wheels, disconnect servo power, keep physical motor cutoff within reach.\n"
                "Use verified STM32 speed-guard firmware. Fixed 0.03 m/s short pulse, no floor driving.\n"
                "Optional --speed020: verified experimental-speed020 firmware, raised wheels ONLY, ramp to 0.1999m/s and STOP.\n";
      return 0;
    } else {std::cerr<<"Unknown/incomplete argument\n";return 1;}
  }
  if(!confirmed) {std::cerr<<"Explicit --confirm-wheels-raised-and-cutoff-ready required\n";return 1;}
  std::signal(SIGINT,on_signal);std::signal(SIGTERM,on_signal);
  Bench bench(speed020);
  try {
    bench.open(device);bench.run();bench.confirm_stationary();bench.report();
    std::cout<<(speed020?"result=PASS_SPEED020_BENCH\n":"result=PASS_LOW_SPEED_BENCH\n");return 0;
  } catch(const std::exception &e) {
    std::cerr<<"failure="<<e.what()<<'\n';
    try {bench.stop();} catch(const std::exception &err) {
      std::cerr<<"final_stop_confirmed=0\nstop_error="<<err.what()
               <<"\nCUT MOTOR POWER\n";
    }
    bench.report();std::cout<<"result=FAIL\n";return 2;
  }
}

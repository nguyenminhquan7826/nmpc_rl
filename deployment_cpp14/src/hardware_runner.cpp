#include "hardware_session.hpp"
#include "hse2.hpp"
#include "hse2_hardware.hpp"
#include "hse2_goal.hpp"
#include "hse_timing.hpp"
#include "ground_estimator.hpp"
#include "heading_trial.hpp"
#include "v112.hpp"
#include <memory>
#include "tag_start.hpp"
#include "tracking_flow.hpp"
#include "tracking_slots.hpp"
#include "tracking_bench_guard.hpp"
#include "velocity_shadow.hpp"
#define NMPC_CANONICAL_SPEED020_ESTIMATOR 1
#ifdef __linux__
#include <sys/sysmacros.h>
#endif
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <iostream>
#include <poll.h>
#include <sstream>
#include <sys/file.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <termios.h>
#include <thread>
#include <unistd.h>
namespace {
using namespace deployment;
using Clock = std::chrono::steady_clock;
volatile std::sig_atomic_t interrupted = 0;
void signal_handler(int) { interrupted = 1; }
double seconds(Clock::time_point t) {
  return std::chrono::duration<double>(Clock::now() - t).count();
}
struct Serial {
  int fd = -1;
  bool drive = false, owned = false, stop_confirmed = false, neutral_only = false;
  bool bench_only=false, bench_allow_steering=false, wide_steering=false, servo25=false, servo30=false, full_speed010=false, speed020=false;
  std::uint32_t sequence = 0;
  Clock::time_point last_write{};
  std::ofstream *tx = nullptr;
  ~Serial() {
    if (fd >= 0) {
      if (drive && owned && !stop_confirmed) {
        try {
          send(command_frame(++sequence, "STOP", 0, 75));
        } catch (...) {
        }
      }
      if (owned)
        ::ioctl(fd, TIOCNXCL);
      close(fd);
    }
  }
  void open_device(const std::string &path) {
    fd = ::open(path.c_str(), O_RDWR | O_NOCTTY | O_NONBLOCK);
    ensure(fd >= 0, "Cannot open serial: " + std::string(std::strerror(errno)));
    ensure(flock(fd, LOCK_EX | LOCK_NB) == 0, "Serial already owned");
    termios t{};
    ensure(tcgetattr(fd, &t) == 0, "Cannot read serial attributes");
    cfmakeraw(&t);
    cfsetispeed(&t, B115200);
    cfsetospeed(&t, B115200);
    t.c_cflag |= CLOCAL | CREAD;
    t.c_cflag &= ~CSTOPB;
    t.c_cflag &= ~CRTSCTS;
    ensure(tcsetattr(fd, TCSANOW, &t) == 0, "Cannot configure serial");
    ensure(::ioctl(fd, TIOCEXCL) == 0, "Cannot reserve serial");
    owned = true;
  }
  void send(const std::string &line) {
    ensure(drive && owned && fd >= 0, "Unowned/shadow serial cannot transmit");
    if (neutral_only)
      ensure(line==command_frame(sequence,"STOP",0,75) ||
             line==command_frame(sequence,"ARM",0,75) ||
             line==command_frame(sequence,"RUN",0,75),
             "Neutral serial gate rejected command");
    if (bench_only) ensure(bench_wire_ok(line,sequence,bench_allow_steering,wide_steering,servo25,servo30,full_speed010,speed020),"Bench serial gate rejected command");
    const bool stop=line==command_frame(sequence,"STOP",0,75);
    const std::string frame=bench_only&&stop?"\r\n"+line:line;
    std::size_t n = 0;
    auto start = Clock::now();
    while (n < frame.size()) {
      ensure(seconds(start)<.02,"Serial write deadline");
      if (bench_only && !stop) ensure(!interrupted,"Bench interrupted");
      auto k = ::write(fd, frame.data() + n, frame.size() - n);
      if (k > 0)
        n += static_cast<std::size_t>(k);
      else {
        ensure(k < 0 && (errno == EAGAIN || errno == EINTR),
               "Serial write failed");
        ensure(seconds(start) < .02, "Serial write deadline");
        pollfd p{fd, POLLOUT, 0};
        ::poll(&p, 1, 1);
      }
    }
    last_write=Clock::now();
    if (tx) {
      *tx << frame;
      tx->flush();
      ensure(bool(*tx), "TX log write failed");
    }
  }
};
class Keyboard {
  termios original_{};
  bool active_ = false;

public:
  explicit Keyboard(bool enabled) {
    if (!enabled)
      return;
    ensure(tcgetattr(STDIN_FILENO, &original_) == 0,
           "--keyboard requires an interactive terminal");
    auto mode = original_;
    mode.c_lflag &= ~(ICANON | ECHO);
    mode.c_cc[VMIN] = 0;
    mode.c_cc[VTIME] = 0;
    ensure(tcsetattr(STDIN_FILENO, TCSANOW, &mode) == 0,
           "Cannot configure keyboard terminal");
    active_ = true;
  }
  ~Keyboard() {
    if (active_)
      tcsetattr(STDIN_FILENO, TCSANOW, &original_);
  }

  bool stop_requested(bool &start_requested) const {
    if (!active_)
      return false;
    pollfd input{STDIN_FILENO, POLLIN, 0};
    const int ready = ::poll(&input, 1, 0);
    if (ready < 0 && errno == EINTR)
      return false;
    ensure(ready >= 0, "Keyboard poll failed");
    if (input.revents & (POLLHUP | POLLERR | POLLNVAL))
      return true;
    if (!(input.revents & POLLIN))
      return false;
    char keys[64];
    const auto count = ::read(STDIN_FILENO, keys, sizeof(keys));
    if (count < 0 && errno == EINTR)
      return false;
    ensure(count >= 0, "Keyboard read failed");
    for (ssize_t i = 0; i < count; ++i) {
      if (keys[i] == 'q')
        return true;
      if (keys[i] == 'r')
        start_requested = true;
    }
    return false;
  }
};

struct Options {
  std::string estimator="legacy";
  std::string tag_ip, tag_settings;
  bool manual_start=false;
  double dx_cm=0, dy_cm=0, dyaw_deg=0;
  bool confirm_body_accel=false, confirm_hse2_hardware=false;
  std::string model, settings, reference, output, device, input, mode = "fixed";
  bool drive = false, keyboard = false, x = false, y = false, yaw = false;
  bool tracking_pty_test = false, tracking_neutral_preflight = false;
  bool confirm_disconnected = false, tracking_neutral_hil = false;
  bool tracking_bench_rehearsal = false, tracking_raised_bench=false;
  bool confirm_raised_bench=false, bench_steps_set=false;
  bool bench_velocity80=false, bench_steering=false, confirm_raised_steering=false;
  bool tracking_ground_test=false, ground_rehearsal=false, confirm_ground=false;
  bool ground_figure_eight=false;
  char ground_compact_route=0;
  bool ground_short_route=false, ground_straight_1m=false, ground_arc_050m=false, ground_arc_r2=false, ground_arc_r15=false, ground_arc_r1=false, ground_arc_r08=false, ground_open_racing=false, ground_steering_20deg=false, ground_curve_startup=false, ground_slow_r15=false, ground_r15_yaw015=false, ground_servo25=false, ground_slow_r1=false, ground_servo30_yaw2x=false, ground_vmin025=false, ground_vref010=false, ground_vref020=false, confirm_speed020=false;
  bool confirm_adaptive_ground = false;
  bool ground_vx_upper030 = false;
  unsigned tracking_pty_steps = 2;
  bool tracking_pty_steps_set = false;
  double x0 = 0, y0 = 0, yaw0 = 0, duration = 60, discard_ms = 1000;
  unsigned seed = 0;
  double start_timeout = 60;
};
Options options(int argc, char **argv) {
  Options o;
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    if (a == "--confirm-hse2-hardware") {
      o.confirm_hse2_hardware=true;continue;
    }
    if (a == "--confirm-adaptive-ground") {
      o.confirm_adaptive_ground=true;continue;
    }
    if (a == "--manual-start") {
      ensure(!o.manual_start && i+3<argc,"Expected one --manual-start dX_cm dY_cm dYaw_deg");
      o.manual_start=true;
      o.dx_cm=parse_number(argv[++i],a);
      o.dy_cm=parse_number(argv[++i],a);
      o.dyaw_deg=parse_number(argv[++i],a);
      ensure(std::hypot(o.dx_cm,o.dy_cm)<=3 && std::abs(o.dyaw_deg)<=3,
             "Manual start outside 3 cm / 3 deg tolerance");
      continue;
    }
    if (a == "--tag-start") {
      ensure(i+2<argc && o.tag_ip.empty(),"Specify one --tag-start CAMERA_IP SETTINGS");
      o.tag_ip=argv[++i]; o.tag_settings=argv[++i];
      ensure(!o.tag_ip.empty() && !o.tag_settings.empty(),"Missing tag-start arguments");
      continue;
    }
    if (a == "--confirm-body-accel") {
      o.confirm_body_accel=true;continue;
    }
    if (a == "--ground-estimator") {
      ensure(i+1<argc && o.estimator=="legacy", "Specify one ground estimator");
      o.estimator=argv[++i];
      ensure(o.estimator=="cg" || o.estimator=="ekf" || o.estimator=="ekf-imu",
             "Expected cg, ekf or ekf-imu");
      continue;
    }
    if (a == "--ground-figure-eight") {
      o.ground_figure_eight=true;continue;
    }
    if (a == "--ground-compact-route") {
      ensure(i+1<argc && !o.ground_compact_route, "Specify one compact route B, C or D");
      const std::string route=argv[++i];
      ensure(route=="B" || route=="C" || route=="D", "Expected compact route B, C or D");
      o.ground_compact_route=route[0];continue;
    }
    if (a == "--ground-open-racing") {
      o.ground_open_racing=true;continue;
    }
    if (a == "--ground-vx-upper030") {
      o.ground_vx_upper030=true;continue;
    }
    if (a == "--ground-vref020") {
      o.ground_vref020=true;o.ground_vref010=true;continue;
    }
    if (a == "--confirm-speed020-preflight") {
      o.confirm_speed020=true;continue;
    }
    if (a == "--ground-vref010") {
      o.ground_vref010=true;continue;
    }
    if (a == "--ground-vmin025") {
      o.ground_vmin025=true;continue;
    }
    if (a == "--ground-servo30-yaw2x") {
      o.ground_servo30_yaw2x=true;continue;
    }
    if (a == "--ground-servo25") {
      o.ground_servo25=true;continue;
    }
    if (a == "--ground-steering-20deg") {
      o.ground_steering_20deg=true;continue;
    }
    if (a == "--ground-r15-yaw015" || a == "--ground-arc-yaw015") {
      o.ground_r15_yaw015=true;continue;
    }
    if (a == "--ground-slow-r1") {
      o.ground_slow_r1=true;continue;
    }
    if (a == "--ground-slow-r15") {
      o.ground_slow_r15=true;continue;
    }
    if (a == "--ground-curve-startup") {
      o.ground_curve_startup=true;continue;
    }
    if (a == "--ground-arc-r08-050m") {
      o.ground_arc_r08=true;continue;
    }
    if (a == "--ground-arc-r1-050m") {
      o.ground_arc_r1=true;continue;
    }
    if (a == "--ground-arc-r15-050m") {
      o.ground_arc_r15=true;continue;
    }
    if (a == "--ground-arc-r2-050m") {
      o.ground_arc_r2=true;continue;
    }
    if (a == "--ground-arc-050m") {
      o.ground_arc_050m=true;continue;
    }
    if (a == "--ground-straight-1m") {
      o.ground_straight_1m=true;continue;
    }
    if (a == "--ground-short-route") {
      o.ground_short_route=true;continue;
    }
    if (a == "--tracking-ground-test") {
      o.tracking_ground_test=true;continue;
    }
    if (a == "--tracking-ground-rehearsal") {
      o.ground_rehearsal=true;continue;
    }
    if (a == "--confirm-clear-ground-cutoff-ready") {
      o.confirm_ground=true;continue;
    }
    if (a == "--bench-steering") {
      o.bench_steering=true;continue;
    }
    if (a == "--confirm-raised-wheels-steering-cutoff-ready") {
      o.confirm_raised_steering=true;continue;
    }
    if (a == "--bench-velocity80") {
      o.bench_velocity80=true;continue;
    }
    if (a == "--tracking-raised-bench") {
      o.tracking_raised_bench=true;continue;
    }
    if (a == "--confirm-raised-wheels-servo-off-cutoff-ready") {
      o.confirm_raised_bench=true;continue;
    }
    if (a == "--tracking-bench-rehearsal") {
      o.tracking_bench_rehearsal = true;
      continue;
    }
    if (a == "--tracking-pty-test") {
      o.tracking_pty_test = true;
      continue;
    }
    if (a == "--tracking-neutral-preflight") {
      o.tracking_neutral_preflight = true;
      continue;
    }
    if (a == "--tracking-neutral-hil") {
      o.tracking_neutral_hil = true;
      continue;
    }
    if (a == "--confirm-disconnected") {
      o.confirm_disconnected = true;
      continue;
    }
    if (a == "--drive") {
      o.drive = true;
      continue;
    }
    if (a == "--keyboard") {
      o.keyboard = true;
      continue;
    }
    ensure(i + 1 < argc, "Missing option value");
    std::string v = argv[++i];
    if (a == "--model")
      o.model = v;
    else if (a == "--settings")
      o.settings = v;
    else if (a == "--reference")
      o.reference = v;
    else if (a == "--output")
      o.output = v;
    else if (a == "--device")
      o.device = v;
    else if (a == "--input")
      o.input = v;
    else if (a == "--mode")
      o.mode = v;
    else {
      std::size_t used = 0;
      double n = std::stod(v, &used);
      ensure(used == v.size() && std::isfinite(n), "Invalid numeric argument");
      if (a == "--x0") {
        o.x0 = n;
        o.x = true;
      } else if (a == "--y0") {
        o.y0 = n;
        o.y = true;
      } else if (a == "--yaw0-deg") {
        o.yaw0 = n * pi / 180;
        o.yaw = true;
      } else if (a == "--duration")
        o.duration = n;
      else if (a == "--startup-discard-ms")
        o.discard_ms = n;
      else if (a == "--start-timeout")
        o.start_timeout = n;
      else if (a == "--tracking-bench-steps") {
        ensure(n>=1 && n<=10 && std::floor(n)==n,"Bench permits only 1-10 tracking steps");
        o.tracking_pty_steps=static_cast<unsigned>(n);o.bench_steps_set=true;
      } else if (a == "--tracking-pty-steps") {
        ensure(n>=1 && n<=1000 && std::floor(n)==n,"Invalid PTY step count");
        o.tracking_pty_steps=static_cast<unsigned>(n);
        o.tracking_pty_steps_set=true;
      } else if (a == "--seed") {
        ensure(n >= 0 && n <= 2147483647 && std::floor(n) == n, "Invalid seed");
        o.seed = static_cast<unsigned>(n);
      } else
        throw std::invalid_argument("Unknown option: " + a);
    }
  }
  ensure(o.confirm_raised_bench==(o.tracking_raised_bench&&!o.bench_steering) &&
         o.confirm_raised_steering==(o.tracking_raised_bench&&o.bench_steering),
         "Raised bench requires matching confirmation: servo-off or steering-cutoff-ready");
  ensure(!o.bench_steering || ((o.tracking_raised_bench||o.tracking_ground_test||o.tracking_bench_rehearsal)
         && o.bench_velocity80), "--bench-steering requires bounded bench and --bench-velocity80");
  ensure(!o.bench_steps_set||o.tracking_raised_bench||o.tracking_ground_test,"Bench steps require bounded physical tracking");
  ensure(!o.bench_velocity80 || o.tracking_raised_bench || o.tracking_ground_test || o.tracking_bench_rehearsal,
         "--bench-velocity80 requires explicit raised bench or PTY bench rehearsal");
  ensure(o.confirm_ground==o.tracking_ground_test,
         "Ground test requires --confirm-clear-ground-cutoff-ready");
  ensure(!(o.tracking_ground_test&&o.tracking_raised_bench),
         "Choose ground or raised-wheel test, not both");
  ensure(!o.ground_rehearsal || (o.tracking_bench_rehearsal&&o.tracking_pty_test&&
         !o.tracking_ground_test&&!o.tracking_raised_bench),
         "Ground rehearsal requires virtual UART bench rehearsal");
  ensure(int(o.ground_short_route)+int(o.ground_straight_1m)+int(o.ground_arc_050m)+int(o.ground_arc_r2)+int(o.ground_arc_r15)+int(o.ground_arc_r1)+int(o.ground_arc_r08)+int(o.ground_open_racing)<=1,
         "Choose one ground route");
  ensure(!o.ground_curve_startup || ((o.ground_arc_r15||o.ground_arc_r1||o.ground_arc_r08) && o.ground_steering_20deg &&
         (o.tracking_ground_test||o.ground_rehearsal) && o.bench_velocity80 && o.bench_steering),
         "Curve startup requires explicit bounded R1.5 or R1 ground arc");
  ensure(o.confirm_body_accel==(o.tracking_ground_test && o.estimator=="ekf-imu"),
         "Physical ekf-imu requires --confirm-body-accel for verified gravity-free body acceleration");
  ensure(!o.manual_start || o.tag_ip.empty(),"Choose manual or UDP start");
  ensure((!o.manual_start && o.tag_ip.empty()) || ((o.ground_compact_route || o.ground_figure_eight) &&
         o.ground_vx_upper030 && o.bench_velocity80 && o.estimator!="legacy"),
         "Measured start requires A-D vx030 and a CG estimator");
  ensure(o.estimator=="legacy" || ((o.ground_compact_route || o.ground_figure_eight) &&
         o.ground_vx_upper030 && o.bench_velocity80),
         "CG estimators require bounded A-D vx030 with V80");
  ensure(!o.ground_compact_route || (!o.ground_figure_eight && o.ground_open_racing &&
         o.ground_vref020 && o.duration<=100),
         "Compact route B/C/D requires the bounded speed020 ground or PTY profile, <=100s");
  ensure(!o.ground_figure_eight || (o.ground_open_racing && o.ground_vref020 &&
         o.duration<=80), "Figure Eight requires the bounded speed020 ground or PTY profile, <=80s");
  ensure(!o.ground_vref020 || (o.ground_open_racing && o.duration<=130 &&
         (o.ground_rehearsal || (o.tracking_ground_test&&o.confirm_speed020))),
         "0.20m/s requires explicit full route, <=130s, verified firmware and physical preflight confirmation");
  ensure(!o.ground_vx_upper030 || (o.ground_vref020 && o.ground_vmin025 &&
         o.ground_open_racing && !o.drive &&
         (o.tracking_ground_test || (o.tracking_pty_test && o.ground_rehearsal))),
         "Prediction vx upper 0.30 requires bounded speed020 ground or PTY profile");
  ensure(!o.confirm_adaptive_ground || (
         o.tracking_ground_test && o.confirm_ground &&
         o.ground_open_racing && o.ground_vref020 &&
         o.confirm_speed020 && !o.drive &&
         !o.tracking_raised_bench &&
         !o.tracking_pty_test && !o.ground_rehearsal &&
         (o.mode=="actor_adapt" ||
          o.mode=="critic_adapt" ||
          o.mode=="full_adapt")),
         "Adaptive ground requires confirmed speed020 Open Racing profile");
  ensure(!o.confirm_speed020 || (o.tracking_ground_test&&o.ground_vref020),
         "Speed020 preflight confirmation only applies to physical 0.20m/s trial");
  ensure(!o.ground_open_racing || ((o.tracking_ground_test||o.ground_rehearsal) &&
         o.bench_velocity80 && o.bench_steering && o.ground_steering_20deg && o.ground_servo25 &&
         o.ground_servo30_yaw2x && o.ground_vmin025 && o.ground_vref010 && o.ground_r15_yaw015 &&
         !o.ground_curve_startup && !o.ground_slow_r1 && !o.ground_slow_r15 &&
         !o.bench_steps_set && !o.tracking_pty_steps_set && o.duration<=220),
         "Open Racing requires explicit bounded full-servo profile, neutral startup, <=220s");
  ensure(!o.ground_vref010 || (o.ground_servo30_yaw2x && o.ground_vmin025 &&
         (o.ground_arc_r1||o.ground_arc_r08||o.ground_open_racing) && !o.ground_slow_r1 && !o.ground_slow_r15),
         "Standard-speed full servo requires explicit R1 and 0.025 floor, no slow profile");
  ensure(!o.ground_vmin025 || (o.ground_servo30_yaw2x && (o.ground_slow_r1||o.ground_vref010)),
         "Reduced tracking floor requires explicit R1 full-servo profile");
  ensure(!o.ground_servo30_yaw2x || ((o.ground_slow_r1||o.ground_vref010) && o.ground_servo25 && (o.ground_arc_r1||o.ground_arc_r08||o.ground_open_racing) &&
         o.ground_r15_yaw015 && (o.ground_curve_startup||o.ground_open_racing) && o.ground_steering_20deg),
         "Full servo/yaw experiment requires explicit bounded R1 servo25 profile");
  ensure(!o.ground_slow_r1 || (o.ground_arc_r1 && o.ground_curve_startup &&
         o.ground_servo25 && o.ground_r15_yaw015 && !o.ground_slow_r15),
         "Slow R1 requires explicit R1 servo25 curve profile");
  ensure(!o.ground_slow_r15 || (o.ground_curve_startup && o.ground_arc_r15),
         "Slow R1.5 requires bounded R1.5 curve startup");
  ensure(!o.ground_r15_yaw015 || (((o.ground_curve_startup && (o.ground_arc_r15||o.ground_arc_r1||o.ground_arc_r08)) || o.ground_open_racing) && !o.ground_slow_r15),
         "Arc yaw profile requires explicit R1.5 or R1 curve startup");
  ensure(!o.ground_arc_r08 || (o.ground_vref010 && o.ground_vmin025 && o.ground_servo30_yaw2x),
         "R0.8 requires explicit standard-speed full-servo profile");
  ensure(!o.ground_arc_r1 || (o.ground_curve_startup && o.ground_r15_yaw015),
         "R1 requires explicit curve startup and arc yaw profile");
  ensure(!o.ground_servo25 || ((o.ground_arc_r1||o.ground_arc_r08||o.ground_open_racing) && o.ground_steering_20deg &&
         (o.ground_curve_startup||o.ground_open_racing) && o.ground_r15_yaw015 && !o.ground_slow_r15),
         "Servo25 requires explicit bounded R1 curve profile");
  if(o.ground_arc_r2||o.ground_arc_r15||o.ground_arc_r1||o.ground_arc_r08) {
    ensure(o.ground_steering_20deg,"R2/R1.5/R1 arc requires explicit --ground-steering-20deg");
    o.ground_arc_050m=true;
  }
  if(o.ground_straight_1m||o.ground_arc_050m)o.ground_short_route=true;
  ensure(!o.ground_steering_20deg || ((o.ground_arc_050m||o.ground_open_racing) &&
         (o.tracking_ground_test||o.ground_rehearsal) && o.bench_steering && o.bench_velocity80),
         "20-degree steering requires explicit bounded ground arc test or PTY ground rehearsal");
  ensure(!o.ground_short_route || ((o.tracking_ground_test||o.ground_rehearsal)&&
         !o.bench_steps_set&&!o.tracking_pty_steps_set&&o.duration<=(o.ground_straight_1m?22:15)),
         "Short route requires ground transport, no explicit step count, <=15s");
  if(o.tracking_ground_test||o.ground_rehearsal)
    ensure(o.bench_steering&&o.bench_velocity80&&o.tracking_pty_steps<=10,
           "First ground test requires 80ms feedback, bounded steering, 1-10 steps");
  if(o.tracking_raised_bench||o.tracking_ground_test)
    ensure(!o.tracking_pty_test&&!o.tracking_neutral_preflight&&!o.tracking_neutral_hil&&
           !o.tracking_bench_rehearsal&&!o.drive&&!o.keyboard&&!o.tracking_pty_steps_set&&
           (o.mode=="fixed" || o.confirm_adaptive_ground)&&o.x&&o.y&&o.yaw&&(o.bench_steps_set||o.ground_short_route||o.ground_open_racing)&&o.tracking_pty_steps<=10&&
           o.duration<=(o.ground_open_racing?220:o.ground_straight_1m?22:o.ground_short_route?15:10)&&o.device=="/dev/ttyACM0"&&o.input.empty()&&
           !o.model.empty()&&!o.settings.empty()&&!o.reference.empty()&&!o.output.empty(),
           "Raised bench requires fixed mode, explicit pose/inputs, /dev/ttyACM0, 1-10 bench steps and <=10s; no other transport");
  ensure(!o.tracking_bench_rehearsal ||
         (o.tracking_pty_test && (o.mode=="fixed" || (o.ground_rehearsal && o.ground_open_racing && o.ground_vref020)) && o.x && o.y && o.yaw &&
          o.tracking_pty_steps<=10 && o.duration<=(o.ground_open_racing?220:o.ground_straight_1m?22:(o.ground_slow_r15||o.ground_slow_r1)?15:10)),
         "Bench rehearsal requires PTY, fixed mode, explicit pose, <=10 steps and <=10s");
  ensure(!(o.tracking_pty_test && o.tracking_neutral_preflight),
         "Select only one tracking test transport");
  ensure(!o.tracking_pty_steps_set || o.tracking_pty_test || o.tracking_neutral_preflight,
         "--tracking-pty-steps requires a tracking test");
  ensure(!o.tracking_neutral_hil || o.tracking_neutral_preflight,
         "--tracking-neutral-hil requires --tracking-neutral-preflight");
  ensure(o.confirm_disconnected == o.tracking_neutral_preflight,
         "Neutral preflight requires --confirm-disconnected, motor and servo power OFF");
  if (o.tracking_neutral_preflight && !o.tracking_pty_steps_set)
    o.tracking_pty_steps=48;
  if (o.tracking_pty_test || o.tracking_neutral_preflight)
    ensure(!o.drive && !o.keyboard && o.input.empty() && !o.device.empty() &&
           !o.model.empty() && !o.settings.empty() && !o.reference.empty() &&
           !o.output.empty(), "PTY test requires explicit inputs/device/output, no drive");
  const bool shorthand = o.model.empty() || o.settings.empty() ||
      o.reference.empty() || o.output.empty() ||
      (o.device.empty() && o.input.empty());
  if (o.model.empty()) o.model = "hardware_trial_inputs/initial.model";
  if (o.settings.empty()) o.settings = "hardware_trial_inputs/hardware.settings";
  if (o.reference.empty()) o.reference = "hardware_trial_inputs/reference.csv";
  if (o.device.empty() && o.input.empty()) o.device = "/dev/ttyACM0";
  // Preserve explicit legacy/PTY CLI; shorthand drive always waits for r.
  if (o.drive && shorthand) o.keyboard = true;
  ensure(o.device.empty() != o.input.empty(),
         "Choose exactly one device or replay input");
  ensure(!o.drive || (!o.device.empty() && o.x && o.y && o.yaw),
         "Drive requires serial and explicit x0/y0/yaw0-deg");
  ensure(!o.keyboard || o.drive, "--keyboard requires --drive");
  ensure(o.duration > 0 && o.duration <= 3600 && o.discard_ms >= 0 &&
             o.discard_ms <= 10000 && o.start_timeout > 0 &&
             o.start_timeout <= 600,
         "Invalid duration/discard/start-timeout");
  if(o.ground_open_racing) o.tracking_pty_steps=o.ground_figure_eight?950:o.ground_compact_route?1150:o.ground_vref020?1500:2600;
  if(o.ground_short_route) o.tracking_pty_steps=o.ground_straight_1m?180:(o.ground_slow_r15||o.ground_slow_r1)?140:100;
  return o;
}
std::string default_output(const Options &o) {
  const std::string parent = "hardware_runs";
  if (::mkdir(parent.c_str(), 0755) != 0) {
    ensure(errno == EEXIST, "Cannot create hardware_runs");
    struct stat st{};
    ensure(::stat(parent.c_str(), &st) == 0 && S_ISDIR(st.st_mode),
           "hardware_runs is not a directory");
  }
  const auto stamp = std::chrono::duration_cast<std::chrono::microseconds>(
      std::chrono::system_clock::now().time_since_epoch()).count();
  return parent + "/" + (o.drive ? "drive_" : o.input.empty() ? "shadow_" : "replay_")
      + o.mode + "_" + std::to_string(stamp) + "_" + std::to_string(::getpid());
}
void copy_file(const std::string &a, const std::string &b) {
  std::ifstream in(a, std::ios::binary);
  std::ofstream out(b, std::ios::binary);
  ensure(bool(in) && bool(out), "Cannot snapshot inputs");
  out << in.rdbuf();
  ensure(bool(out), "Snapshot write failed");
}
#include "tracking_pty_test.inc"
} // namespace
int main(int argc, char **argv) {
  using namespace deployment;
  try {
    if (argc == 2 && std::string(argv[1]) == "--help") {
      std::cout << "Run from deployment_cpp14 after prepare.\n"
                   "hardware_runner --mode fixed|actor_adapt|critic_adapt|full_adapt\n"
                   "Defaults: hardware_trial_inputs/{initial.model,hardware.settings,reference.csv},\n"
                   "/dev/ttyACM0, duration 60s, seed 0, new hardware_runs directory.\n"
                   "Options: --model --settings --reference --output --device --input\n"
                   "         --duration --seed --startup-discard-ms --start-timeout\n"
                   "Drive duration starts at first RUN, start timeout defaults to 60s.\n"
                   "Shadow by default. Drive requires --drive and explicit\n"
                   "--x0 X --y0 Y --yaw0-deg DEG; shorthand drive waits for r, q stops.\n"
                   "Use --keyboard for explicit drive. No replay drive.\n"
                   "Integration test only: --tracking-pty-test with explicit /dev/pts/N.\n"
                   "Add --tracking-bench-rehearsal for operator-gated fixed PTY test.\n"
                   "Optional --bench-velocity80: estimated NMPC feedback, independent raw guards.\n"
                   "Optional --bench-steering: servo 70-80; requires --bench-velocity80 and matching confirmation.\n"
                   "First ground test: --tracking-ground-test --confirm-clear-ground-cutoff-ready --bench-steering --bench-velocity80 --tracking-bench-steps 1-10. Fixed mode, straight reference, actual aligned start, /dev/ttyACM0 only.\n"
                   "Short ground route: add --ground-short-route instead of step count; exact 0.50m straight route, <=15s total.\n"
                   "Stage20D: add --ground-steering-20deg to Stage20B; servo 52-98, all other guards unchanged.\n"
                   "Stage39: --ground-vx-upper030 selects prediction vx upper 0.30 only; measured guards and command cap unchanged.\n"
                    "Stage30B: --ground-vref020 replaces --ground-vref010 for compact C v020; physical ground requires --confirm-speed020-preflight.\n"
                   "Stage24: --ground-open-racing selects the existing compact C reference at 0.1m/s, full-servo flags, neutral startup, <=220s.\n"
                    "Stage23A: replace R1 flag/reference with --ground-arc-r08-050m and R0.8 reference; startup 0.065m/s, tracking 0.1m/s.\n"
                    "Stage22F: use --ground-vref010 instead of --ground-slow-r1 with Stage22E flags and R1 0.1m/s reference; command cap 0.0999.\n"
                    "Stage22E: add --ground-vmin025 to Stage22D; tracking state/feedback/command floor 0.025 m/s, unchanged startup and upper limits.\n"
                   "Stage22D: add --ground-servo30-yaw2x to Stage22C; servo 45-105, TRACKING yaw 0.30/0.40, speed cap 0.0699.\n"
                   "Stage22C: add --ground-slow-r1 to Stage22B with 0.065m/s reference and 0.0699m/s command cap; unchanged yaw guards.\n"
                   "Stage22B: add --ground-servo25 to Stage22A; servo 50-100, same speed and yaw guards.\n"
                   "Stage22A: --ground-arc-r1-050m with --ground-curve-startup --ground-steering-20deg --ground-arc-yaw015; same speed and guards as Stage21E.\n"
                   "Stage21E: add --ground-r15-yaw015 to Stage21C; TRACKING sustained yaw 0.15 rad/s, hard 0.20 unchanged.\n"
                   "Stage21D: add --ground-slow-r15 to Stage21C; reference 0.065 m/s, command cap 0.0699 m/s.\n"
                   "Stage21C: add --ground-curve-startup to R1.5 ground arc; ramp startup steering toward reference.\n"
                   "Stage21B: --ground-arc-r15-050m with --ground-steering-20deg; exact left 0.50m arc radius 1.5m.\n"
                   "Stage21A: --ground-arc-r2-050m with --ground-steering-20deg; exact left 0.50m arc radius 2m.\n"
                   "Stage20B: --ground-arc-050m; exact left circular arc 0.50m, radius 4m, <=15s total.\n"
                   "Stage20A: --ground-straight-1m instead of --ground-short-route or step count; exact 1.00m straight route, <=22s total.\n"
                   "Raised-wheel fixed test: --tracking-raised-bench --confirm-raised-wheels-servo-off-cutoff-ready\n"
                   "Requires explicit pose/inputs, --tracking-bench-steps 1-10, --duration <=10, /dev/ttyACM0. No floor driving.\n"
                   "Neutral timing test: --tracking-neutral-preflight --confirm-disconnected\n"
                   "Add --tracking-neutral-hil for virtual dynamics with real neutral ACKs.\n"
                   "Explicit model/settings/reference/output/device required. Motor and servo OFF.\n";
      return 0;
    }
    auto o = options(argc, argv);
    std::map<std::string, Mode> modes{{"fixed", Mode::Fixed},
                                      {"actor_adapt", Mode::ActorAdapt},
                                      {"critic_adapt", Mode::CriticAdapt},
                                      {"full_adapt", Mode::FullAdapt}};
    ensure(modes.count(o.mode), "Invalid mode");
    auto model = read_numbers(o.model, "AC_MODEL_V1"), // đọc dữ liệu số của  các thông số ator và critic
         config = read_numbers(o.settings, "NMPC_HARDWARE_V1"); // lấy các thông số cuẩ bộ điều khienr mpc
    if(o.ground_vmin025) {
      ensure(config.at("state_lower").size()==6 && config.at("state_lower")[0]==.05,
             "Reduced floor requires original verified 0.05 m/s settings");
      config.at("state_lower")[0]=.025;
    }
    if(o.ground_vref020) {
      ensure(scalar(config,"max_speed")==.15 && config.at("state_upper").size()==6 &&
             config.at("state_upper")[0]==.15 && config.at("du_lower").size()==2 &&
             config.at("du_upper").size()==2 && config.at("du_lower")[1]==-.04 &&
             config.at("du_upper")[1]==.04,
             "Speed020 requires original Stage24 settings; effective override is logged");
      config["max_speed"][0]=.24; // actuator mapping / measured domain unchanged
      config["state_upper"][0]=o.ground_vx_upper030?.30:.24;
      config["input_lower"][0] = -4.0;
      config["input_upper"][0] =  4.0;
      config["du_lower"][0] = -0.4;
      config["du_upper"][0] =  0.4;
      config["du_lower"][1] = -0.12;
      config["du_upper"][1] =  0.12;
    }
    // A transferred Actor uses the same observation scale as in training.
    const char *hse_mode=std::getenv("NMPC_HSE2");
    ensure(!o.confirm_hse2_hardware || (hse_mode && std::string(hse_mode)=="hardware"),
           "HSE2 hardware confirmation requires NMPC_HSE2=hardware");
    if(const char *geometry=std::getenv("NMPC_HSE2_GEOMETRY")){
      ensure(std::string(geometry)=="1" && hse_mode && o.ground_figure_eight &&
             !o.ground_compact_route && o.mode=="fixed" && !std::getenv("NMPC_HSE2_CTE_X2"),
             "V1155D geometry trial requires HSE2 Fixed A and standard guards");
    }
    if (hse_mode) {
      ensure(hse2_transport_allowed(hse_mode,o.ground_rehearsal,o.tracking_pty_test,
               o.tracking_ground_test,o.tracking_raised_bench,o.manual_start,
               o.confirm_hse2_hardware,o.device=="/dev/ttyACM0") &&
             o.estimator=="cg" && (o.ground_figure_eight||o.ground_compact_route) &&
             o.tag_ip.empty() && !o.tracking_neutral_preflight &&
             !std::getenv("NMPC_V111_SCALE") && !std::getenv("NMPC_V111_BIAS") &&
             !std::getenv("NMPC_V112_SHADOW") && !std::getenv("NMPC_V113_SHADOW") &&
             !std::getenv("NMPC_V114E") && !std::getenv("NMPC_V113_YAW_TEST"),
             "HSE2 requires isolated A-D PTY or explicitly confirmed physical ground transport");
      verify_v11(model,o.mode);
    }
    if (std::getenv("NMPC_V111_SCALE")) {
      ensure((o.ground_figure_eight || o.ground_compact_route) && o.estimator=="ekf",
             "V11.1 requires A-D ekf");
      verify_v11(model,o.mode);
    }
    if (model.count("transfer_init")) {
      const int transfer = integer(model, "transfer_init", 1, 3);
      if (transfer == 1 || transfer == 3)
        config["feature_length"] = {scalar(model, "train_length")};
    }
    auto path = ReferencePath::load_csv(o.reference); // đọc quỹ đạo tham chiếu
    /*
    khởi tạo các thông số actor-critic
    cấu hình nmpc và phần cứng quỹ đạo tham chiếu
    chế độ điều khiển
    seed cho bộ sinh số ngẫu nhiên
    */
    const double tracking_min = config.at("state_lower").at(0);
    const bool tracking_only = tracking_min > 0;
    // Fail before opening serial or creating outputs. START/STOP handoff is
    // not implemented yet; a tracking-only NMPC must not command standstill.
    ensure(!o.drive || !tracking_only,
           "Tracking-only profile is shadow/replay only; START/STOP not validated");
    HardwareSession session(
        model, config, path, modes.at(o.mode), o.seed,
        o.tracking_raised_bench || o.tracking_ground_test || o.tracking_bench_rehearsal, o.bench_steering, o.ground_steering_20deg, o.ground_vref020?.20:(o.ground_slow_r15||o.ground_slow_r1)?.07:.10,o.ground_servo25,o.ground_servo30_yaw2x,
        ((o.ground_rehearsal && o.tracking_bench_rehearsal &&
        o.tracking_pty_test && o.ground_open_racing &&
        o.ground_vref020 && !o.tracking_ground_test &&
        !o.tracking_raised_bench && !o.drive &&
        o.device.compare(0,9,"/dev/pts/")==0) ||
        o.confirm_adaptive_ground), o.estimator!="legacy",
        hse_mode && o.ground_figure_eight && !o.ground_compact_route);
    if (o.tracking_pty_test || o.tracking_neutral_preflight || o.tracking_raised_bench || o.tracking_ground_test)
      return run_tracking_pty(o,session,path,config);
    const double measured_speed_limit = scalar(config, "max_speed");
    const double tracking_max = config.at("state_upper").at(0);
    // tính toán thời gian và chi phí tính toán của các phần => đánh giá được đáp ứng thời gian thực không
    const double timeout = scalar(config, "state_timeout_ms") * .001,
                 budget = scalar(config, "solve_budget_ms"),
                 ack_timeout = scalar(config, "ack_timeout_ms") * .001;
    ensure(timeout >= .04 && timeout <= .15 && budget > 0 &&
               budget < session.period() * 1000 && ack_timeout > 0 &&
               ack_timeout <= .15,
           "Invalid runtime deadlines");
    
    Config odom_cfg;
    odom_cfg.gyro_sign = 1;
    odom_cfg.max_speed = scalar(config, "max_speed") + .05;
    odom_cfg.x0 = o.x ? o.x0 : path.rows().front().state[4];
    odom_cfg.y0 = o.y ? o.y0 : path.rows().front().state[5];
    odom_cfg.yaw0 = o.yaw ? o.yaw0 : path.rows().front().state[2];
    Odometry odom(odom_cfg);
    
    if (o.output.empty()) o.output = default_output(o);
    ensure(::mkdir(o.output.c_str(), 0755) == 0,
           "Output directory exists or cannot be created");
    std::cerr << "Output: " << o.output << '\n';
    copy_file(o.model, o.output + "/initial.model");
    copy_file(o.settings, o.output + "/settings.txt");
    copy_file(o.reference, o.output + "/reference.csv");
    std::ofstream transitions(o.output + "/transitions.csv");
    transitions << std::setprecision(17)
                << "host_s,command_seq,imu_before_ms,imu_after_ms,ack_ms,"
                   "reward,td,actor_step_norm,critic_step_norm,batch_size";
    for (auto name : {"error", "next_error"})
      for (int j = 0; j < 6; j++)
        transitions << ',' << name << j;
    transitions << ",feedback_ms,observe_total_ms,actor_update_ms,critic_evaluate_ms,critic_update_ms,run_ack_wait_ms\n";
    std::ofstream raw(o.output + "/rx.log", std::ios::binary),
        tx(o.output + "/tx.log", std::ios::binary),
        events(o.output + "/events.csv"), log(o.output + "/control.csv"),
        states(o.output + "/state.csv");
    ensure(bool(raw) && bool(tx) && bool(events) && bool(log) && bool(states),
           "Cannot create logs");
    const auto origin = Clock::now();
    const auto origin_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                               origin.time_since_epoch())
                               .count();
    events << "host_s,event,sequence,detail\n";
    log << std::setprecision(17)
        << "host_s,step,mode,imu_ms,X,Y,yaw,vx,vy_assumed,r,progress,cte,solve_"
           "ms,solver_success,clipped,speed_request,servo_request,a_nmpc,delta_"
           "nmpc,delta_quantized,actor_updates,critic_updates";
    for (auto k :
         {"Q", "R", "P", "obs", "mu", "sigma", "latent", "reference"}) {
      for (int j = 0;
           j < (std::string(k) == "R"     ? 2
                : std::string(k) == "obs" ? 17
                : (std::string(k) == "mu" || std::string(k) == "sigma" ||
                   std::string(k) == "latent")
                    ? 8
                    : 6);
           j++)
        log << ',' << k << j;
    }
    log << ",slot_host_s,period_ms,reference_ms,feature_ms,actor_proposal_ms,warm_start_ms,command_mapping_ms,proposal_total_ms,feedback_ms,control_compute_ms,selected_packet_seq,latest_packet_seq,sample_receipt_age_ms,feedback_interval_ms,drive_phase_trim_ms,solver_attempts,solver_primary_success,solver_primary_ms,solver_primary_status,solver_final_status,solver_max_violation,retry_skipped_budget,retry_budget_exceeded\n";
    states << std::setprecision(17)
           << "host_s,packet_seq,tx_ms,imu_ms,accepted,status,X,Y,yaw,vx,r,"
              "system_status,system_error\n";
    auto event = [&](const std::string &kind, std::uint32_t seq,
                     const std::string &detail) {
      std::string safe = detail.substr(0, 512);
      for (char &c : safe)
        if (c == ',' || c == '\n' || c == '\r')
          c = ' ';
      events << std::setprecision(17) << seconds(origin) << ',' << kind << ','
             << seq << ',' << safe << '\n';
      events.flush();
      ensure(bool(events), "Event log failed");
    };
    Serial port;
    port.drive = o.drive;
    port.tx = &tx;
    std::ifstream replay;
    if (!o.device.empty()) {
      port.open_device(o.device);
      char bytes[2048];
      auto start = Clock::now();
      while (seconds(start) < o.discard_ms * .001) {
        ::read(port.fd, bytes, sizeof(bytes));
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
      tcflush(port.fd, TCIFLUSH);
    } else {
      replay.open(o.input, std::ios::binary);
      ensure(bool(replay), "Cannot open replay input");
    }
    std::signal(SIGINT, signal_handler);
    std::signal(SIGTERM, signal_handler);
    Keyboard keyboard(o.keyboard);
    bool start_requested = !o.keyboard;
    if (o.keyboard)
      std::cerr << "Press r to start, q to stop and exit.\n";
    enum Phase { SyncStop, WaitHealthy, ArmAck, Ready, RunAck, Feedback };
    Phase phase = o.drive ? SyncStop : Ready;
    std::uint32_t expected = 0, last_imu = 0, ack_ms = 0;
    std::size_t step = 0, valid = 0, rejected = 0;
    bool have = false, have_step = false;
    bool tracking_entered = false;
    std::size_t below_tracking_samples = 0;
    std::size_t retry_attempted = 0, retry_recovered = 0,
                retry_skipped_budget = 0, retry_budget_exceeded = 0;
    double measured_speed_max_abs = 0;
    Telemetry latest{};
    Pose pose;
    struct Sample {
      Telemetry telemetry;
      Pose pose;
      Clock::time_point received;
    };
    std::deque<Sample> drive_samples;
    HardwareStep current;
    auto last_host = Clock::now(), sent_at = Clock::now();
    const auto startup_begin = Clock::now();
    auto active_begin = Clock::time_point{};
    const auto active_started = [&]() {
      return active_begin != Clock::time_point{};
    };
    const auto active_elapsed = [&]() {
      return active_started() ? seconds(active_begin) : 0.0;
    };
    const auto time_remaining = [&]() {
      if (!o.drive) return seconds(origin) < o.duration;
      return active_started() ? active_elapsed() < o.duration
                              : seconds(startup_begin) < o.start_timeout;
    };
    // Shadow remains phase-locked to a fixed host clock. Drive trims the
    // host phase toward eligible sensor arrivals to avoid accumulating drift.
    const bool live_shadow = !o.drive && !o.device.empty();
    const auto shadow_period = std::chrono::duration_cast<Clock::duration>(
        std::chrono::duration<double>(session.period()));
    auto shadow_next = Clock::time_point{};
    std::size_t shadow_missed_slots = 0;
    double shadow_lateness_max_ms = 0;
    auto drive_next = Clock::time_point{};
    // Conservative experimental bounds, not a hardware timing guarantee.
    const auto drive_grace = std::chrono::duration_cast<Clock::duration>(
        std::chrono::duration<double>(std::min(.010, session.period() / 8)));
    const double feedback_tolerance = std::min(.015, session.period() * .2);
    // Age measured since host receipt, not absolute sensor capture latency.
    const double sample_age_limit = std::min(timeout, session.period() * .5625);
    const double phase_trim_limit = std::min(.005, session.period() / 16);
    const double sample_age_target = std::min(.010, session.period() / 8);
    std::size_t buffered_selections = 0, phase_trims = 0;
    double phase_trim_sum_ms = 0, phase_trim_max_abs_ms = 0;
    std::vector<double> sample_age_times, imu_interval_times;
    std::size_t drive_deadline_misses = 0, feedback_count = 0;
    double drive_lateness_max_ms = 0, feedback_sum_ms = 0,
           feedback_max_ms = 0, drive_compute_max_ms = 0;
    std::vector<double> solve_times;
    std::vector<double> period_times, compute_times, actor_times, reference_times,
        feature_times, mapping_times, proposal_times, warm_start_times, ack_wait_times,
        actor_update_times, critic_evaluate_times, critic_update_times, observe_times;
    auto previous_slot = Clock::time_point{};
    double run_ack_wait_ms = 0;
    auto elapsed_ms = [](Clock::time_point t) {
      return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
    };
    std::string reason = "completed", buffer;
    bool line_overflow = false;
    int exit_code = 0;
    auto transmit = [&](const std::string &action, double speed, int servo) {
      expected = ++port.sequence;
      port.send(command_frame(expected, action, speed, servo));
      sent_at = Clock::now();
      event("tx_" + action, expected, "requested");
    };
    if (o.drive) {
      port.sequence = UINT32_MAX;
      transmit("STOP", 0, 75);
    }
    auto stop = [&](const std::string &why) {
      reason = why;
      exit_code = 2;
      event("fault", latest.sequence, why);
      session.cancel();
    };
    auto consume = [&](const std::string &line) {
      Ack ack;
      if (line.compare(0, 4, "ACK,") == 0) {
        if (!parse_ack(line, ack)) {
          event("bad_ack", 0, "crc_or_format");
          return;
        }
        event("ack", ack.seq,
              std::to_string(ack.reason) + "_armed_" +
                  std::to_string(ack.armed));
        if (!o.drive || ack.seq != expected)
          return;
        if (phase != SyncStop && phase != ArmAck && phase != RunAck)
          return;
        if (seconds(sent_at) > ack_timeout) {
          stop("ack_timeout");
          return;
        }
        if (ack.reason != 0) {
          stop("command_rejected");
          return;
        }
        if (phase == SyncStop) {
          if (ack.armed) {
            stop("stop_not_confirmed");
            return;
          }
          port.sequence = ack.last_seq;
          phase = WaitHealthy;
        } else if (phase == ArmAck) {
          if (!ack.armed) {
            stop("arm_not_confirmed");
            return;
          }
          phase = Ready;
        } else if (phase == RunAck) {
          if (!ack.armed) {
            stop("run_not_confirmed");
            return;
          }
          run_ack_wait_ms = elapsed_ms(sent_at);
          ack_wait_times.push_back(run_ack_wait_ms);
          session.accept();
          ack_ms = ack.ms;
          phase = Feedback;
        }
        return;
      }
      Telemetry p{};
      std::string status;
      if (!parse(line, p, status)) {
        event("invalid_frame", 0, status);
        return;
      }
      if (p.protocol_version != 2) {
        stop("TEL2_required");
        return;
      }
      // Check every CRC-valid TEL2 before odometry filtering, duplicate
      // rejection, ACK gating or the slower control scheduler. A suspect
      // overspeed sample is fail-closed, not silently discarded.
      measured_speed_max_abs = std::max(measured_speed_max_abs, std::abs(p.speed));
      if (std::abs(p.speed) > measured_speed_limit) {
        event("speed_guard", p.sequence, "overspeed_" + std::to_string(p.speed));
        stop("measured_overspeed");
        return;
      }
      if (tracking_only && tracking_entered &&
          (p.speed < tracking_min || p.speed > tracking_max)) {
        event("speed_guard", p.sequence, "outside_tracking_" + std::to_string(p.speed));
        stop("tracking_speed_outside_domain");
        return;
      }
      bool accepted = odom.update(p, status);
      const auto &s = odom.pose();
      states << seconds(origin) << ',' << p.sequence << ',' << p.tx_ms << ','
             << p.imu_ms << ',' << accepted << ',' << status << ',' << s.x
             << ',' << s.y << ',' << s.yaw << ',' << s.vx << ',' << s.r << ','
             << p.system_status << ',' << p.system_error << '\n';
      states.flush();
      ensure(bool(states), "State log failed");
      if (!accepted) {
        rejected++;
        if (odom.faulted())
          stop("odometry_fault");
        return;
      }
      if (p.system_status != 5 || p.system_error != 0) {
        stop("fusion_unhealthy");
        return;
      }
      if (have &&
          (p.imu_ms == latest.imu_ms || p.imu_sequence == latest.imu_sequence))
        return;
      latest = p;
      pose = s;
      have = true;
      valid++;
      last_host = Clock::now();
      if (tracking_only && !tracking_entered) {
        if (p.speed >= tracking_min && p.speed <= tracking_max) {
          tracking_entered = true;
          event("tracking_gate", p.sequence, "entered");
        } else {
          ++below_tracking_samples;
        }
      }
      if (o.drive) {
        drive_samples.push_back({p, s, last_host});
        while (drive_samples.size() > 8) drive_samples.pop_front();
      }
    };
    auto check_keyboard = [&]() {
      if (keyboard.stop_requested(start_requested)) {
        reason = "operator_stop";
        return true;
      }
      return interrupted != 0;
    };
    auto tick = [&]() {
      if (check_keyboard())
        return;
      if (o.drive &&
          (phase == SyncStop || phase == ArmAck || phase == RunAck) &&
          seconds(sent_at) > ack_timeout) {
        stop("ack_timeout");
        return;
      }
      if (!o.device.empty() && seconds(last_host) > timeout) {
        stop(have ? "telemetry_timeout" : "no_healthy_telemetry");
        return;
      }
      if (!have || (tracking_only && !tracking_entered))
        return;
      // Check even while waiting for RUN ACK, not just when feedback arrives.
      if (o.drive && have_step && Clock::now() > drive_next + drive_grace) {
        ++drive_deadline_misses;
        stop("drive_slot_deadline");
        return;
      }
      if (phase == WaitHealthy) {
        if (!start_requested)
          return;
        if (std::abs(pose.vx) > .02 || std::abs(pose.r) > .1) {
          stop("arm_requires_stationary_vehicle");
          return;
        }
        transmit("ARM", 0, 75);
        phase = ArmAck;
        return;
      }
      if (phase != Ready && phase != Feedback)
        return;
      if (have_step && latest.imu_ms == last_imu)
        return;
      if (live_shadow && have_step) {
        // Never require MCU timestamps to differ by exactly Ts: 79 ms of
        // sensor progress must not force a further 40 ms wait on the host.
        if (Clock::now() < shadow_next)
          return;
      }
      // Keep latest for liveness, health and diagnostics. Use the selected
      // telemetry AND its matching odometry snapshot for learning/control.
      Sample selected{latest, pose, last_host};
      double imu_interval_ms = 0;
      if (have_step && o.drive) {
        if (Clock::now() < drive_next)
          return;
        ensure(phase == Feedback, "Drive requires acknowledged previous command");
        bool found = false;
        bool interval_candidate = false;
        for (auto it = drive_samples.rbegin(); it != drive_samples.rend(); ++it) {
          const auto delta_ms = static_cast<std::uint32_t>(it->telemetry.imu_ms - last_imu);
          const double delta = delta_ms * .001;
          if (delta + 1e-6 < session.period() - feedback_tolerance ||
              delta > session.period() + feedback_tolerance + 1e-6)
            continue;
          const auto after = static_cast<std::uint32_t>(it->telemetry.read_start_ms - ack_ms);
          if (after == 0 || after >= 0x80000000U) continue;
          interval_candidate = true;
          if (seconds(it->received) > sample_age_limit) continue;
          selected = *it;
          imu_interval_ms = delta_ms;
          found = true;
          break;
        }
        if (!found) {
          if (interval_candidate) {
            stop("drive_feedback_stale");
            return;
          }
          const double latest_delta =
              static_cast<std::uint32_t>(latest.imu_ms - last_imu) * .001;
          if (latest_delta > session.period() + feedback_tolerance + 1e-6)
            stop("drive_feedback_interval");
          return;
        }
      }
      if (have_step && !live_shadow && !o.drive) {
        const auto delta =
            static_cast<std::uint32_t>(latest.imu_ms - last_imu) * .001;
        if (delta + 1e-6 < session.period())
          return;
      }
      const auto slot_begin = Clock::now();
      const auto slot_due = o.drive && have_step ? drive_next : slot_begin;
      if (o.drive && have_step && slot_begin > slot_due + drive_grace) {
        ++drive_deadline_misses;
        stop("drive_slot_deadline");
        return;
      }
      const double sample_age_ms =
          std::chrono::duration<double, std::milli>(slot_begin - selected.received).count();
      if (o.drive && sample_age_ms > sample_age_limit * 1000) {
        stop("drive_feedback_stale");
        return;
      }
      const auto &sample = selected.telemetry;
      const auto &control_pose = selected.pose;
      if (o.drive && sample.sequence != latest.sequence) {
        ++buffered_selections;
        event("buffered_feedback", sample.sequence,
              "latest_" + std::to_string(latest.sequence));
      }
      double feedback_this_ms = 0;
      if (phase == Feedback) {
        auto after = static_cast<std::uint32_t>(sample.read_start_ms - ack_ms);
        if (after == 0 || after >= 0x80000000U)
          return;
        // Complete the last acknowledged transition without sending a RUN
        // that would extend beyond the requested active duration.
        bool truncating = active_elapsed() + session.period() >= o.duration;
        const auto feedback_begin = Clock::now();
        auto update = session.feedback(control_pose, false, truncating);
        const double feedback_ms =
            std::chrono::duration<double, std::milli>(Clock::now() - feedback_begin).count();
        feedback_this_ms = feedback_ms;
        observe_times.push_back(update.observe_total_ms);
        critic_evaluate_times.push_back(update.critic_evaluate_ms);
        if (update.batch_size) actor_update_times.push_back(update.actor_update_ms);
        if (o.mode == "critic_adapt" || o.mode == "full_adapt")
          critic_update_times.push_back(update.critic_update_ms);
        ++feedback_count;
        feedback_sum_ms += feedback_ms;
        feedback_max_ms = std::max(feedback_max_ms, feedback_ms);
        transitions << seconds(origin) << ',' << expected << ',' << last_imu
                    << ',' << sample.imu_ms << ',' << ack_ms << ','
                    << session.reward() << ',' << update.td << ','
                    << update.actor_step_norm << ',' << update.critic_step_norm
                    << ',' << update.batch_size;
        for (const auto &v : {current.error, session.next_error()})
          for (double x : v)
            transitions << ',' << x;
        transitions << ',' << feedback_ms << ',' << update.observe_total_ms
                    << ',' << update.actor_update_ms << ',' << update.critic_evaluate_ms
                    << ',' << update.critic_update_ms << ',' << run_ack_wait_ms << '\n';
        transitions.flush();
        ensure(bool(transitions), "Transition log failed");
        event("learning", sample.sequence,
              "td_" + std::to_string(update.td) + "_actor_step_" +
                  std::to_string(update.actor_step_norm) + "_critic_step_" +
                  std::to_string(update.critic_step_norm));
        phase = Ready;
        if (session.reached() || truncating) {
          reason = session.reached() ? "route_completed" : "duration_completed";
          exit_code = 0;
          return;
        }
      }
      auto start = Clock::now();
      double phase_trim_ms = 0;
      if (o.drive) {
        drive_lateness_max_ms = std::max(
            drive_lateness_max_ms,
            std::chrono::duration<double, std::milli>(slot_begin - slot_due).count());
        // Follow sensor phase gradually; never jump a full telemetry frame.
        // Keep nominal Ts in NMPC and learning. Log the actual host period.
        const double phase_error = std::chrono::duration<double>(
            selected.received - slot_due).count() + sample_age_target;
        const double trim = std::max(-phase_trim_limit,
                                     std::min(phase_trim_limit, phase_error));
        const auto trimmed = slot_due + shadow_period +
            std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(trim));
        // Do not squeeze two executions together even if the prior slot was late.
        const auto earliest = slot_begin + shadow_period - drive_grace;
        drive_next = std::max(trimmed, earliest);
        phase_trim_ms = std::chrono::duration<double, std::milli>(
            drive_next - (slot_due + shadow_period)).count();
        if (std::abs(phase_trim_ms) > .001) ++phase_trims;
        phase_trim_sum_ms += phase_trim_ms;
        phase_trim_max_abs_ms = std::max(phase_trim_max_abs_ms, std::abs(phase_trim_ms));
        sample_age_times.push_back(sample_age_ms);
        if (have_step) imu_interval_times.push_back(imu_interval_ms);
        // Future selections must never reuse a state at/before this sample.
        while (!drive_samples.empty() &&
               drive_samples.front().telemetry.sequence != sample.sequence)
          drive_samples.pop_front();
        if (!drive_samples.empty()) drive_samples.pop_front();
      }
      if (live_shadow) {
        if (!have_step) {
          shadow_next = start + shadow_period;
        } else {
          const double late_ms =
              std::chrono::duration<double, std::milli>(start - shadow_next).count();
          shadow_lateness_max_ms = std::max(shadow_lateness_max_ms, late_ms);
          shadow_next += shadow_period;
          // Skip overdue slots (and slots too close to a late execution).
          // Never execute multiple steps in a burst to catch up.
          while (shadow_next <= start + shadow_period / 2) {
            shadow_next += shadow_period;
            ++shadow_missed_slots;
          }
        }
      }
      current = session.propose(control_pose);
       if (current.retry.attempts == 2) {
         ++retry_attempted;
         if (current.success) ++retry_recovered;
       }
       if (current.retry.skipped_budget) ++retry_skipped_budget;
       if (current.retry.exceeded_budget) ++retry_budget_exceeded;
      const double proposal_ms = elapsed_ms(start);
      const double compute_ms = elapsed_ms(slot_begin);
      const double slot_host_s = std::chrono::duration<double>(slot_begin - origin).count();
      const bool has_period = previous_slot != Clock::time_point{};
      const double period_ms = has_period
          ? std::chrono::duration<double, std::milli>(slot_begin - previous_slot).count() : 0;
      previous_slot = slot_begin;
      if (has_period && !o.device.empty()) period_times.push_back(period_ms);
      compute_times.push_back(compute_ms);
      actor_times.push_back(current.actor_proposal_ms);
      reference_times.push_back(current.reference_ms);
      feature_times.push_back(current.feature_ms);
      mapping_times.push_back(current.command_mapping_ms);
      proposal_times.push_back(proposal_ms);
      warm_start_times.push_back(current.warm_start_ms);
      solve_times.push_back(current.solve_ms);
      step++;
      last_imu = sample.imu_ms;
      have_step = true;
      log << seconds(origin) << ',' << step << ',' << o.mode << ','
          << sample.imu_ms << ',' << control_pose.x << ',' << control_pose.y << ',' << control_pose.yaw
          << ',' << control_pose.vx << ",0," << control_pose.r << ',' << current.progress << ','
          << current.cte << ',' << current.solve_ms << ',' << current.success
          << ',' << current.command.clipped << ',' << current.command.speed
          << ',' << current.command.servo;
      if (current.success)
        log << ',' << current.control[0] << ',' << current.control[1] << ','
            << current.command.steering;
      else
        log << ",,,";
      log << ',' << session.actor_updates() << ',' << session.critic_updates();
      for (const auto &v :
           {current.q, current.r, current.p, current.observation, current.mu,
            current.sigma, current.latent, current.reference})
        for (double x : v)
          log << ',' << x;
      log << ',' << slot_host_s << ',';
      if (has_period && !o.device.empty()) log << period_ms;
      log << ',' << current.reference_ms << ',' << current.feature_ms
          << ',' << current.actor_proposal_ms << ',' << current.warm_start_ms
          << ',' << current.command_mapping_ms << ',' << proposal_ms
          << ',' << feedback_this_ms << ',' << compute_ms
          << ',' << sample.sequence << ',' << latest.sequence << ',';
      if (!o.device.empty()) log << sample_age_ms;
      log << ',';
      if (o.drive && has_period) log << imu_interval_ms;
      log << ',';
      if (o.drive) log << phase_trim_ms;
      log << ',' << current.retry.attempts << ',' << current.retry.primary_success
          << ',' << current.retry.primary_ms << ',' << current.retry.primary_status
          << ',' << current.retry.final_status << ',' << current.retry.max_violation
          << ',' << current.retry.skipped_budget << ',' << current.retry.exceeded_budget
          << '\n';
      log.flush();
      ensure(bool(log), "Control log failed");
      if (current.reached) {
        session.cancel();
        reason = "route_completed";
        exit_code = 0;
        return;
      }
      if (current.retry.exceeded_budget) {
        stop("tracking_solver_budget_exceeded");
        return;
      }
      if (!current.success) {
        stop("solver_failure");
        return;
      }
      if (current.solve_ms > budget || seconds(last_host) > timeout) {
        stop("solve_deadline_or_stale_state");
        return;
      }
      if (o.drive) {
        if (current.command.clipped) {
          stop("command_clipped");
          return;
        }
        // Include feedback, learning, proposal and logging in the budget.
        // Reserve the existing serial write bound before starting RUN.
        drive_compute_max_ms = std::max(
            drive_compute_max_ms,
            std::chrono::duration<double, std::milli>(Clock::now() - slot_begin).count());
        if (Clock::now() + std::chrono::milliseconds(20) >= drive_next) {
          ++drive_deadline_misses;
          stop("loop_deadline");
          return;
        }
        if (check_keyboard())
          return;
        if (!time_remaining()) {
          if (active_started()) {
            session.cancel();
            reason = "duration_completed";
          } else {
            stop("start_timeout");
          }
          return;
        }
        // Start the active clock immediately before the first RUN write.
        // Startup discard, STOP/ARM synchronization and operator wait are excluded.
        if (!active_started()) {
          active_begin = Clock::now();
          event("active_start", expected + 1U, "first_run");
        }
        transmit("RUN", current.command.speed, current.command.servo);
        if (Clock::now() >= drive_next) {
          ++drive_deadline_misses;
          stop("run_write_deadline");
          return;
        }
        phase = RunAck;
      } else {
        session.cancel();
        event("shadow", latest.sequence, "not_sent_not_learned");
      }
    };
    try {
      while (!interrupted && reason == "completed" && time_remaining()) {
        if (port.fd >= 0) {
          pollfd p{port.fd, POLLIN, 0};
          int ready = ::poll(&p, 1, 2);
          ensure(ready >= 0 || errno == EINTR, "Serial poll failed");
          if (ready > 0) {
            ensure(!(p.revents & (POLLERR | POLLHUP | POLLNVAL)),
                   "Serial disconnected");
            char bytes[4096];
            auto count = ::read(port.fd, bytes, sizeof(bytes));
            if (count > 0) {
              raw.write(bytes, count);
              raw.flush();
              ensure(bool(raw), "RX log failed");
              for (ssize_t i = 0; i < count; i++) {
                char c = bytes[i];
                if (c == '\n') {
                  if (!line_overflow && reason == "completed")
                    consume(buffer);
                  buffer.clear();
                  line_overflow = false;
                } else if (c != '\r' && !line_overflow) {
                  if (buffer.size() < 512)
                    buffer += c;
                  else {
                    buffer.clear();
                    line_overflow = true;
                    event("oversize", 0, "discard_until_newline");
                  }
                }
              }
            } else
              ensure(count < 0 && (errno == EAGAIN || errno == EINTR),
                     "Serial read failed");
          }
          if (reason == "completed")
            tick();
        } else {
          std::string line;
          if (!std::getline(replay, line))
            break;
          raw << line << '\n';
          if (line.size() > 512) {
            event("oversize", 0, "replay_skipped");
            continue;
          }
          consume(line);
          if (reason == "completed")
            tick();
        }
      }
      if (interrupted) {
        reason = "interrupted";
        exit_code = 2;
      }
      if (!have && reason == "completed") {
        reason = "no_healthy_telemetry";
        exit_code = 2;
      }
      if (tracking_only && !tracking_entered && reason == "completed") {
        reason = "tracking_not_started";
        exit_code = 2;
      }
      if (o.drive && reason == "completed") {
        if (active_started())
          reason = "duration_completed";
        else {
          reason = "start_timeout";
          exit_code = 2;
        }
      }
    } catch (const std::exception &e) {
      reason = "runtime_error";
      exit_code = 2;
      event("exception", latest.sequence, e.what());
    }
    // Do not run the controller or learn during shutdown. Keep the original
    // termination reason; final STOP status and exit code are independent.
    const double active_duration_s = active_elapsed();
    session.cancel();
    std::string final_stop_status = "not_applicable";
    double final_stop_ack_wait_ms = 0;
    std::uint32_t final_stop_seq = 0;
    if (o.drive) {
      final_stop_status = "write_failed";
      try {
        transmit("STOP", 0, 75);
        final_stop_seq = expected;
        final_stop_status = "ack_timeout";
        // Continue the existing stream framing, but parse only ACK.
        // Never re-enter consume(), tick(), or send ARM/RUN in shutdown.
        while (!port.stop_confirmed && seconds(sent_at) < ack_timeout) {
          pollfd p{port.fd, POLLIN, 0};
          const int ready = ::poll(&p, 1, 2);
          if (ready < 0 && errno == EINTR) continue;
          ensure(ready >= 0 && !(p.revents & (POLLERR | POLLHUP | POLLNVAL)),
                 "Serial disconnected during STOP confirmation");
          if (!(p.revents & POLLIN)) continue;
          char bytes[4096];
          const auto count = ::read(port.fd, bytes, sizeof(bytes));
          if (count < 0 && (errno == EAGAIN || errno == EINTR)) continue;
          ensure(count > 0, "STOP ACK read failed");
          raw.write(bytes, count);
          raw.flush();
          ensure(bool(raw), "STOP RX log failed");
          for (ssize_t i = 0; i < count; ++i) {
            const char c = bytes[i];
            if (c == '\n') {
              Ack ack{};
              if (!line_overflow && parse_ack(buffer, ack) &&
                  ack.seq == final_stop_seq && seconds(sent_at) <= ack_timeout) {
                final_stop_ack_wait_ms = elapsed_ms(sent_at);
                event("ack", ack.seq, std::to_string(ack.reason) + "_armed_" +
                                         std::to_string(ack.armed));
                if (ack.reason == 0 && !ack.armed) {
                  port.stop_confirmed = true;
                  final_stop_status = "confirmed";
                } else if (!port.stop_confirmed) {
                  final_stop_status = "rejected_or_armed";
                }
              }
              buffer.clear();
              line_overflow = false;
            } else if (c != '\r' && !line_overflow) {
              if (buffer.size() < 512) buffer += c;
              else {
                buffer.clear();
                line_overflow = true;
              }
            }
          }
        }
      } catch (const std::exception &e) {
        if (!port.stop_confirmed && final_stop_status != "write_failed")
          final_stop_status = "read_failed";
        event("stop_confirmation_exception", final_stop_seq, e.what());
      }
      event("final_stop", final_stop_seq, final_stop_status);
      if (!port.stop_confirmed) {
        // Destructor makes one best-effort STOP retry. MCU watchdog and
        // independent power cutoff remain necessary; never report success.
        exit_code = 2;
      }
    }
    write_numbers(o.output + "/final.model", "AC_MODEL_V1", session.model());
    std::ofstream summary(o.output + "/summary.txt");
    summary << "host_origin_steady_ns=" << origin_ns << "\nmode=" << o.mode
            << "\ndrive=" << o.drive << "\nseed=" << o.seed
            << "\nreason=" << reason << "\nvalid_samples=" << valid
            << "\nrejected_samples=" << rejected << "\ncontrol_steps=" << step
            << "\nactor_updates=" << session.actor_updates()
            << "\ncritic_updates=" << session.critic_updates()
            << "\nvy_assumed_zero=1\nkalman_used=0\n"
            << "measured_speed_limit_mps=" << measured_speed_limit
            << "\nmeasured_speed_max_abs_mps=" << measured_speed_max_abs
            << "\ntracking_gate_enabled=" << tracking_only
            << "\ntracking_gate_entered=" << tracking_entered
            << "\nbelow_tracking_samples=" << below_tracking_samples
            << "\nretry_attempted=" << retry_attempted
            << "\nretry_recovered=" << retry_recovered
            << "\nretry_skipped_budget=" << retry_skipped_budget
            << "\nretry_budget_exceeded=" << retry_budget_exceeded << '\n'
            << "scheduler=" << (o.drive ? "host_periodic_drive" :
                                 live_shadow ? "host_periodic_shadow" : "imu_sample_gated")
            << '\n';
    if (o.drive) {
      summary << "requested_active_duration_s=" << o.duration
              << "\nstart_timeout_s=" << o.start_timeout
              << "\nactive_started=" << active_started()
              << "\nactive_start_host_s="
              << (active_started() ? std::chrono::duration<double>(active_begin - origin).count() : 0)
              << "\nactive_duration_s=" << active_duration_s
              << "\nfinal_stop_seq=" << final_stop_seq
              << "\nfinal_stop_status=" << final_stop_status
              << "\nfinal_stop_confirmed=" << port.stop_confirmed
              << "\nfinal_stop_ack_wait_ms=" << final_stop_ack_wait_ms
              << "\nexit_code=" << exit_code
              << "\ndrive_feedback_policy=buffered_phase_trim\n"
              << "drive_buffered_selections=" << buffered_selections
              << "\ndrive_phase_trims=" << phase_trims
              << "\ndrive_phase_trim_sum_ms=" << phase_trim_sum_ms
              << "\ndrive_phase_trim_max_abs_ms=" << phase_trim_max_abs_ms
              << "\ndrive_sample_receipt_age_limit_ms=" << sample_age_limit * 1000
              << "\ndrive_deadline_misses=" << drive_deadline_misses
              << "\ndrive_lateness_max_ms=" << drive_lateness_max_ms
              << "\ndrive_compute_max_ms=" << drive_compute_max_ms
              << "\nfeedback_count=" << feedback_count
              << "\nfeedback_mean_ms="
              << (feedback_count ? feedback_sum_ms / feedback_count : 0)
              << "\nfeedback_max_ms=" << feedback_max_ms << '\n';
    }
    if (live_shadow) {
      summary << "shadow_missed_slots=" << shadow_missed_slots
              << "\nshadow_lateness_max_ms=" << shadow_lateness_max_ms << '\n';
    }
    if (!solve_times.empty()) {
      std::sort(solve_times.begin(), solve_times.end());
      double sum = 0;
      for (double t : solve_times)
        sum += t;
      summary << "solve_mean_ms=" << sum / solve_times.size()
              << "\nsolve_p95_ms="
              << solve_times[static_cast<std::size_t>(.95 *
                                                      (solve_times.size() - 1))]
              << "\nsolve_max_ms=" << solve_times.back() << '\n';
    }
    auto profile = [&](const std::string &name, std::vector<double> &v) {
      if (v.empty()) return;
      double sum = 0;
      for (double x : v) sum += x;
      std::sort(v.begin(), v.end());
      summary << name << "_count=" << v.size() << '\n'
              << name << "_mean_ms=" << sum / v.size() << '\n'
              << name << "_p95_ms=" << v[static_cast<std::size_t>(.95 * (v.size()-1))] << '\n'
              << name << "_max_ms=" << v.back() << '\n';
    };
    profile("period", period_times);
    profile("drive_sample_receipt_age", sample_age_times);
    profile("drive_feedback_interval", imu_interval_times);
    profile("control_compute", compute_times);
    profile("reference", reference_times);
    profile("feature", feature_times);
    profile("actor_proposal", actor_times);
    profile("warm_start", warm_start_times);
    profile("command_mapping", mapping_times);
    profile("proposal_total", proposal_times);
    profile("run_ack_wait", ack_wait_times);
    profile("observe_total", observe_times);
    profile("actor_update", actor_update_times);
    profile("critic_evaluate", critic_evaluate_times);
    profile("critic_update", critic_update_times);
    summary.flush();
    ensure(bool(summary) && bool(raw) && bool(states),
           "Final log write failed");
    std::cerr << "Hardware runner: " << reason << " steps=" << step
              << " drive=" << o.drive;
    if (o.drive) std::cerr << " final_stop=" << final_stop_status;
    std::cerr << '\n';
    return exit_code;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}

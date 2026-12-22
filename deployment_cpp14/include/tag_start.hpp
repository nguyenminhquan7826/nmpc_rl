#pragma once
#include "numeric_io.hpp"
#include "telemetry.hpp"
#include <array>
#include <cstring>
#include <deque>
#ifdef __linux__
#include <arpa/inet.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

namespace deployment {
// Camera and Pi use the same axes. The translation depends on the camera
// reference CSV directory, not on the dimensions of the calibration arena.
class TagStart {
  struct Sample { double camera_s, arrival_s, x, y, yaw; };
  std::deque<Sample> window_;
  Pose ref_, pose_;
  double max_pos_, max_yaw_, started_=0, last_camera_=-1, last_rx_=-1;
  bool locked_=false;
  int fd_=-1;
  std::uint32_t source_=0;
  const char *reason_="no_packets";
  static double wrap(double a) { return std::remainder(a,2*pi); }
  static double real(const unsigned char *p) {
    static_assert(sizeof(double)==8 && std::numeric_limits<double>::is_iec559,"Need IEEE double");
    std::uint64_t u=0;
    for (int i=7;i>=0;--i) u=(u<<8)|p[i];
    double v;
    std::memcpy(&v,&u,sizeof(v));
    return v;
  }
  void reject(const char *why) {
    window_.clear();
    reason_=why;
  }
public:
  const int port, id;
  const double dx, dy;
  explicit TagStart(const Numbers &cfg, const std::array<double,6> &initial)
    : max_pos_(scalar(cfg,"max_position_cm")*.01),
      max_yaw_(scalar(cfg,"max_yaw_deg")*pi/180),
      port(integer(cfg,"port",1024,65535)), id(integer(cfg,"tag_id",0,586)),
      dx(field(cfg,"camera_minus_route_m",2)[0]), dy(field(cfg,"camera_minus_route_m",2)[1]) {
    ensure(cfg.size()==5 && max_pos_>0 && max_pos_<=.04 && max_yaw_>0 &&
           max_yaw_<=5*pi/180 && std::abs(dx)<1 && std::abs(dy)<1,"Invalid tag start limits");
    ref_.x=initial[4]; ref_.y=initial[5]; ref_.yaw=initial[2];
  }
  TagStart(const TagStart &)=delete;
  TagStart &operator=(const TagStart &)=delete;
  ~TagStart() { stop(); }
  const Pose &pose() const { return pose_; }
  bool locked() const { return locked_; }
  const char *reason() const { return reason_; }
  double age(double now) const { return now-last_rx_; }
  double timestamp() const { return last_camera_; }
  size_t count() const { return window_.size(); }
  // Decode Python struct '<dIdddddB'. The camera clock is monotonic on a
  // different host. Use its deltas for ordering and Pi time for freshness.
  void ingest(const unsigned char *p, size_t length, double now) {
    if (length!=53) return reject("bad_binary_format");
    const auto tag=std::uint32_t(p[8])|(std::uint32_t(p[9])<<8)|
                   (std::uint32_t(p[10])<<16)|(std::uint32_t(p[11])<<24);
    if (tag!=static_cast<unsigned>(id)) {
      if (window_.empty()) reason_="wrong_tag";
      return;
    }
    const double ts=real(p), x=real(p+12)-dx, y=real(p+20)-dy, yaw=real(p+28);
    const double v=real(p+36), omega=real(p+44);
    if (p[52]!=1 || !std::isfinite(ts) || ts<0 || !std::isfinite(x) ||
        !std::isfinite(y) || !std::isfinite(yaw) || !std::isfinite(v) ||
        !std::isfinite(omega)) return reject("invalid_tracking");
    if (ts<=last_camera_) return reject("duplicate_or_reordered");
    if (last_rx_>=0 && (ts-last_camera_>.15 || now-last_rx_>.15)) reject("stream_gap");
    last_camera_=ts; last_rx_=now;
    if (std::abs(v)>.015 || std::abs(omega)>.06) return reject("vehicle_moving");
    if (std::hypot(x-ref_.x,y-ref_.y)>max_pos_ ||
        std::abs(wrap(yaw-ref_.yaw))>max_yaw_) return reject("outside_start_tolerance");
    if (locked_) {
      if (std::hypot(x-pose_.x,y-pose_.y)>.006 ||
          std::abs(wrap(yaw-pose_.yaw))>.75*pi/180) reject("pose_changed");
      return;
    }
    if (!window_.empty()) {
      const auto &first=window_.front();
      if (std::hypot(x-first.x,y-first.y)>.006 || std::abs(wrap(yaw-first.yaw))>.75*pi/180)
        reject("unstable_pose");
    }
    window_.push_back({ts,now,x,y,ref_.yaw+wrap(yaw-ref_.yaw)});
    if (window_.size()>128) return reject("excess_packet_rate");
    const double span=ts-window_.front().camera_s, elapsed=now-window_.front().arrival_s;
    if (std::abs(span-elapsed)>.15) return reject("inconsistent_timing");
    if (window_.size()<15 || span<.7 || elapsed<.7) {
      reason_="waiting_for_stability";
      return;
    }
    // Angles have already been unwrapped about the selected route heading.
    for (const auto &s:window_) {
      pose_.x+=s.x; pose_.y+=s.y; pose_.yaw+=s.yaw;
    }
    pose_.x/=count(); pose_.y/=count(); pose_.yaw/=count();
    locked_=true; reason_="locked";
  }
  bool healthy(double now) const {
    return locked_ && !window_.empty() && age(now)>=0 && age(now)<=.15;
  }
  void stop() {
#ifdef __linux__
    if (fd_>=0) ::close(fd_);
#endif
    fd_=-1;
  }
#ifdef __linux__
  void listen(const std::string &ip,double now) {
    ensure(fd_<0 && ::inet_pton(AF_INET,ip.c_str(),&source_)==1 && source_!=0,
           "Expected camera computer IPv4 address");
    fd_=::socket(AF_INET,SOCK_DGRAM|SOCK_NONBLOCK|SOCK_CLOEXEC,0);
    sockaddr_in local{};
    local.sin_family=AF_INET; local.sin_port=htons(port);
    ensure(fd_>=0 && ::bind(fd_,reinterpret_cast<sockaddr*>(&local),sizeof(local))==0,
           "Cannot open AprilTag UDP port");
    started_=now;
  }
  // Bounded nonblocking drain. Never starve the UART or process UDP after ARM.
  bool poll(double now) {
    if (fd_<0) return false;
    if (locked_ && age(now)>.15) { reject("stale_pose"); return false; }
    for (int n=0;n<32;++n) {
      unsigned char data[54];
      sockaddr_in from{}; socklen_t len=sizeof(from);
      auto bytes=::recvfrom(fd_,data,sizeof(data),0,reinterpret_cast<sockaddr*>(&from),&len);
      if (bytes<0) {
        if (errno==EINTR) continue;
        if (errno!=EAGAIN && errno!=EWOULDBLOCK) { reject("socket_error"); return false; }
        return locked_ ? healthy(now) : now-started_<10;
      }
      if (from.sin_addr.s_addr!=source_) {
        if (window_.empty()) reason_="wrong_source_ip";
        continue;
      }
      ingest(data,static_cast<size_t>(bytes),now);
      if (locked_ && !healthy(now)) return false;
    }
    reject("udp_backlog");
    return false;
  }
#endif
};
}

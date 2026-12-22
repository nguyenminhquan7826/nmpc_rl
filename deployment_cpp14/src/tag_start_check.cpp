// Listen only. No UART, ARM or controller.
#include "tag_start.hpp"
#include "reference_path.hpp"
#include <chrono>
#include <iostream>
#include <thread>

int main(int argc,char **argv) try {
  using namespace deployment;
  ensure(argc==4,"Usage: tag_start_check CAMERA_IP SETTINGS REFERENCE");
  const auto path=ReferencePath::load_csv(argv[3]);
  const auto &r=path.rows().front().state;
  TagStart tag(read_numbers(argv[2],"APRILTAG_START_V1"),r);
  const auto epoch=std::chrono::steady_clock::now();
  auto now=[&](){return std::chrono::duration<double>(std::chrono::steady_clock::now()-epoch).count();};
  tag.listen(argv[1],now());
  std::cout<<"UDP "<<tag.port<<" from "<<argv[1]<<", tag "<<tag.id
           <<". Expected camera X="<<r[4]+tag.dx<<" Y="<<r[5]+tag.dy
           <<" yaw_deg="<<r[2]*180/pi<<std::endl;
  while (!tag.locked()) {
    if (!tag.poll(now())) throw std::runtime_error(std::string("No valid stationary pose: ")+tag.reason());
    std::this_thread::sleep_for(std::chrono::milliseconds(4));
  }
  const auto &p=tag.pose();
  std::cout<<std::setprecision(9)<<"Camera X="<<p.x+tag.dx<<" Y="<<p.y+tag.dy
           <<"\nPi X="<<p.x<<" Y="<<p.y<<" yaw_deg="<<p.yaw*180/pi
           <<"\nPosition error (cm)="<<100*std::hypot(p.x-r[4],p.y-r[5])
           <<" yaw error (deg)="<<(p.yaw-r[2])*180/pi
           <<" lateral error (cm)="<<100*((p.y-r[5])*std::cos(r[2])-(p.x-r[4])*std::sin(r[2]))
           <<"\nPreview only. A run will acquire a new pose.\n";
  return 0;
} catch (const std::exception &e) {
  std::cerr<<e.what()<<'\n';return 1;
}

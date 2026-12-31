#include "hse2.hpp"
#include <iomanip>
#include <iostream>
using namespace deployment;
int main(int argc,char**argv){
  if(argc==2 && std::string(argv[1])=="--calibration"){
    std::cout<<std::setprecision(17)<<HseCalibration::nominal<<" "<<HseCalibration::encoder
             <<" "<<HseCalibration::heading<<" "<<HseCalibration::lever<<"\n";
    return 0;
  }
  const bool geometry=argc>=2&&std::string(argv[1])=="--geometry";
  const bool tag=argc==3&&std::string(argv[2])=="--tag-origin";
  if(argc!=1 && (!geometry || (argc!=2&&!tag)))return 1;
  Hse2 filter(geometry,tag);
  Telemetry t{};
  Pose p{};
  std::cout<<std::setprecision(17);
  while(std::cin>>t.sequence){
    if(!(std::cin>>t.enc_ms>>t.imu_ms>>t.total_ticks>>t.pwm>>t.speed
                >>p.x>>p.y>>p.yaw>>p.r)||!filter.update(t,p)){
      std::cerr<<"Invalid HSE2 input at row "<<filter.rows+1<<"\n";
      return 2;
    }
    std::cout<<filter.pose.x<<' '<<filter.pose.y<<' '<<filter.pose.yaw<<' '
             <<filter.bias<<' '<<filter.rejected<<' '<<filter.rest<<' '<<filter.filtered_v<<' '<<filter.pose.r<<' '<<filter.pose.vy<<'\n';
  }
  return !std::cin.eof() || !filter.rows;
}

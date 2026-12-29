#include "hse2.hpp"
#include <iomanip>
#include <iostream>
using namespace deployment;
int main(){
  Hse2 filter;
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
             <<filter.bias<<' '<<filter.rejected<<' '<<filter.rest<<'\n';
  }
  return !std::cin.eof() || !filter.rows;
}

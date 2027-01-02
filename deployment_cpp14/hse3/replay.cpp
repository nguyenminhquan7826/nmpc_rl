#include "hse3.hpp"
#include <iostream>
#include <iomanip>
using namespace deployment;
template<class Mat> bool spd(Mat p){
  for(int i=0;i<8;++i)for(int j=0;j<=i;++j){
    if(!std::isfinite(p[i][j])||std::abs(p[i][j]-p[j][i])>1e-10)return false;
    double a=p[i][j];
    for(int k=0;k<j;++k)a-=p[i][k]*p[j][k];
    if(i==j && !(a>0))return false;
    p[i][j]=i==j?std::sqrt(a):a/p[j][j];
  }
  return true;
}
int main(int argc,char**argv){
  Hse3Params cfg{};
  if(argc>=5&&argc<=7)cfg={std::stod(argv[1]),std::stod(argv[2]),std::stod(argv[3]),std::stod(argv[4])};
  else if(argc!=1)return 1;
  bool lut=true;
  if(argc>=6){
    const std::string mapping=argv[5];
    if(mapping!="legacy" && mapping!="V1155A")return 1;
    lut=mapping=="V1155A";
  }
  Hse3 f(true,true,cfg,lut);
  bool geometry=true;
  if(argc==7){
    const std::string b=argv[6];
    if(b!="off" && b!="geometry")return 1;
    geometry=b=="geometry";
  }
  Hse2 base(geometry,geometry);
  Telemetry t{}; Pose p{};
  std::cout<<std::setprecision(17);
  while(std::cin>>t.sequence){
    if(!(std::cin>>t.enc_ms>>t.imu_ms>>t.total_ticks>>t.pwm>>t.speed>>p.x>>p.y>>p.yaw>>p.r>>t.servo_deg)
      ||!f.update(t,p)||!base.update(t,p)||!spd(f.covariance())||!spd(f.output_covariance())){
      std::cerr<<"replay failure seq "<<t.sequence<<"\n";return 2;
    }
    std::cout<<f.pose.x<<" "<<f.pose.y<<" "<<f.pose.yaw<<" "<<f.filtered_v<<" "<<f.pose.r<<" "
             <<f.bias<<" "<<f.rejected<<" "<<f.servo_valid<<" "<<f.servo_residual<<" "
             <<base.pose.x<<" "<<base.pose.y<<" "<<base.pose.yaw<<" "<<f.pose.travel;
    for(int j=0;j<5;++j){
      if(f.variance[j]>0 && std::abs(f.nis[j]-std::pow(f.innovation[j],2)/f.variance[j])>1e-8)return 3;
      std::cout<<" "<<f.nis[j];
    }
    std::cout<<"\n";
  }
  return !std::cin.eof()||!f.rows;
}

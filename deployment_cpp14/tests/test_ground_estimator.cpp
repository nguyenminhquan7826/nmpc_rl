#include "tracking_bench_guard.hpp"
#include "ground_estimator.hpp"
#include "reference_path.hpp"
#include <cassert>
#include <cmath>
#include <stdexcept>
using namespace deployment;

int main(int argc, char **argv) {
  const std::vector<double> m{2.4006116,.044,.4,.35,.130952381,.119047619,.02,9.81,.01};
  const double lr=m[5];
  auto near=[](double a,double b){assert(std::abs(a-b)<1e-9);};
  // Known rigid body acceleration at an IMU behind and right of the CG.
  auto a=GroundEstimator::to_center(.4+.03+.004,-.1-.03+.004,.2,.3);
  near(a[0],.4); near(a[1],-.1);
  for (double sign : {-1.,1.}) {
    GroundEstimator cg("cg",m,-1), legacy("legacy",m,-1), ekf("ekf",m,-1);
    Config c;
    c.x0=2; c.y0=1; c.gyro_sign=1; c.metres_per_count=.0001;
    Odometry odom(c);
    Telemetry t{};
    t.flags=3; t.servo_deg=75;
    for (int i=0;i<=400;++i) {
      t.sequence=t.imu_sequence=t.enc_sequence=i;
      t.tx_ms=t.enc_ms=t.imu_ms=40*i;
      // Travel around a 1 m circle crossing the BNO heading wrap.
      t.total_ticks=i*80;
      t.yaw_deg=std::fmod(360.01-sign*i*.008*180/pi,360.);
      t.gyro_dps=sign*.2*180/pi; t.speed=.2;
      std::string status;
      assert(odom.update(t,status));
      for (auto *e : {&cg,&legacy,&ekf}) assert(e->update(t,odom.pose(),false));
      const Pose raw=odom.pose(), g=cg.pose();
      near(legacy.pose().x,raw.x); near(legacy.pose().vy,0);
      near(g.yaw,sign*i*.008); near(g.travel,i*.008);
      near(g.x,raw.x+lr*(std::cos(g.yaw)-1));
      near(g.y,raw.y+lr*std::sin(g.yaw)); near(g.vy,sign*lr*.2);
      assert(std::abs(ekf.pose().yaw-g.yaw)<.02);
      assert(std::abs(ekf.pose().vy-g.vy)<.01);
    }
    assert(!ekf.update(t,odom.pose(),false));
  }
  GroundEstimator imu("ekf-imu",m,-1);
  Telemetry t{};
  t.servo_deg=75; t.ax=.15; t.ay=-.25;
  Pose p{};
  for (int i=0;i<25;++i) {
    t.imu_sequence=i; t.imu_ms=t.enc_ms=40*i;
    assert(!imu.ready() && imu.update(t,p,true));
  }
  assert(imu.ready());
  near(imu.bias_x(),t.ax); near(imu.bias_y(),t.ay);
  t.imu_ms=t.enc_ms=1000; t.imu_sequence++;
  p.travel=.004; t.speed=p.vx=.1;
  assert(imu.update(t,p,false) && imu.accel_updates()==1);
  near(imu.ax(),0); near(imu.ay(),0);
  GroundEstimator bad("ekf-imu",m,-1);
  assert(!bad.update(t,p,true));
  t.imu_ms=t.enc_ms=1040; t.imu_sequence++; t.ay=9.81;
  assert(!imu.update(t,p,false));
  assert(argc==5);
  for (int k=1;k<argc;++k) {
    auto path=ReferencePath::load_csv(argv[k]);
    auto cad=path;
    path.use_cg_heading(lr);
    if(k==1) {
      // A Fixed, packet 53740. Last accepted projections from packet 53739.
      CorridorEvidence evidence;
      Pose sample{};
      sample.travel=7.22783;
      sample.x=3.7866091461174141;sample.y=1.2626320099542978;sample.yaw=5.1574722256732297;
      double progress=7.2960394585, distance=0;
      assert(ground_reference_pose_ok(path,sample,progress,distance,&evidence));
      assert(std::abs(evidence.yaw_error-.146198)<1e-5);
      sample.x=3.7896335869214623;sample.y=1.2608033725150181;sample.yaw=5.1619312541593;
      progress=7.2981084587;
      assert(!ground_reference_pose_ok(path,sample,progress,distance,&evidence));
      assert(std::string(evidence.reason)=="yaw" && std::abs(evidence.yaw_error-.153698)<1e-5);
      assert(progress==7.2981084587);
      const auto trial=CorridorTrial::RouteA10cm;
      assert(!ground_reference_pose_ok(path,sample,progress,distance,&evidence,trial));
      assert(std::string(evidence.reason)=="yaw");
      // Replay HSE2 seq 7848 using the previous local projection.
      auto guard=cad;
      guard.use_cg_heading(.11);
      progress=5.5277351668520751;
      sample.x=2.4613421262358943; sample.y=1.5366526945789376;
      sample.yaw=7.1261767620771224; sample.travel=5.535;
      assert(!ground_reference_pose_ok(guard,sample,progress,distance,&evidence));
      assert(std::string(evidence.reason)=="distance");
      assert(ground_reference_pose_ok(guard,sample,progress,distance,&evidence,trial));
      assert(std::abs(distance-.05000081)<1e-7);
      sample.x+=.08;
      assert(!ground_reference_pose_ok(guard,sample,progress,distance,&evidence,trial));
      assert(std::string(evidence.reason)=="distance" && evidence.distance>.10);
    }
    for (size_t i=0;i<path.rows().size();++i) {
      const auto &x=path.rows()[i].state, &r=cad.rows()[i].state;
      near(x[4],r[4]); near(x[5],r[5]); near(x[1],lr*x[3]);
      near(x[2]+std::atan2(x[1],x[0]),r[2]); near(std::hypot(x[0],x[1]),.2);
    }
  }
}


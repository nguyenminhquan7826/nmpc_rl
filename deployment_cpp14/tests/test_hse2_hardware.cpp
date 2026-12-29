#include "hse2_hardware.hpp"
#include <cassert>
#include <iostream>
using namespace deployment;
int main(){
  assert(hse2_transport_allowed("control",true,true,false,false,false,false,false));
  assert(hse2_transport_allowed("hardware",false,false,true,false,true,true,true));
  assert(!hse2_transport_allowed("control",false,false,true,false,true,true,true));
  assert(!hse2_transport_allowed("hardware",true,true,false,false,true,true,true));
  assert(!hse2_transport_allowed("hardware",false,false,true,false,true,false,true));
  assert(!hse2_transport_allowed("hardware",false,false,true,false,false,true,true));
  assert(!hse2_transport_allowed("hardware",false,false,true,false,true,true,false));
  assert(!hse2_transport_allowed("hardware",false,false,true,true,true,true,true));
  assert(!hse2_transport_allowed("unknown",false,false,true,false,true,true,true));
  Hse2ClockCheck hse,hsi,gap,reverse,roll;
  for(unsigned i=0;i<=100;i++){
    assert(hse.add(1000+40*i,.04*i+.001*(i%2)));
    assert(roll.add(uint32_t(0xfffffff0u+40*i),.04*i));
    assert(hsi.add(1000+40*i,.04*i/1.01725)==(i<100));
    if(i<100)assert(!hse.ready);
  }
  assert(hse.ready && std::abs(hse.ppm)<10);
  assert(roll.ready && std::abs(roll.ppm)<1);
  assert(!hsi.ready && hsi.ppm>17000);
  assert(gap.add(100,0)&&!gap.add(180,.08));
  assert(reverse.add(100,1)&&!reverse.add(140,.9));
  std::cout<<"PASS HSE2 explicit hardware transport, HSE/HSI clock screen, gaps and rollover\n";
}

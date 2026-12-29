#pragma once
#include "tracking_slots.hpp"
#include "tracking_lifecycle.hpp"
#include <fstream>
#include <iomanip>
#include <vector>
#include <cstdint>
namespace deployment {
// The epoch stays initialized after the last feedback. During STOP the
// lifecycle owns ACK, coast and stationary deadlines, not the tracking slot.
inline bool processing_overdue(TrackingPhase phase,const TrackingSlots& slots,double now){
  return phase==TrackingPhase::Tracking && slots.active() && slots.expired(now);
}

// Single producer. Bounded RAM for high volume CSVs until the run exits.
// Raw serial and command records remain separate for interrupted runs.
class DeferredCsv : public std::ostream {
  struct Buffer : std::streambuf {
    std::vector<char> data;
    void allocate(size_t n){data.resize(n);setp(data.data(),data.data()+n);}
    std::streamsize used()const{return pptr()-pbase();}
  } buf;
  std::ofstream file;
  bool deferred=false, done=false;
public:
  DeferredCsv():std::ostream(nullptr){}
  DeferredCsv(const std::string& name,bool batch):DeferredCsv(){open(name,batch);}
  void open(const std::string& name,bool batch){
    file.open(name);
    if(!file)return;
    deferred=batch;
    if(batch){buf.allocate(4u<<20);rdbuf(&buf);}
    else rdbuf(file.rdbuf());
  }
  bool finish(){
    if(!file.is_open())return true;
    if(!done && deferred)file.write(buf.data.data(),buf.used());
    done=true;file.flush();
    return good() && file.good();
  }
};
struct PacketTime {
  uint32_t seq=0;
  double rx=0,parse=0,filter=0,decision=0,feedback=0,solve_start=0,solve_end=0,tx=0,deadline=0;
};
inline bool write_packet_times(const std::string& path,const std::vector<PacketTime>& rows){
  std::ofstream f(path);
  f<<std::setprecision(17)<<"seq,rx,parse,filter,decision,feedback,solve_start,solve_end,tx,deadline\n";
  for(const auto &t:rows)
    f<<t.seq<<','<<t.rx<<','<<t.parse<<','<<t.filter<<','<<t.decision<<','<<t.feedback
     <<','<<t.solve_start<<','<<t.solve_end<<','<<t.tx<<','<<t.deadline<<'\n';
  f.flush();return f.good();
}
}

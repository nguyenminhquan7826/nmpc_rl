"""Replay and RX-only PTY contract for optional velocity shadow diagnostics."""
import binascii
import csv
import io
import math
import os
import pty
import subprocess
import sys
import tempfile
import termios
import time
from pathlib import Path

EXE = sys.argv[1]
D = math.pi * .065 * (13/38) / (11*4*19)

def frame(seq, ms, total, speed=.0836):
    p = (f'TEL,2,{seq},{ms},{ms//10},{ms},{total},10,{speed},75,0,'
         f'{seq},{ms-2},0,0,0,0,FF,3,0,0,0,0,{ms-7},{ms-2},10,5,0')
    return (p + f',{binascii.crc_hqx(p.encode(),0xffff):04X}\r\n').encode()

def diagnostic(ms, values=None):
    values = [0]*13 if values is None else values
    p = ','.join(map(str, ['UARTDIAG',1,ms]+values))
    return (p + f',{binascii.crc_hqx(p.encode(),0xffff):04X}\r\n').encode()

def rows(s):
    return list(csv.DictReader(io.StringIO(s)))

def validate(rs):
    by = {int(r['packet_seq']):r for r in rs}
    assert len(rs) == 7, rs
    assert by[1]['shadow_v40'] == by[1]['shadow_v80'] == ''
    assert math.isclose(float(by[2]['shadow_v40']), 41*D/.04, abs_tol=1e-12)
    assert by[2]['shadow_v80'] == ''
    assert math.isclose(float(by[3]['shadow_v80']), 91*D/.08, abs_tol=1e-12)
    assert float(by[3]['shadow_raw_vx']) == .121
    assert by[3]['shadow_raw_at_or_above_bench_limit'] == '1'
    assert float(by[3]['shadow_v80']) < .12
    assert by[4]['shadow_v40'] == by[4]['shadow_v80'] == ''
    assert by[5]['shadow_v80'] == ''
    assert math.isclose(float(by[6]['shadow_v80']), 80*D/.08, abs_tol=1e-12)
    assert by[8]['shadow_reset'] == '1'
    assert by[8]['shadow_v40'] == by[8]['shadow_v80'] == ''
    assert all(r['accepted'] == '1' for r in rs)

def main():
    wire = (frame(1,1000,12713)+frame(2,1040,12754)+diagnostic(1050)+frame(3,1080,12804,.121)
            +b'TEL,2,bad,0000\r\n'+diagnostic(1100,[0]*12)+diagnostic(1101,[0]*12+[4294967296])+b'UARTDIAG,1,1102,0000\r\n'
            +frame(4,1120,12844)+frame(5,1160,12884)+frame(6,1200,12924)
            +frame(8,1280,13004))
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/'rx.log';p.write_bytes(wire)
        base=subprocess.run([EXE,'--input',str(p)],capture_output=True,text=True,check=True)
        diag=subprocess.run([EXE,'--input',str(p),'--velocity-shadow'],capture_output=True,text=True,check=True)
        old,new=rows(base.stdout),rows(diag.stdout)
        validate(new)
        assert [{k:v for k,v in r.items() if not k.startswith('shadow_')} for r in new] == old
        assert 'invalid_frames=4' in diag.stderr, diag.stderr
        assert 'uartdiag_valid=1' in diag.stderr, diag.stderr
        assert 'shadow_history_clears=5' in diag.stderr, diag.stderr
        master,slave=pty.openpty()
        proc=None
        try:
            proc=subprocess.Popen([EXE,'--device',os.ttyname(slave),'--duration','1.2',
                                   '--startup-discard-ms','0','--velocity-shadow'],
                                  stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
            deadline=time.monotonic()+2
            while termios.tcgetattr(slave)[3]&termios.ICANON:
                assert time.monotonic()<deadline
                time.sleep(.01)
            assert os.write(master,wire)==len(wire)
            out,err=proc.communicate(timeout=4)
            assert proc.returncode==0,(out,err)
            validate(rows(out))
            assert 'invalid_frames=4' in err and 'uartdiag_valid=1' in err, err
            assert 'shadow_history_clears=5' in err, err
            assert rows(out)==new
            os.set_blocking(master,False)
            try: sent=os.read(master,4096)
            except BlockingIOError: sent=b''
            assert sent==b'',sent
        finally:
            if proc is not None and proc.poll() is None:
                proc.kill();proc.wait()
            os.close(master);os.close(slave)
    print('velocity_shadow_rx_contract=PASS')

if __name__=='__main__':
    main()

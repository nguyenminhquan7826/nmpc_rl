"""Actual C++ HardwareSession and v20 recovered initial heads, virtual UART only.

No physical serial device argument, no --drive, no motor. Synthetic kinematic
feedback is a timing/integration fixture, not a model of PID or vehicle safety.
"""
import argparse
import binascii
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import pty
import subprocess
import sys
import time

from research_route_trial import read_fields

DEPLOY = Path(__file__).resolve().parents[1]
MODES = ('fixed', 'actor_adapt', 'critic_adapt', 'full_adapt')
CHECKPOINT_SHA = 'd1c942487bbbf1a36a5694093f821ea348acf3330d0892c1d46fec972dea2fa3'
METRES_PER_COUNT = 2*math.pi*.0325/(11*4*19*(38/13))
PERIOD = .040
MCU_PERIOD_MS = 40


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def wire(payload):
    return (payload + f',{binascii.crc_hqx(payload.encode(), 0xffff):04X}\r\n').encode()


def verify_inputs(inputs):
    model, settings, route = (inputs/n for n in
                               ('initial.model', 'hardware.settings', 'reference.csv'))
    manifest = json.loads((inputs/'manifest.json').read_text())
    export = json.loads((inputs/'initial.model.json').read_text())
    for key, path in [('native_model_sha256', model), ('settings_sha256', settings),
                      ('reference_sha256', route)]:
        if manifest[key] != digest(path):
            raise ValueError('Input hash mismatch: '+key)
    if (manifest['checkpoint_sha256'] != CHECKPOINT_SHA or
            export['checkpoint_sha256'] != CHECKPOINT_SHA or
            export['native_model_sha256'] != digest(model) or
            export['start'] != 'initial_heads' or export['horizon'] != 20 or
            export['design'] != 'full_horizon'):
        raise ValueError('Expected recovered v20 initial_heads/full_horizon20')
    c = read_fields(settings, 'NMPC_HARDWARE_V1')
    m = read_fields(model, 'AC_MODEL_V1')
    if (c['N'] != [10] or c['Ts'] != [.08] or c['state_lower'][0] != .05 or
            c['state_upper'][0] != .15 or c['max_speed'] != [.15] or
            c['solve_budget_ms'] != [60] or m['horizon'] != [20] or
            m['design'] != [0]):
        raise ValueError('Expected N10/Ts80ms/vx[.05,.15]/budget60/horizon20')
    with route.open() as f:
        rows = list(csv.DictReader(f))
    # Only a straight fixture, never use this mock as a route-performance test.
    if (len(rows)<2 or float(rows[-1]['s_m'])-float(rows[0]['s_m'])<1 or
            any(abs(float(row['kappa_1_per_m']))>1e-9 or
                abs(float(row['vx_ref_mps'])-.1)>1e-9 for row in rows)):
        raise ValueError('Use the 2 m straight reference at 0.1 m/s')
    return model, settings, route


def trial(binary, inputs, output, mode, steps, seed):
    model, settings, route = inputs
    master, slave = pty.openpty()
    os.set_blocking(master, False)
    proc = None
    start = time.monotonic()
    deadline = 8 + steps*.12
    stdout = output.parent/(mode+'.stdout.log')
    stderr = output.parent/(mode+'.stderr.log')
    commands = []
    seq = 0
    ms = 1000
    last = 0
    speed = 0.
    servo = 75
    armed = False
    yaw = 0.
    exact_ticks = 0.
    total = 0
    next_tel = None
    buf = b''
    try:
        with stdout.open('w') as out, stderr.open('w') as err:
            proc = subprocess.Popen([str(binary), '--model', str(model),
                '--settings', str(settings), '--reference', str(route),
                '--output', str(output), '--device', os.ttyname(slave),
                '--tracking-pty-test', '--tracking-pty-steps', str(steps),
                '--duration', str(deadline-2), '--mode', mode, '--seed', str(seed)],
                stdout=out, stderr=err)
            while proc.poll() is None:
                now = time.monotonic()
                if now-start>deadline:
                    raise RuntimeError('PTY host timeout')
                if next_tel is not None and now>=next_tel:
                    # Independent clock. Never fabricate catch-up samples after
                    # host stalls; a missed packet is visible in MCU timestamps.
                    skipped = int((now-next_tel)/PERIOD)
                    dt = (1+skipped)*PERIOD
                    ms += (1+skipped)*MCU_PERIOD_MS
                    next_tel += dt
                    seq += 1+skipped
                    offset = servo-75
                    delta = math.radians(max(-22.835397,min(22.835397,
                        .9666368131*offset-.0002282854502*offset**3)))
                    rate = speed*math.tan(delta)/.25
                    yaw += rate*dt
                    exact_ticks += speed*dt/METRES_PER_COUNT
                    total = round(exact_ticks)
                    sample_delta = round(speed*.010/METRES_PER_COUNT)
                    # Speed is ideal applied request; total count is integrated
                    # consistently; instantaneous count quantization is separate.
                    os.write(master, wire(f'TEL,2,{seq},{ms},{seq},{ms},{total},'
                        f'{sample_delta},{speed:.6f},{servo},0,{seq},{ms-2},'
                        f'0,0,{math.degrees(rate):.8f},{-math.degrees(yaw):.8f},34,3,'
                        f'0,0,0,0,{ms-7},{ms-2},10,5,0'))
                try:
                    buf += os.read(master,4096)
                except BlockingIOError:
                    pass
                while b'\n' in buf:
                    line,buf=buf.split(b'\n',1)
                    f=line.decode().strip().split(',')
                    if f[0]!='CTL':
                        continue
                    if (len(f)!=7 or f[1]!='1' or
                        int(f[-1],16)!=binascii.crc_hqx(','.join(f[:-1]).encode(),0xffff)):
                        raise RuntimeError('Invalid CTL')
                    req,act=int(f[2]),f[3]
                    req_speed=float(f[4])
                    req_servo=int(f[5])
                    commands.append((now-start,req,act,req_speed,req_servo))
                    if act=='STOP':
                        armed=False;speed=0.;servo=75
                        if next_tel is None:next_tel=now+.025
                    elif act=='ARM' and not armed and req_speed==0 and req_servo==75:
                        armed=True;last=req
                    elif act=='RUN' and armed and 0<=req_speed<=.15 and 45<=req_servo<=105:
                        speed=req_speed;servo=req_servo;last=req
                    else:
                        raise RuntimeError('Invalid mock command state/range')
                    os.write(master,wire(f'ACK,1,{req},{int(armed)},0,{ms+2},{last}'))
                time.sleep(.0005)
            rc=proc.wait()
    finally:
        if proc is not None and proc.poll() is None:
            proc.kill();proc.wait()
        os.close(master);os.close(slave)
        with (output.parent/(mode+'.commands.csv')).open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['host_s','seq','action','speed_mps','servo_deg'])
            w.writerows(commands)
    summary=dict(l.split('=',1) for l in (output/'summary.txt').read_text().splitlines())
    updates_a=int(summary['actor_updates'])
    updates_c=int(summary['critic_updates'])
    wants_a=mode in ('actor_adapt','full_adapt')
    wants_c=mode in ('critic_adapt','full_adapt')
    # A 48-transition fixture must reach at least one actual Actor update.
    # Faulted or incomplete runs remain failures, never auto-retried.
    passed=(rc==0 and summary['reason']=='completed' and
            int(summary['tracking_transitions'])==steps and
            int(summary['tracking_runs'])==steps and
            int(summary['tracking_missed_slots'])==0 and
            float(summary['tracking_max_compute_ms'])<60 and
            float(summary['tracking_phase_trim_max_ms'])<=3.00001 and
            summary['stop_ack']=='1' and summary['stationary_confirmed']=='1' and
            (updates_a>0 if wants_a else updates_a==0) and
            updates_c==(steps if wants_c else 0) and
            [x[2] for x in commands[:2]]==['STOP','ARM'] and
            commands[-1][2]=='STOP' and sum(x[2]=='ARM' for x in commands)==1)
    return {'mode':mode,'exit_code':rc,'pass':int(passed),**summary}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--steps',type=int,default=48)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--binary',type=Path,default=DEPLOY/'build/hardware_runner')
    a=p.parse_args()
    if not 48<=a.steps<=100 or not 0<=a.seed<=2147483647:
        p.error('Use 48..100 steps and a valid seed')
    if a.output.exists() or not a.binary.is_file():
        p.error('Use new output directory and build hardware_runner first')
    inputs=verify_inputs(a.inputs.resolve())
    a.output.mkdir(parents=True)
    (a.output/'manifest.json').write_text(json.dumps({
        'scope':'PTY only; synthetic kinematic feedback, not physical motor or PID',
        'checkpoint_sha256':CHECKPOINT_SHA,'seed':a.seed,'steps':a.steps,
        'input_hashes':{p.name:digest(p) for p in inputs},
        'binary_sha256':digest(a.binary)},indent=2)+'\n')
    results=[]
    for mode in MODES:
        print('PTY timing:',mode,flush=True)
        try:
            row=trial(a.binary.resolve(),inputs,a.output/mode,mode,a.steps,a.seed)
        except Exception as e:
            row={'mode':mode,'exit_code':2,'pass':0,'reason':str(e)}
        results.append(row)
        print(row,flush=True)
        keys=list(dict.fromkeys(k for row in results for k in row))
        with (a.output/'summary.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(results)
    return 0 if all(r['pass'] for r in results) else 2


if __name__=='__main__':
    sys.exit(main())

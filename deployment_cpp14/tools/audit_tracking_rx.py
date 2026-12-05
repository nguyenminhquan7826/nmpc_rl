"""Read-only Stage 11 UART and 80 ms sample-pair audit.

Classifies valid auxiliary UARTDIAG/ACK independently of TEL parsing.
Preserves malformed frames and trailing fragment counts. Does not modify
a log, transmit commands, calibrate clocks or prove closed-loop timing.
"""
import argparse
import binascii
import csv
import json
import math
import statistics
from pathlib import Path

from audit_sensor_pipeline import raw_frames, audit

MOD = 2**32


def classify(raw):
    counts = dict(complete_tel_candidates=0, uartdiag_valid=0, ack_valid=0,
                  unknown_valid_crc=0, malformed_complete=0,
                  incomplete_trailing=0)
    diagnostics = []
    for line in raw.splitlines(keepends=True):
        if not line.endswith(b'\n'):
            counts['incomplete_trailing'] += 1
            continue
        try:
            if len(line)>514:
                raise ValueError('too long')
            payload, crc = line.rstrip(b'\r\n').rsplit(b',', 1)
            if len(crc)!=4 or any(c not in b'0123456789abcdefABCDEF' for c in crc):
                raise ValueError('CRC syntax')
            if binascii.crc_hqx(payload, 65535)!=int(crc,16):
                raise ValueError('CRC mismatch')
            f=payload.decode('ascii').split(',')
            if f[0]=='TEL':
                counts['complete_tel_candidates']+=1
            elif f[:2]==['UARTDIAG','1'] and len(f)==16:
                if any(not v.isdecimal() or not 0<=int(v)<MOD for v in f[2:]):
                    raise ValueError('diagnostic fields')
                counts['uartdiag_valid']+=1
                diagnostics.append([int(v) for v in f[2:]])
            elif f[:2]==['ACK','1'] and len(f)==7:
                if (any(not v.isdecimal() or not 0<=int(v)<MOD for v in f[2:]) or
                        int(f[3]) not in (0,1) or not 0<=int(f[4])<=6):
                    raise ValueError('ACK fields')
                counts['ack_valid']+=1
            else:
                counts['unknown_valid_crc']+=1
        except (ValueError, UnicodeError):
            counts['malformed_complete']+=1
    return counts, diagnostics


def stats(values):
    if not values:
        return None
    ordered=sorted(values)
    return dict(n=len(values), min=ordered[0], mean=statistics.mean(ordered),
                p95=ordered[math.ceil(.95*len(ordered))-1], max=ordered[-1])


def delta(a,b):
    return (int(b)-int(a))%MOD


def inspect(log, state, gyro_sign):
    counts, diag=classify(log.read_bytes())
    frames, legacy_bad=raw_frames(log)
    with state.open() as f:
        rows=list(csv.DictReader(f))
    mapping=audit(frames,rows,gyro_sign)
    counts['tel_valid']=len(frames)
    counts['tel_invalid']=counts['complete_tel_candidates']-len(frames)
    counts['legacy_invalid_frames']=legacy_bad
    out={'frames':counts,'mapping':mapping}
    required=('host_rx_monotonic_ns','host_rx_batch_id','accepted','tel_version',
              'enc_ms','imu_ms','tx_ms','packet_seq','enc_seq','imu_seq',
              'flags','imu_system_status','imu_system_error','speed_reported_mps',
              'pwm_command','servo_command_deg','gyro_z_raw_dps')
    if len(rows)<3 or any(k not in rows[0] for k in required):
        raise ValueError('Need diagnostic CSV with host timestamps and at least 3 rows')
    if any(row['tel_version']!='2' for row in rows):
        raise ValueError('Stage 11 requires TEL2')
    def intervals(key, lag=1):
        return [delta(a[key],b[key]) for a,b in zip(rows,rows[lag:])]
    enc=intervals('enc_ms')
    imu=intervals('imu_ms')
    tx=intervals('tx_ms')
    seq=intervals('packet_seq')
    enc2=intervals('enc_ms',2)
    imu2=intervals('imu_ms',2)
    host=[(int(b['host_rx_monotonic_ns'])-int(a['host_rx_monotonic_ns']))/1e6
          for a,b in zip(rows,rows[1:])]
    host2=[(int(b['host_rx_monotonic_ns'])-int(a['host_rx_monotonic_ns']))/1e6
           for a,b in zip(rows,rows[2:])]
    elapsed=sum(host)/1000
    healthy=sum((int(x['flags'])&3)==3 and x['imu_system_status']=='5' and
                x['imu_system_error']=='0' for x in rows)
    stationary=sum(abs(float(x['speed_reported_mps']))<=.01 and
                   abs(math.radians(float(x['gyro_z_raw_dps'])))<=.1 and
                   x['pwm_command']=='0' and x['servo_command_deg']=='75'
                   for x in rows)
    pair_ok=sum(65<=e<=95 and 65<=i<=95 for e,i in zip(enc2,imu2))
    same_batch=sum(a['host_rx_batch_id']==b['host_rx_batch_id']
                   for a,b in zip(rows,rows[1:]))
    out['timing']={'host_elapsed_s':elapsed,
        'observed_tel_hz':(len(rows)-1)/elapsed if elapsed>0 else None,
        'host_gap_ms':stats(host),'mcu_tx_gap_ms':stats(tx),
        'encoder_gap_ms':stats(enc),'imu_gap_ms':stats(imu),
        'two_packet_encoder_ms':stats(enc2),'two_packet_imu_ms':stats(imu2),
        'two_packet_host_ms':stats(host2),
        'pair_candidates':len(enc2),'pair_65_95ms_both':pair_ok,
        'packet_sequence_nonunit_gaps':sum(v!=1 for v in seq),
        'same_host_read_batch_adjacent_pairs':same_batch,
        'apparent_mcu_ms_per_host_ms':sum(tx)/(elapsed*1000) if elapsed>0 else None}
    out['health']={'rows':len(rows),'accepted':sum(x['accepted']=='1' for x in rows),
                   'healthy':healthy,'stationary_reported':stationary,
                   'peak_abs_speed_mps':max(abs(float(x['speed_reported_mps'])) for x in rows)}
    if diag:
        # Firmware UARTDIAG payload: ms, 13 uint32 diagnostics.
        names=('ms','rx_bytes','rx_lines','rx_errors','last_error','rearm_fail',
               'recoveries','rx_overflow','rx_ready','command_parse','ack_queued',
               'ack_tx','tx_drop','stop_generation')
        out['uartdiag_first']=dict(zip(names,diag[0]))
        out['uartdiag_last']=dict(zip(names,diag[-1]))
        out['uartdiag_counter_delta']={names[i]:delta(diag[0][i],diag[-1][i])
            for i in (3,5,6,7,9,10,11,12,13)}
    # Conservative stationary capture criteria; not a real-drive release.
    checks={'mapping':mapping['mapping_and_pose_passed'],
            'frame_accounting':counts['tel_invalid']==0 and
                counts['malformed_complete']==0 and counts['unknown_valid_crc']==0 and
                counts['ack_valid']==0 and counts['incomplete_trailing']<=1 and
                legacy_bad==counts['uartdiag_valid']+counts['incomplete_trailing'],
            'health':healthy==len(rows) and out['health']['accepted']==len(rows),
            'stationary_report':stationary==len(rows),
            'sequence':all(v==1 for v in seq),
            'sample_pairs':pair_ok==len(enc2),
            'host_liveness':elapsed>0 and min(host)>=0 and max(host)<120}
    out['checks']=checks
    out['passed_stationary_capture']=all(checks.values())
    out['scope']='RX-only stationary capture; sample pairs are candidates, not ACK-gated transitions or physical safety proof'
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('log',type=Path)
    p.add_argument('csv',type=Path)
    p.add_argument('--gyro-sign',type=int,choices=(-1,1),default=-1,
                   help='Match original telemetry_rx option; default capture uses -1')
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():
        p.error('Use a new output file')
    result=inspect(a.log,a.csv,a.gyro_sign)
    report=json.dumps(result,indent=2,allow_nan=False)
    with a.output.open('x') as f:
        f.write(report+'\n')
    print(report)
    return 0 if result['passed_stationary_capture'] else 2


if __name__=='__main__':
    raise SystemExit(main())

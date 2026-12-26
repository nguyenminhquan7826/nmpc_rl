"""Independent straight-line calibration. Input is a CSV with measured distances and cumulative encoder counts."""
import csv, math, statistics, sys
tick_mm = math.pi * 65 * 13 / (38 * 836)
ratios = []
with open(sys.argv[1],encoding='utf-8-sig') as f:
    for i,row in enumerate(csv.DictReader(f),1):
        length = float(row['measured_mm'])
        ticks = abs((int(row['end_ticks']) - int(row['start_ticks']) + 2**31) % 2**32 - 2**31)
        if not ticks or not math.isfinite(length) or length <= 0:
            raise ValueError(f'Invalid trial {i}')
        ratios.append(length / (ticks * tick_mm))
        print(f'{i}: encoder {ticks*tick_mm:.1f} mm, measured {length:.1f} mm, scale {ratios[-1]:.6f}')
if len(ratios)<2:
    sys.exit('At least two independent runs needed to report dispersion')
print(f'n={len(ratios)}, median={statistics.median(ratios):.6f}, sample SD={statistics.stdev(ratios):.6f}')

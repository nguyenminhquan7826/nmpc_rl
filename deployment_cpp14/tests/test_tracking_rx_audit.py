import binascii
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from audit_tracking_rx import classify, stats

def wire(s):
    b=s.encode()
    return b+b','+format(binascii.crc_hqx(b,65535),'04X').encode()+b'\r\n'

class Tests(unittest.TestCase):
    def test_diagnostic_and_corrupt(self):
        diag=wire('UARTDIAG,1,'+','.join(str(i) for i in range(14)))
        ack=wire('ACK,1,1,0,0,123,0')
        counts, rows=classify(diag+ack+wire('TEL,2,1')+
                             wire('OTHER,1,2')+b'TEL,2,1,0000\n'+b'TEL,2')
        self.assertEqual(counts,dict(complete_tel_candidates=1,uartdiag_valid=1,
            ack_valid=1,unknown_valid_crc=1,malformed_complete=1,incomplete_trailing=1))
        self.assertEqual(rows,[list(range(14))])
    def test_malformed_diag(self):
        counts,_=classify(wire('UARTDIAG,1,1')+
            wire('UARTDIAG,1,'+','.join(['4294967296']*14)))
        self.assertEqual(counts['unknown_valid_crc'],1)
        self.assertEqual(counts['malformed_complete'],1)
    def test_stats(self):
        self.assertEqual(stats([40,39,41])['p95'],41)

if __name__=='__main__':unittest.main()

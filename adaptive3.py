"""3-round adaptive GhostPrint scoring.  python adaptive3.py [evaluate|report]"""
import sys

from dfp import adaptive3
from dfp.published import PubConfig
from dfp.rwdefense import RWConfig

rcfg, pv3 = RWConfig("configs/defense_rw_v1.yaml"), PubConfig("configs/published_v3.yaml")
if (sys.argv[1:] or ["evaluate"])[0] == "evaluate":
    adaptive3.evaluate(rcfg, pv3)
adaptive3.report(rcfg, pv3)

"""Multi-session verdicts (see dfp/aggregate.py).  python aggregate.py [run|report]"""
import sys

from dfp import aggregate
from dfp.published import PubConfig
from dfp.rwdefense import RWConfig, _items

rcfg, pv2 = RWConfig("configs/defense_rw_v1.yaml"), PubConfig("configs/published_v2.yaml")
if (sys.argv[1:] or ["run"])[0] == "run":
    aggregate.run(rcfg, pv2, _items(rcfg, pv2))
aggregate.report(rcfg, pv2)

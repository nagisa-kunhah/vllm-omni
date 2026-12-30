#!/bin/bash
set -eu
cd /workspace
mkdir -p data extra
python3 get.py
python3 thinker.py
python3 micro.py
python3 profile_ops.py
python3 bench.py base
python3 bench.py direct
python3 extra.py direct
python3 extra.py base
python3 audit.py base
python3 audit.py direct
python3 verify.py
python3 pairs.py
python3 review_audit.py
python3 summarize.py
python3 ops.py

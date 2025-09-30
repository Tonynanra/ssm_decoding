#!/bin/bash
set -e
pip install setuptools wheel packaging
pip install -r requirements.txt
pip install git+https://github.com/draeloslab/MambaLRP.git --no-build-isolation
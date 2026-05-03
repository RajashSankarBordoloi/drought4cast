#!/bin/bash
source /home/rajashb/miniconda3/etc/profile.d/conda.sh
conda activate mamba
cd /home/rajashb/drought4cast/droughtmamba2.0
export MKL_THREADING_LAYER=GNU
python models/v2_drought_net.py 

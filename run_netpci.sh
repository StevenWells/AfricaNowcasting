#!/bin/bash
date
source /etc/profile.d/conda.sh
conda activate py311_netncc

python /home/stewells/AfricaNowcasting/rt_code/NetPCI_predict_CI_rt.py --mode realtime --var pred



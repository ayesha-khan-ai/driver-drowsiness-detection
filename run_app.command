#!/bin/bash
cd "$(dirname "$0")"
source /opt/anaconda3/etc/profile.d/conda.sh
conda activate ai_projects
python drowsiness_detector.py

#!/usr/bin/env bash
cd /home/jude/emg-finger-control/python || exit 1
echo "=============================================================="
echo "  LIVE FINGER DETECTION"
echo "=============================================================="
echo " Keep the electrodes on. Flex ONE finger and hold ~1 s;"
echo " the biggest bar / CURRENT FINGER should change."
echo " Relax fully to get back to 'rest'.  Ctrl+C to stop."
echo "=============================================================="
sleep 2
python3 infer.py --model ../models/finger_rf2.joblib
exec bash

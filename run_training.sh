#!/usr/bin/env bash
cd /home/jude/emg-finger-control/python || exit 1
clear
echo "=============================================================="
echo "  EMG FINGER-CONTROL  -  GUIDED RECORDING (attempt 2)"
echo "=============================================================="
echo " PLACEMENT (important for separating fingers):"
echo "   - Put A0P, A1P, A2P around your upper/mid forearm,"
echo "     SPREAD ~1/3 apart around the front/side (like a bracelet),"
echo "     over the fleshy muscle bulk just below the elbow."
echo "   - REF on the bony point of your elbow."
echo "   - Keep the board off your skin."
echo
echo " WHEN RECORDING a finger: press its tip FIRMLY down and"
echo " CURL IT HARD, and HOLD for the whole 3 s."
echo " Keep the other fingers STILL. On 'relax' parts, FULLY relax."
echo " If it warns 'weak signal', press harder next rep."
echo
echo " Press ENTER to begin.  (~4 min, 6 rounds)"
echo "=============================================================="
echo
python3 acquire.py --out ../data/raw_session2.csv --reps 6 --seconds 3 --rest 2
rc=$?
echo
echo "=============================================================="
if [ $rc -eq 0 ]; then
  echo " SESSION FINISHED - data saved to data/raw_session2.csv"
  echo " Go back to opencode and type: done"
else
  echo " Session ended (rc=$rc)."
fi
echo "=============================================================="
exec bash

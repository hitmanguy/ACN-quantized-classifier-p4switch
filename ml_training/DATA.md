# Data sources for Task 1
- Original CIC-IDS2017: pcaps + TrafficLabelling CSVs from the Canadian Institute for Cybersecurity page.
  Used for the main results (extract.py + label.py).
- Fixed release (WTMC 2021; Engelen, Rimmer, Joosen): one CSV per day (Monday-Friday-WorkingHours.csv), regenerated
  with a repaired CICFlowMeter, and corrected labels. Source page given by the team:
  https://intrusion-detection.distrinet-research.be/WTMC2021/extended_doc.html
  Used for the replication (label_fixed.py). Packets still come from the ORIGINAL pcaps.
  The fixed CSV clock is UTC+2; label_fixed.py estimates the offset itself.
- Neither set is stored in the repo (about 1.1 GB for the fixed CSVs alone).

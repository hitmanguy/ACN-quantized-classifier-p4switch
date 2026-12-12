import pandas as pd
f = pd.read_csv("shared/data/TrafficLabelling/Wednesday-workingHours.pcap_ISCX.csv", encoding="latin-1")
f.columns = f.columns.str.strip()
print(f.columns.tolist()[:10]); print(f["Label"].value_counts())
print(f[["Flow ID", "Source IP", "Destination IP", "Timestamp"]].head())
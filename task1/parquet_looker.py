import pandas as pd
df = pd.read_parquet("task1/output/wed_test.parquet")
print(df.dtypes); print(df.head()); print(df.proto.value_counts())
print(df[["sport","dport","tcp_flags","tcp_win", "pkt_len"]].describe())
print(df[df["proto"] == 1].head())
print((df["pkt_len"] == 0).any())
print((df.pkt_len > 1500).mean())
print(df.pkt_len.quantile([.5, .9, .99, .999]))
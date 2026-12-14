"""Print our results next to the paper's values (read approximately from its figures).

Usage:  python compare.py
"""
import json

results = json.load(open("results/results.json"))
paper = json.load(open("results/paper_values.json"))

for name, points in paper.items():
    key = "nmse" if name.startswith("fig4") else "ber"
    print(name)
    for snr, p in points.items():
        r = results[name]
        ours = r[key][r["snr"].index(int(snr))]
        print(f"   {snr:>2} dB   paper {p:8.2g}   ours {ours:8.2g}   ours/paper {ours / p:5.2f}")

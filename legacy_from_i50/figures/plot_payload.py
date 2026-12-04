#!/usr/bin/env python3
"""Reproduces Figure 7: Readout payload comparison."""
import matplotlib.pyplot as plt

labels = ['46 centroids\n(median recovered)', '64 centroids\n(nominal grid)', 'Full frame\n(256×256×8 bit)']
values = [736, 1024, 524288]
subtitles = ['736 (712× less)', '1,024 (512× less)', '524,288']
colors = ['#f39c12', '#e67e22', '#2980b9']

fig, ax = plt.subplots(figsize=(7, 3.2))
bars = ax.barh(labels, values, color=colors, height=0.55)
ax.set_xscale('log')
ax.set_xlim(1e2, 2e6)
ax.set_xlabel('Per-frame readout payload (bits, log scale)', fontsize=10)

for bar, sub in zip(bars, subtitles):
    ax.text(bar.get_width() * 1.25, bar.get_y() + bar.get_height()/2,
            sub, va='center', ha='left', fontsize=9, fontweight='bold')

ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig('figures/fig7_payload.pdf', bbox_inches='tight')
print("Saved figures/fig7_payload.pdf (matches Figure 7 in report)")

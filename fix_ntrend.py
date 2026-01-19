#!/usr/bin/env python3
"""Fix corrupted N-TREND CSV file by removing outer quotes."""

# Read the current (corrupted) file and extract the actual CSV data
rows = []
with open('Tree_ring_data/N-TREND2015_EUR.csv', 'r') as f:
    for line in f:
        # Remove the outer quotes and newline
        line = line.strip()
        if line.startswith('"') and line.endswith('"'):
            line = line[1:-1]
        rows.append(line)

# Now write it back properly
with open('Tree_ring_data/N-TREND2015_EUR.csv', 'w', newline='') as f:
    for row in rows:
        f.write(row + '\n')

print(f"✓ N-TREND2015_EUR.csv reformatted correctly")
print(f"Total lines: {len(rows)}")
print("\nFirst 5 lines:")
for i, row in enumerate(rows[:5]):
    print(f"  {i+1}: {row[:80]}")

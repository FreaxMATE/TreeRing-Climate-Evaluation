#!/usr/bin/env python3
"""
Convert tree ring data CSV files to comma-separated format.
This script converts N-TREND2015_EUR.csv from tab-separated to comma-separated
and ensures sup1_recon_wang2022.csv is properly formatted as comma-separated.
"""

import csv
import os

def convert_tab_to_comma_csv(input_file, output_file):
    """Convert a tab-separated CSV file to comma-separated format."""
    try:
        # Read tab-separated file
        rows = []
        with open(input_file, 'r', encoding='utf-8') as f:
            reader = csv.reader(f, delimiter='\t')
            rows = list(reader)
        
        # Write as comma-separated
        with open(output_file, 'w', encoding='utf-8', newline='') as f:
            writer = csv.writer(f, delimiter=',')
            writer.writerows(rows)
        
        print(f"✓ {os.path.basename(input_file)} converted to comma-separated")
        print(f"  Rows: {len(rows)}, Columns: {len(rows[0]) if rows else 0}")
        return True
    except Exception as e:
        print(f"✗ Error converting {input_file}: {e}")
        return False

def ensure_comma_csv(input_file, output_file):
    """Convert a tab-separated CSV file to comma-separated format."""
    try:
        # Read as tab-separated
        rows = []
        with open(input_file, 'r', encoding='utf-8') as f:
            reader = csv.reader(f, delimiter='\t')
            rows = list(reader)
        
        # Write as comma-separated
        with open(output_file, 'w', encoding='utf-8', newline='') as f:
            writer = csv.writer(f, delimiter=',')
            writer.writerows(rows)
        
        print(f"✓ {os.path.basename(input_file)} converted to comma-separated")
        print(f"  Rows: {len(rows)}, Columns: {len(rows[0]) if rows else 0}")
        return True
    except Exception as e:
        print(f"✗ Error processing {input_file}: {e}")
        return False

def main():
    """Main function to convert CSV files."""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    tree_ring_dir = os.path.join(base_dir, 'Tree_ring_data')
    
    print("=" * 60)
    print("CSV Format Conversion Script")
    print("=" * 60)
    
    # Convert N-TREND2015_EUR.csv (tab-separated → comma-separated)
    ntrend_input = os.path.join(tree_ring_dir, 'N-TREND2015_EUR.csv')
    ntrend_output = os.path.join(tree_ring_dir, 'N-TREND2015_EUR.csv')
    
    if os.path.exists(ntrend_input):
        print("\nProcessing N-TREND2015_EUR.csv...")
        convert_tab_to_comma_csv(ntrend_input, ntrend_output)
    else:
        print(f"\n✗ File not found: {ntrend_input}")
    
    # Ensure sup1_recon_wang2022.csv is comma-separated
    wang_input = os.path.join(tree_ring_dir, 'sup1_recon_wang2022.csv')
    wang_output = os.path.join(tree_ring_dir, 'sup1_recon_wang2022.csv')
    
    if os.path.exists(wang_input):
        print("\nProcessing sup1_recon_wang2022.csv...")
        ensure_comma_csv(wang_input, wang_output)
    else:
        print(f"\n✗ File not found: {wang_input}")
    
    print("\n" + "=" * 60)
    print("Conversion complete!")
    print("=" * 60)

if __name__ == "__main__":
    main()

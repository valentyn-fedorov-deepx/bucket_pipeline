import json
import sys

try:
    with open('pipeline_bucket_step_by_step.ipynb', 'r', encoding='utf-8', errors='ignore') as f:
        nb = json.load(f)
    
    cells = nb.get('cells', [])
    
    for i, cell in enumerate(cells):
        cell_type = cell.get('cell_type', 'unknown')
        source = cell.get('source', [])
        
        if isinstance(source, list):
            source = ''.join(source)
        
        print(f"\n{'='*80}")
        print(f"CELL {i}: {cell_type.upper()}")
        print(f"{'='*80}")
        print(source[:1000] if len(source) > 1000 else source)
        if len(source) > 1000:
            print(f"... [{len(source)-1000} more characters]")

except Exception as e:
    print(f"Error: {e}", file=sys.stderr)
    sys.exit(1)

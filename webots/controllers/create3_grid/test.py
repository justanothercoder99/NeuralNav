import sys
from pathlib import Path

FILE_ROOT = Path(__file__).resolve()
PROJECT_ROOT = FILE_ROOT.parents[3]
print(FILE_ROOT)
print(FILE_ROOT.parents)

for i, parent in enumerate(FILE_ROOT.parents):
    print(f"Parent {i}: {parent}")
    
print(PROJECT_ROOT)
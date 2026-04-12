#!/usr/bin/env python3
"""
Ingest Dr Manhattan plans into FastRAG for searchability.
Run after new plans are written.
"""

import requests
from pathlib import Path

base_url = "http://localhost:8000/api/v1"
plans_dir = Path(os.path.expanduser("~/.openclaw/workspace/plans"))

for plan_file in plans_dir.glob("*.md"):
    if plan_file.name == "README.md":
        continue
    
    with open(plan_file) as f:
        content = f.read()
    
    payload = {
        "text": content,
        "metadata": {"source": plan_file.name, "type": "feature_plan", "author": "dr_manhattan"},
        "collection": "heather_memory"
    }
    
    r = requests.post(f"{base_url}/documents/ingest", json=payload, timeout=120)
    if r.status_code == 200:
        print(f"✅ Ingested {plan_file.name}")
    else:
        print(f"❌ Failed: {plan_file.name}")

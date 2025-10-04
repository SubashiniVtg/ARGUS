# src/provenance.py
# Simple provenance check: looks for sidecar JSON signature or in-file metadata.
import os, json
from pathlib import Path
def check_sidecar_signature(file_path):
    p = Path(file_path)
    side = p.with_suffix(p.suffix + '.sig.json')
    if not side.exists():
        return {'verified': False, 'method':'none'}
    try:
        obj = json.load(open(side))
        # expected structure: {'issuer':..., 'timestamp':..., 'signature':..., 'hash':...}
        # For demo we accept if fields present
        ok = all(k in obj for k in ['issuer','signature','hash'])
        return {'verified': bool(ok), 'meta': obj}
    except Exception:
        return {'verified': False, 'method':'invalid_sidecar'}

def check_blockchain_stub(file_path):
    # Hook: here you would query a blockchain indexer for a content hash certificate.
    # For demo we return not verified.
    return {'on_chain': False, 'chain': None}

from __future__ import annotations
import argparse
from pathlib import Path
import torch

def main():
    p = argparse.ArgumentParser(description="Inspect a trusted SHuBERT checkpoint structure.")
    p.add_argument("--path", required=True); args = p.parse_args(); path = Path(args.path)
    if not path.is_file(): raise FileNotFoundError(path)
    try: obj = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError: obj = torch.load(path, map_location="cpu")
    print("checkpoint type:", type(obj).__name__)
    if isinstance(obj, dict):
        print("top-level keys:", sorted(obj.keys())); state = obj.get("model", obj.get("state_dict", obj))
        if isinstance(state, dict):
            keys = list(state.keys()); print("state key count:", len(keys)); print("first keys:", keys[:30])
            print("has Fairseq resume metadata:", any(k in obj for k in ("optimizer_history", "extra_state", "last_optimizer_state")))
    else: print("Not a dictionary checkpoint")
if __name__ == "__main__": main()

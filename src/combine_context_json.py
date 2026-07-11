import argparse
import json
from pathlib import Path


def load_payload(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description="Concatenate image-level context JSON feature vectors.")
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    payloads = [load_payload(path) for path in args.inputs]
    contexts = [payload.get("context", payload) for payload in payloads]
    all_names = sorted(set().union(*(context.keys() for context in contexts)))
    context = {}
    missing = {}
    feature_names = []
    for idx, payload in enumerate(payloads):
        names = payload.get("feature_names")
        if not names:
            first = next(iter(payload.get("context", payload).values()))
            names = [f"input{idx}_feature_{j:02d}" for j in range(len(first))]
        feature_names.extend([f"input{idx}_{name}" for name in names])
    dims = []
    for context_lookup in contexts:
        first = next(iter(context_lookup.values())) if context_lookup else []
        dims.append(len(first))
    for name in all_names:
        row = []
        for idx, context_lookup in enumerate(contexts):
            values = context_lookup.get(name)
            if values is None:
                values = [0.0] * dims[idx]
                missing[str(idx)] = missing.get(str(idx), 0) + 1
            row.extend(values)
        context[name] = row

    payload = {
        "inputs": [str(Path(path).resolve()) for path in args.inputs],
        "feature_names": feature_names,
        "input_dims": dims,
        "missing": missing,
        "context": context,
    }
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({
        "images": len(context),
        "input_dims": dims,
        "output_dim": sum(dims),
        "missing": missing,
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()

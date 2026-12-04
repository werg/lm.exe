"""Cross-execute the identical upstream guest with two genuine, isolated interpreter packages."""
import json
from native import ENGINE, OUT, HERE, PIN, digest, dump, execute, save


def main():
    release = OUT / "release"
    report = json.loads((release / "observed.json").read_bytes())
    records = {p.stem:json.loads(p.read_bytes()) for p in (OUT / "native").glob("*.json")}
    ids = {key.split("/")[-1]:r["split"] for key,r in report["accepted"].items()}
    controls = []
    for ident, split in sorted(ids.items()):
        source = records[ident]
        row = next(r for r in map(json.loads,(release / (split+"-write.jsonl")).open()) if r["id"].endswith("/"+ident))
        private = {c["id"].split("/")[-1] for c in row["verifier"]["private_cases"]}
        queries = []
        for c in source["result"]["cases"]:
            req = {"language":source["language"]["name"], "cases":[{k:c[k] for k in ("program","stdin","adapters")}]}
            if digest(dump(req))[:12] in private:
                queries.append(c)
        candidates = sorted((i for i in ids if i!=ident and ids[i]==split),
                            key=lambda i:(i not in ("brainfuck","bit-bounce","realm","double-helix","functasy"),i))
        cache = OUT/"controls"/(digest(dump([PIN,source,candidates,queries,(HERE/"controls.py").read_text()]))+".json")
        if cache.exists():
            controls.extend(json.loads(cache.read_bytes()))
            continue
        found = []
        for other in candidates[:4]:
            compare = records[other]
            try:
                a = execute(compare["language"], ENGINE/"src/langs"/other, queries[:3])
                b = execute(compare["language"], ENGINE/"src/langs"/other, queries[:3][::-1])[::-1]
            except (ValueError,OSError): continue
            for c, first, second in zip(queries, a, b):
                if "stdout" in first and first==second and first["stdout"]!=c["expected"]:
                    found.append({"source_language":ident,"substitute":other,"guest":c["path"],"input":c["stdin"],"split":split,
                                  "source_sha256":digest(c["program"].encode()),"expected_base64":c["expected"],
                                  "observed_substitute_base64":first["stdout"], "source_package":source["result"]["package_sha256"],
                                  "substitute_package":compare["result"]["package_sha256"]})
                    break
            if found: break
        if found: save(cache,dump(found))
        controls.extend(found)
    save(release/"substitutions.json",dump(controls))
    print(len(controls), "authentic output-changing interpreter substitutions")


if __name__=="__main__":
    main()

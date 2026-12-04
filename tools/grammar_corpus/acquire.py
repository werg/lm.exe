"""Fetch immutable upstream language grammars and notices from two pinned editor registries."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
import time
import tomllib
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"tools/transform_curriculum"))
from build import atomic, checkout

REGISTRIES = {
    "helix":{"repo":"helix-editor/helix","commit":"ffcec2edeb996a0169ca50e5d3e707cf1a1fb4b4"},
    "tree-registry":{"repo":"nvim-treesitter/nvim-treesitter","commit":"cf12346a3414fa1b06af75c79faebe7f76df080a"},
}


def index(cache):
    def read(name, path):
        pin = REGISTRIES[name]
        git = checkout(cache,name,pin)
        return subprocess.check_output([*git,"show",pin["commit"]+":"+path]).decode()
    helix = tomllib.loads(read("helix","languages.toml"))
    for entry in helix["grammar"]:
        source = entry["source"]
        yield entry["name"],source["git"],source["rev"],source.get("subpath",""),"helix"
    lua = read("tree-registry","lua/nvim-treesitter/parsers.lua")
    locks = json.loads(read("tree-registry","lockfile.json"))
    for match in re.finditer(r'^list(?:\.(\w+)|\["([^"]+)"\]) = \{(.*?)^\}',lua,re.M|re.S):
        name = match[1] or match[2]
        url = re.search(r'\burl\s*=\s*"([^"]+)"',match[3])
        location = re.search(r'\blocation\s*=\s*"([^"]+)"',match[3])
        if url and name in locks:
            yield name,url[1],locks[name]["revision"],location[1] if location else "","tree-registry"


def fetch(repo, commit, location, name):
    path = "/".join(filter(None,[location,name]))
    if repo.startswith("codeberg.org/"):
        url = f"https://{repo}/raw/commit/{commit}/{quote(path)}"
    elif repo.startswith("gitlab.com/"):
        url = f"https://{repo}/-/raw/{commit}/{quote(path)}"
    elif repo.startswith("git.sr.ht/"):
        url = f"https://{repo}/blob/{commit}/{quote(path)}"
    else:
        url = f"https://raw.githubusercontent.com/{repo}/{commit}/{quote(path)}"
    for attempt in range(3):
        try:
            with urlopen(Request(url, headers={"User-Agent":"lm-exe-language-grammar-collector"}),timeout=15) as result:
                data = result.read(12*1024*1024+1)
                if len(data)>12*1024*1024:
                    raise ValueError(f"{path} exceeds 12 MiB")
                return data
        except HTTPError as error:
            if error.code == 404:
                return None
            if error.code not in (429,500,502,503,504) or attempt==2:
                raise
        except (URLError,TimeoutError):
            if attempt==2:
                raise
        time.sleep(2**attempt)


def acquire(out, item):
    repo, location = item["repo"],item["subpath"]
    cache = out/"receipts"/(hashlib.sha256(json.dumps(item,sort_keys=True).encode()).hexdigest()+".json")
    if cache.exists():
        saved = json.loads(cache.read_text())
        if all((out/"blobs"/v).is_file() and hashlib.sha256((out/"blobs"/v).read_bytes()).hexdigest()==v
               for v in saved["blobs"].values()):
            return saved
    def put(data):
        digest = hashlib.sha256(data).hexdigest()
        path = out/"blobs"/digest
        if not path.exists():
            import tempfile
            with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as tmp:
                tmp.write(data)
            Path(tmp.name).replace(path)
        return digest
    for commit in item["pins"]:
        raw = fetch(repo,commit,location,"src/grammar.json")
        if raw:
            grammar = json.loads(raw)
            rules = grammar.get("rules")
            if not isinstance(rules,dict) or not rules or not isinstance(grammar.get("name"),str):
                raise ValueError("invalid tree-sitter grammar")
            grammar_name, rule_count = grammar["name"], len(rules)
            blobs = {"src/grammar.json":put(raw)}
        else:
            # Some maintainers publish their DSL source and generated node types
            # while leaving generated grammar.json out of git. Record this as a
            # separate evidence class. Never execute the downloaded grammar.js.
            dsl = fetch(repo,commit,location,"grammar.js")
            nodes = fetch(repo,commit,location,"src/node-types.json") if dsl else None
            if not dsl or not nodes or b"grammar(" not in dsl:
                continue
            types = json.loads(nodes)
            if not isinstance(types,list) or not types or not all(isinstance(t.get("type"),str) for t in types):
                raise ValueError("invalid tree-sitter node types")
            grammar_name, rule_count = None, None
            blobs = {"grammar.js":put(dsl),"src/node-types.json":put(nodes)}
        notice = None
        for directory in dict.fromkeys((location,"")):
            for filename in ("LICENSE","LICENSE.md","LICENSE.txt","COPYING","LICENSE-MIT","LICENCE","LICENSE-MIT.txt","license","LICENSE.md.txt","COPYING.txt","COPYING.md","LICENSE.rst","LICENSE.apache","LICENSE-APACHE"):
                data = fetch(repo,commit,directory,filename)
                if data and data.strip():
                    notice = str(PurePosixPath(directory)/filename)
                    blobs[notice] = put(data)
                    break
            if notice:
                break
        if not notice:
            raise ValueError("no notice found in checked paths")
        record = {**item,"commit":commit,"grammar_name":grammar_name,"rules":rule_count,"blobs":blobs,
                  "notice":notice,"evidence":"pinned upstream grammar and notice"}
        atomic(cache,json.dumps(record))
        return record
    raise ValueError("no generated grammar.json at registry pins")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=ROOT/"runs/language-grammars")
    parser.add_argument("--cache",type=Path,default=ROOT/"runs/transform-sources")
    parser.add_argument("--workers",type=int,default=12)
    args = parser.parse_args()
    (args.out/"blobs").mkdir(parents=True,exist_ok=True)
    acquired, failures, sources = [], [], defaultdict(list)
    for name,url,rev,location,registry in index(args.cache):
        match = re.fullmatch(r"https://(github\.com|gitlab\.com|codeberg\.org|git\.sr\.ht)/([~\w.-]+/[\w.-]+?)(?:\.git)?/?",url)
        if not match or not re.fullmatch(r"[a-f\d]{40}",rev) or ".." in PurePosixPath(location).parts:
            failures.append({"name":name,"repo":url,"reason":"unsupported host, path, or non-commit revision"})
            continue
        slug = match[2].lower() if match[1]=="github.com" else match[1]+"/"+match[2]
        sources[(slug,location)].append((name,registry,rev))
    jobs = [{"repo":repo,"subpath":loc,"aliases":sorted({s[0] for s in refs}),"registries":sorted({s[1] for s in refs}),
             "pins":list(dict.fromkeys(r[2] for r in refs))} for (repo,loc),refs in sorted(sources.items())]
    def collect(item):
        try:
            return acquire(args.out,item), None
        except (ValueError,OSError) as exc:
            return None,{**item,"reason":str(exc)}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i,(record,error) in enumerate(pool.map(collect,jobs),1):
            (acquired if record else failures).append(record or error)
            if i%50 == 0:
                print(i,"checked",len(acquired),"qualified",flush=True)
    atomic(args.out/"catalog.jsonl","".join(json.dumps(r)+"\n" for r in acquired))
    atomic(args.out/"audit.json",json.dumps({"registries":REGISTRIES,"indexed_repository_subpaths":len(jobs),
        "acquired_repository_subpaths":len(acquired),"unique_grammar_digests":len({r["blobs"].get("src/grammar.json",r["blobs"].get("grammar.js")) for r in acquired}),
        "grammar_rules":sum(r["rules"] or 0 for r in acquired),"failures":failures},indent=2))
    print(len(acquired),"grammars acquired",len(failures),"exclusions",flush=True)
    return int(not acquired)


if __name__ == "__main__":
    raise SystemExit(main())

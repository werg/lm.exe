"""Collect observed Markdown document trees from independently authored OSS test suites."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

import html5lib
from markdown_it import MarkdownIt
from markdown_it import __version__ as markdown_it_version

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SOURCES = {
    "commonmark/commonmark-spec": ("8a5f7646e9f67c3004f023d262b3e6b596afc2ed", "LICENSE", "CC-BY-SA-4.0"),
    "markdown-it/markdown-it": ("a8c00d474ec9b304fad9b71c16d6fa8b4909279e", "LICENSE", "MIT"),
    "gettalong/kramdown": ("a3667baaf52fd33fab902eeba69cce2405f66255", "COPYING", "MIT"),
    "pulldown-cmark/pulldown-cmark": ("a9dc6d93641238c5256e6e7a6a6ed072483c6e5e", "LICENSE", "MIT"),
    "markedjs/marked": ("471f274b62b76f00a2860931ddcf3b4b7ea814f3", "LICENSE", "MIT"),
    "thephpleague/commonmark": ("8ca653ff7bd9c11722f5730c503b49590d19a177", "LICENSE", "BSD-3-Clause"),
}
CMARK = "4bc0a0b7dee3434e340771893d3ae68d3a588763"
BINARY = ROOT / "runs/collection-deps/cmark-build/src/cmark"
FENCED = re.compile(r"^(`{16,}) example[^\n]*\n(.*?)^\.\n(.*?)^\1[ \t]*$", re.M | re.S)
ALLOWED = set("p em strong div span ul ol li pre code blockquote a img h1 h2 h3 h4 h5 h6 br hr del table thead tbody tr th td dl dt dd sup sub".split())
BLOCK_CONTAINERS = set("DOCUMENT_FRAGMENT blockquote ul ol table thead tbody tr".split())
TEXT = ("Parse the supplied CommonMark document. Return the HTML fragment as a JSON list of child nodes. "
        "Represent text as JSON strings. Each element is [lowercase tag, attribute object, children]. "
        "Discard whitespace-only text directly in the fragment, lists, blockquotes, and table containers. "
        "Keep all other text, punctuation, case, and whitespace exactly.\nMarkdown as a JSON string:\n")


def wire(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def git(path, *args):
    return subprocess.check_output(["git", "-C", path, *args])


def dom(text):
    fragment = html5lib.parseFragment(text, treebuilder="etree", namespaceHTMLElements=False)
    def children(element):
        out = []
        def append_text(value):
            if value and (value.strip() or element.tag not in BLOCK_CONTAINERS):
                out.append(value)
        append_text(element.text)
        for child in element:
            if child.tag not in ALLOWED or set(child.attrib) - {"href","src","alt","title","start","id","class","align"}:
                raise ValueError("outside supported semantic HTML elements")
            out.append([child.tag, dict(child.attrib), children(child)])
            append_text(child.tail)
        return out
    return children(fragment)


def blocked(text):
    return re.search(r"(?i)javascript:|vbscript:|data:|<\s*/?\s*(script|iframe|object|svg|style|form|input)\b|\bon(error|load|click)\s*=|\x00", text)


def candidates(repo, path, pin):
    files = git(path,"ls-tree","-r","--name-only",pin).decode().splitlines()
    known = set(files)
    def read(name):
        return git(path,"show",pin+":"+name).decode()
    for name in files:
        if re.search(r"(?i)security|attack|vuln|xss|redos|exploit|patholog|third.party|malicious|sanitize",name):
            continue
        delim = paired = None
        if repo == "commonmark/commonmark-spec" and name == "spec.txt":
            delim = "fence"
        elif repo == "pulldown-cmark/pulldown-cmark" and name.startswith("pulldown-cmark/specs/") and name.endswith(".txt"):
            delim = "fence"
        elif repo == "markdown-it/markdown-it" and name == "test/fixtures/markdown-it/commonmark_extras.txt":
            delim = "dot"
        elif repo == "gettalong/kramdown" and name.startswith("test/testcases/") and name.endswith(".text") and name[:-5]+".options" not in known:
            paired = name[:-5]+".html"
        elif ((repo == "markedjs/marked" and name.startswith("test/specs/new/")) or
              (repo == "thephpleague/commonmark" and name.startswith("tests/functional/"))):
            if name.endswith(".md"):
                paired = name[:-3]+".html"
        try:
            if paired and paired in known:
                yield name, paired, 0, read(name), read(paired)
            elif delim == "fence":
                for i, match in enumerate(FENCED.finditer(read(name))):
                    yield name,name,i,match[2].replace("→","\t"),match[3].replace("→","\t")
            elif delim == "dot":
                parts=re.split(r"^\.[ \t]*\n", read(name),flags=re.M)
                for i in range(1,len(parts)-1,3):
                    yield name,name,i//3,parts[i],parts[i+1]
        except UnicodeDecodeError:
            continue


def native(program, binary):
    binds = ["--ro-bind",str(binary),"/bin/cmark"]
    for folder in ("/lib","/lib64"):
        if Path(folder).exists():
            binds.extend(("--ro-bind",folder,folder))
    return subprocess.run(["bwrap","--unshare-all","--new-session","--die-with-parent","--clearenv",
                          *binds,"--tmpfs","/tmp","--chdir","/tmp","/bin/cmark"],
                          input=program.encode(),capture_output=True,timeout=3,check=True).stdout.decode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=ROOT/"runs/markup-semantics")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    deps = ROOT / "runs/collection-deps"
    if git(deps/"cmark","rev-parse","HEAD").decode().strip()!=CMARK:
        raise ValueError("wrong cmark revision")
    peer = MarkdownIt("commonmark")
    ids, outcomes = set(), set()
    counts,skip = Counter(),Counter()
    tags, raw_digests = Counter(), {}
    splits = {"train":[], "dev":[]}
    hidden=[]
    for repo,(pin,notice,license_id) in SOURCES.items():
        local = deps / repo.split("/")[-1]
        raw_notice = git(local,"show",pin+":"+notice)
        dest = HERE/"notices"/(repo.replace("/","_")+".txt")
        dest.parent.mkdir(exist_ok=True)
        dest.write_bytes(raw_notice)
        for name,expected_file,i,md,html in candidates(repo,local,pin):
            try:
                if not md.strip() or max(len(md.encode()),len(html.encode()))>6000 or blocked(md) or blocked(html):
                    skip["empty, size or content bounds"]+=1
                    continue
                expected = dom(html)
                if not expected or len(wire(expected))>7000 or dom(peer.render(md))!=expected:
                    skip["upstream / Python mismatch or empty"]+=1
                    continue
                identity=sha(md.replace("\r\n","\n").rstrip("\n").encode())
                if identity in ids:
                    skip["same source text"]+=1
                    continue
                if dom(native(md,BINARY))!=expected:
                    skip["upstream / cmark mismatch"]+=1
                    continue
            except (ValueError,TypeError,UnicodeError,subprocess.SubprocessError) as exc:
                skip[type(exc).__name__]+=1
                continue
            # Reserve one independent author's fixtures for this workload's development split.
            split="dev" if repo=="thephpleague/commonmark" else "train"
            rid="markdown-dom/"+identity
            messages=[{"role":"user","content":TEXT+wire(md)}]
            answer=wire(expected)
            row={"id":rid,"split":split,"language":"CommonMark","oss_repo":repo,"oss_commit":pin,
                 "oss_license":license_id,"source_path":name,"expected_source_path":expected_file,"source_case":i,
                 "source_sha256":sha(md.encode()),"upstream_html_sha256":sha(html.encode()),
                 "track":"document_tree_execution","messages":messages}
            if split=="train":
                messages.append({"role":"assistant","content":answer,"train":True})
                row["verifier"]={"kind":"neural_interpreter_apply","expected_json":answer}
            else:
                hidden.append({"id":rid,"expected_json":answer})
            splits[split].append(row)
            ids.add(identity)
            outcomes.add(sha(answer.encode()))
            tags.update(set(re.findall(r'\["([a-z0-9]+)",\{',answer)))
            counts[repo]+=1
    for name,rows in {**splits,"private-dev":hidden}.items():
        raw="".join(wire(r)+"\n" for r in sorted(rows,key=lambda r:r["id"])).encode()
        tmp=args.out/(name+".tmp")
        tmp.write_bytes(raw);tmp.replace(args.out/(name+".jsonl"))
        raw_digests[name]=sha(raw)
    report={"native":"commonmark/cmark","revision":CMARK,"native_binary_sha256":sha(BINARY.read_bytes()),
            "independent_engine":"markdown-it-py "+markdown_it_version,"html5lib":html5lib.__version__,
            "per_fixture_repository":dict(counts),"rows":{s:len(r) for s,r in splits.items()},
            "sources":SOURCES,"whole_document_output_digests":len(outcomes),"documents_by_element":dict(tags),
            "exclusions":dict(skip),"exports":raw_digests}
    (args.out/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report["rows"],report["per_fixture_repository"])


if __name__=="__main__":
    main()

"""Repair and qualify the eighth sampled task without resampling the model."""
import copy
import json
from pathlib import Path
import sys
import tempfile

from ports import row as port_row
from suite import HERE, OUT, ROOT, blob, dump, ref, samples, save, sha

sys.path.insert(0, str(HERE.parent / "shell_teacher"))
from project import checked_call
from record import episode
from tinker_multimodal.transform_cli import verify

SESSION = ROOT / "runs/shell-teacher-campaign-final/sessions/f834b2e4237cd3df4aa6"
DEST = OUT / "repaired-ruby"
MODULE = "lib/mustache.rb"
NOTICE = "source-notices/LICENSE"
STARTER_SHA = "6aa1f2e5c3703dc30920984066ff961ca1598d09859e6b6f83977912247f4598"
ENTRY_SHA = "b4e623a683648fde5c4ad4d565402edc9f6a512a82b7955e7a48095be490248a"
FIXED_SHA = "8c46502cd76db1bc47cff3a2c3a19a7a6f447b74bdbf0cddccf94e261666759c"

LOOKUP = '''  def lookup_property(value, key, primitives = false)
    case value
    when Hash
      [value.key?(key), value[key]]
    when Array
      return [true, value.length] if key == 'length'
      index = key.match?(/\\A(?:0|[1-9]\\d*)\\z/) ? key.to_i : value.length
      [index < value.length, value[index]]
    when String
      return [true, value.encode('UTF-16LE').bytesize / 2] if primitives && key == 'length'
      return [true, value[key.to_i]] if primitives && key.match?(/\\A(?:0|[1-9]\\d*)\\z/) && key.to_i < value.length
      [false, nil]
    else
      [false, nil]
    end
  end

  def js_falsy?(value)
    value.nil? || value == false || value == 0 || value == ''
  end

  def js_string(value)
    case value
    when Hash then '[object Object]'
    when Array then value.map { |item| item.nil? ? '' : js_string(item) }.join(',')
    when Float then value == value.to_i ? value.to_i.to_s : value.to_s
    else value.to_s
    end
  end

'''


def repair(starter):
    if sha(starter) != STARTER_SHA:
        raise ValueError("the sampled Ruby module changed")
    source = starter.decode()
    start = source.index("  def has_property(")
    end = source.index("  class Scanner", start)
    source = source[:start] + LOOKUP + source[end:]
    start = source.index("          intermediate = context.view\n")
    end = source.index("        if lookup_hit", start)
    source = source[:start] + '''          intermediate = context.view
          lookup_hit = false
          name.split('.').each do |segment|
            lookup_hit, intermediate = Mustache.lookup_property(intermediate, segment, true)
            break unless lookup_hit
          end
        else
          lookup_hit, intermediate = Mustache.lookup_property(context.view, name)
        end
''' + source[end:]
    for old, new in [
        ("return '' if m.nil? || m.begin(0) != 0", "return nil if m.nil? || m.begin(0) != 0"),
        ("attr_reader :view", "attr_reader :view, :parent"),
        ('partial.split("\\n")', 'partial.split("\\n", -1)'),
        ("return nil if !value", "return nil if js_falsy?(value)"),
        ("if !value || (value.is_a?(Array) && value.empty?)", "if js_falsy?(value) || (value.is_a?(Array) && value.empty?)"),
        ("value.is_a?(String) ? value : value.to_s", "js_string(value)"),
        ("      value.to_s\n    else\n      escape.(value.to_s)", "      js_string(value)\n    else\n      escape.(js_string(value))"),
    ]:
        if source.count(old) != 1:
            raise ValueError(f"repair anchor changed: {old}")
        source = source.replace(old, new)
    return source.encode()


def public_check(env):
    observation = checked_call(env, "repo.run_test", {})
    feedback = {key: value for key, value in observation.items() if key != "run_seconds"}
    env.messages[-1]["content"] = json.dumps(feedback, sort_keys=True)
    return feedback


def main():
    starter = (SESSION / "work" / MODULE).read_bytes()
    entry = (SESSION / "work/main.rb").read_bytes()
    fixed = repair(starter)
    if sha(fixed) != FIXED_SHA or sha(entry) != ENTRY_SHA:
        raise ValueError("the frozen Ruby repair or sampled adapter changed")
    old = json.loads((SESSION / "teacher-result.json").read_bytes())
    original = json.loads((SESSION / "row.private.json").read_bytes())
    if old["passed"] or old["submitted"] or original["split"] != "train":
        raise ValueError("expected the original unsubmitted Ruby sample")
    notice = blob("mustache.js", "LICENSE")
    row = copy.deepcopy(original)
    task = "mustache/mustache.js-to-ruby/offline-sampled-renderer-repair/train"
    row.update(id=task, task_id=task, parent_task_id=original["id"], track="offline_agent_assisted_renderer_repair")
    row["prompt"] += (
        "\nRepair lib/mustache.rb in the supplied sampled starter. Preserve its sampled CLI adapter "
        "and the supplied original source notice."
    )
    row["verifier"].update(target_edit_files=[MODULE], target_starter_files={
        "main.rb": entry.decode(), MODULE: starter.decode(), NOTICE: notice.decode(),
    })
    native = {"mustache.js": json.loads((OUT / "checks/mustache.js.json").read_bytes())["outputs"]}
    workloads = samples()
    source_train = port_row(workloads, "train", native, "mustache.js", "ruby", faithful=True)["verifier"]
    source_held = port_row(workloads, "dev", native, "mustache.js", "ruby", faithful=True)["verifier"]
    panel = {}
    with tempfile.TemporaryDirectory() as tmp, episode(row, Path(tmp)) as env:
        for start, end in ((119, 170), (403, 459), (577, 643)):
            checked_call(env, "repo.read", {"path": "src://mustache.mjs", "mode": "range",
                                           "start_line": start, "end_line": end})
        failed = public_check(env)
        if failed["passed"] or "world_sha256" not in failed.get("mismatch", []):
            raise ValueError("the captured starter did not reproduce the public filesystem mismatch")
        checked_call(env, "repo.edit", {"edits": [{"file": "dst://" + MODULE, "content": fixed.decode()}]})
        if not public_check(env)["passed"]:
            raise ValueError("the offline Ruby repair failed public verification")
        result = env.step("Submit the verified Ruby template renderer.")
        if not result.passed or not result.metrics.get("submitted_final"):
            raise ValueError(f"the repair failed concealed shared training: {result.metrics}")
        artifact = result.metrics["artifact"]
        for name, verifier in (("official_spec", source_train), ("independent_held", source_held)):
            cases = verifier["public_cases"] + verifier["private_cases"]
            verdict = verify(env.store, artifact, cases)
            verdict.pop("run_seconds", None)
            panel[name] = {**verdict, "templates": sum(len(case["authored_queries"]) for case in cases)}
            if not verdict["passed"]:
                save(DEST / "negative.json", dump({"fixed_sha256": sha(fixed), "panels": panel}) + b"\n")
                raise ValueError(f"the frozen repair failed {name}: {verdict}")
        teacher = {
            **{key: row[key] for key in ("split", "language", "source_language", "oss_repo", "oss_commit",
                                        "oss_license", "parent_task_id", "provenance", "track")},
            "id": task + "/verified-incremental", "task_id": task, "passed": True, "view": "incremental",
            "source": "offline_agent_assisted_renderer_repair", "artifact": artifact,
            "artifact_id": artifact["artifact_id"], "messages": env.messages,
            "mechanistic_trace": (
                "The sampled Ruby files reproduced the public final-world mismatch with the pinned notice present. "
                "The failed delimiter case traced to the scanner returning Ruby's truthy empty string on a miss, "
                "which bypassed default variable tags. The repair also enabled parent context access, bounded "
                "lookups to native JSON properties, preserved partial final newlines, and matched native truth "
                "and string coercion. After one module edit the actual starter passed public and concealed native "
                "final-world comparison, the official-spec native panel, and the independent held native panel."
            ),
        }
    data = {"interactive": dump(row) + b"\n", "teacher": dump(teacher) + b"\n"}
    prefix = DEST.relative_to(ROOT / "runs").as_posix()
    names = {f"{prefix}/{key}.jsonl": key for key in data}
    inventory = "native-offline-sampled-ruby-renderer"
    report = {
        "training": {key: 1 for key in data}, "exports": {key: sha(value) for key, value in data.items()},
        "artifact": artifact, "panels": panel, "scope": "offline agent-assisted repair",
        "sample": {"task": old["task"], "whole_model_passed": old["passed"], "submitted": old["submitted"],
                   "starter_sha256": sha(starter), "repair_sha256": sha(fixed), "entry_sha256": sha(entry)},
    }
    registry = {
        "inventory_entry": {
            "id": inventory, "operator": "transpile", "evidence": "native_reference",
            "path": f"{prefix}/report.json", "rows": list(names),
            "select": ["training", "exports", "scope", "sample", "panels", "artifact"],
            "row_sha256": {name: ["exports", key] for name, key in names.items()},
            "supporting_notices": [{**ref("mustache.js"), "path": "LICENSE", "sha256": sha(notice),
                                    "runs_copy": f"{prefix}/{NOTICE}"}],
        },
        "sources": [{"path": name, "inventory": inventory,
                     "pool": "visual_loop_sources" if key == "interactive" else "likelihood_rl_sources",
                     **({"privileged_trace": True} if key == "teacher" else {})}
                    for name, key in names.items()],
    }
    for key, value in data.items():
        save(DEST / (key + ".jsonl"), value)
    save(DEST / "artifact" / MODULE, fixed)
    save(DEST / "artifact/main.rb", entry)
    save(DEST / "artifact" / NOTICE, notice)
    save(DEST / NOTICE, notice)
    save(DEST / "report.json", dump(report) + b"\n")
    save(DEST / "registry.json", dump(registry) + b"\n")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

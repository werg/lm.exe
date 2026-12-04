# Cat’s Eye Python interpreter handoff

The training projects are ALPACA and Castile. Their reference artifacts keep
all 10 and 18 upstream Python modules respectively, the original CLI
launchers, and the exact license notices. A small fixed adapter passes the
guest program and stdin to the original CLI, with source and temporary
guest files outside the observed working directory. Artifacts publish
through the standard repository environment and require no build.

Each source task includes the upstream grammar or prose with the literate
test blocks removed. Two original successful programs supply public
support. Separate source programs serve as the concealed encoder verifier
and the artifact-conditioned Apply queries. These examples come from the
existing native breadth corpus. Concealment applies to the host Encode
episode and does not add a new corpus-wide holdout for training projects.

Both complete training artifacts passed native verification. Removing the
upstream parser from each causes the corresponding concealed verifier to
fail. Exanoke and Xoomonk retain their whole-project development assignment
and publish separate single-file interpreter artifacts. The held checks
reject an alternate support program’s stdout on the unchanged query.

The release contains two write tasks, two interactive Encode references
with 47 production OPSD turns and eight supervised Apply rows. The
maximum verified SFT contexts are 41,960 tokens for Encode and 32,135 for
Apply. Seven Apply queries are development-only. The train capsule contains
the exact reachable blobs of the two positive artifacts. Its Apply rows
declare it as an ordinary artifact file dependency. The development
capsule and deliberately broken parser controls stay outside that archive.

```bash
nice -n 19 ionice -c3 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=training \
  .venv-tinker/bin/python tools/polyglot_farm/breadth/catseye/host_course.py
```

The builder uses the existing verified Cat’s Eye fixture receipts and
pinned Git source trees. It runs the Python package targets serially in the
normal isolated verifier. It performs no host build or model sampling.
[Qualification and Stage17 evidence](host-course-observed.json)

# Building and applying guest interpreters

Each interactive task gives the student operational rules and one public example. The student writes an executable interpreter in the shared pseudocode IR to `dst://interpreter.js.ir.json`, runs the public test, and publishes the file. The downstream executor receives the submitted interpreter, a guest, and its inputs. The training reward checks the submitted file and the executor's prediction against native observations.

| Guest language | Concealed workloads | Runnable substitution detected |
| --- | ---: | --- |
| URI Template | 7 previously unseen templates from python-hyper's tests | Disabling collection explosion changes 1 concealed result |
| Wireworld | 5 circuit boards from the nst/Wireworld app | Applying Circute semantics changes all 5 results |
| Circute | The same 5 boards under Circute rules | Applying Wireworld semantics changes all 5 results |

The export pairs three interactive tasks with three reference repair trajectories. The failed edit and its test command are masked from the training loss. The student sees the public feedback and learns the corrective write, successful test and publish. Private observations stay in the verifier.

Each receipt checks the exact published artifact through the production encoder reward. Substituting a wrong artifact fails the machine check. With the verified artifact, a deliberately wrong downstream answer fails and recorded native answers pass. These controls use deterministic replies. Learned execution accuracy requires a model evaluation.

Build the [URI Template](../uri_templates/README.md) and [cellular](../cellular/README.md) inputs first. From the repository root run `PYTHONPATH=training:tools/operator_portfolio:tools/polyglot_farm/breadth/published_guests .venv-tinker/bin/python tools/polyglot_farm/breadth/guest_encoder_worlds/course.py`. The collector records each completed language separately and exports the training rows, reference transcripts, notices and registry fragment under `runs/guest-encoder-worlds/`. [Verified artifact and export hashes](observed.json)

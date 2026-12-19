# Parallax documentation

Parallax trains a sparse mixture-of-experts language model on a public fleet. Volunteer learners are
untrusted and dial out only. Operator-run relays, validators, trunk homes and expert owner hosts admit
learners, merge their updates under guards, and publish versions that can be recomputed from signed records.

## Where to go

| You are | Start here | Then |
| --- | --- | --- |
| An engineer new to the project | [Roles and trust boundaries](concepts/roles-and-trust.md) | [The training round](concepts/training-round.md), [design notes](design/index.md) |
| A volunteer with a machine | [Requirements](run/volunteer/requirements.md) | [Install](run/volunteer/install.md), [join](run/volunteer/join.md), [what the messages mean](run/volunteer/messages.md) |
| An operator of the trusted side | [The production shape](run/operator/production-shape.md) | [Host layout](run/operator/host-layout.md), [start ceremony](run/operator/start-ceremony.md), [day two](run/operator/day-two.md) |
| Reviewing security | [Threat model](security/threat-model.md) | [Who checks what](security/who-checks-what.md) |

## Concepts

| Page | What it covers |
| --- | --- |
| [Roles and trust boundaries](concepts/roles-and-trust.md) | Every role, the keys it holds, who dials whom |
| [The training round](concepts/training-round.md) | From one learner step to a published version |
| [Trunk fragments and homes](concepts/trunk-fragments-and-homes.md) | How the shared trunk is split, merged and published |
| [Experts and owner hosts](concepts/experts-and-owner-hosts.md) | Evidence, folds and expert versions |
| [Admission and the run object](concepts/admission-and-run-object.md) | The sealed run, the policy classes, quorum admission |
| [Update guards and the independent checker](concepts/update-guards-and-checker.md) | What is checked before a merge and after a publication |
| [Publication formats and bandwidth](concepts/publication-and-bandwidth.md) | Version encodings, compression, budgets, mirrors |
| [Outages and takeover](concepts/outages-and-takeover.md) | Loss of a relay, a home, the control store or an owner host |

## Run

| Audience | Pages |
| --- | --- |
| Volunteer | [Requirements](run/volunteer/requirements.md), [install](run/volunteer/install.md), [join](run/volunteer/join.md), [stop](run/volunteer/stop.md), [messages](run/volunteer/messages.md) |
| Operator | [Production shape](run/operator/production-shape.md), [host layout](run/operator/host-layout.md), [start ceremony](run/operator/start-ceremony.md), [day two](run/operator/day-two.md), [alarms](run/operator/alarms.md) |

## Reference

The first three pages are generated from the code by [`_gen/generate.py`](_gen/generate.py).

| Page | Source |
| --- | --- |
| [Sealed keys and their policy classes](reference/sealed-keys.md) | The policy table in `mesh/control/production_policy.py` |
| [Command lines of every role](reference/cli.md) | The argument parser of each role |
| [Status, refusal and retry codes](reference/refusal-codes.md) | The status enums and the refusal tokens in the source |
| [Wire formats](reference/wire-formats.md) | Written by hand from the format modules |

## Design and security

The [design notes](design/index.md) explain five decisions that shape the code. The
[threat model](security/threat-model.md) states what is trusted and what a dishonest learner, relay or home
can do, and [who checks what](security/who-checks-what.md) maps each signed artefact to its verifier.

## Building this site

```bash
uvx --with mkdocs-material mkdocs build
python docs/_gen/generate.py --check
```

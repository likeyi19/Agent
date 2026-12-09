# Native execution

Agent runs the same private scientific worker in both deployment environments.
The shared execution owner restores the activated environment, resource library,
input and accepted-output context, and scientific progress scope. Executor,
RunStore, Session, Revision and the existing publication owners handle
verification and acceptance. Native Functions uses the same worker where its
selected operation already requires one.

Set `AGENT_NATIVE_EXECUTION_BACKEND` in the activated Agent environment.
`systemd` is the default. Select `managed` explicitly for an externally
provisioned Linux instance. An unavailable selected backend fails with an
operational error.

| Operator variable | systemd | managed |
| --- | --- | --- |
| `AGENT_NATIVE_MEMORY_BYTES` | Required positive integer. Aggregate task cgroup memory maximum in bytes. | Required positive integer. Declared task budget in bytes. The platform owns hard memory isolation. |
| `AGENT_NATIVE_TOTAL_MEMORY_BYTES` | Optional aggregate budget in bytes, bounded by effective host and cgroup capacity after reserving headroom. | Optional declared total budget in bytes. When set, it must cover the task declaration. It does not enforce an allocation. |
| `AGENT_NATIVE_CPU_COUNT` | Per-task CPU reservation and systemd CPU quota where delegated. | Native thread configuration within CPU affinity and any visible cgroup CPU quota. The platform owns hard CPU isolation. |
| `AGENT_NATIVE_TIMEOUT_SECONDS` | Positive finite task runtime limit. Defaults to 7200 seconds. | Positive finite deadline starting at launch. Defaults to 7200 seconds. Descendant termination follows expiration. |
| `AGENT_NATIVE_ARCHIVE_BYTES` | Cicero exchange expansion storage budget. Defaults to 2 GiB. | Same storage budget. |

The CPU default is up to four, subject to visible capacity. Both backends retain
the existing thread environment settings for BLAS, Numba, Rayon and Polars.
Resource declarations leave scientific inputs, model choices and parameters
under the existing owners.

## User systemd

The Lab deployment needs user systemd and cgroup v2 memory and swap control.
A fresh worker verifies unit membership, `memory.max`,
`memory.swap.max=0` and `memory.oom.group=1` before importing scientific code
or loading data. R and Python descendants inherit the aggregate task cgroup.
Systemd applies `OOMPolicy=kill`, `KillMode=control-group`, `Restart=no` and
a finite runtime. CUDA device memory is outside cgroup host-memory accounting.

Cross-process reservations under the service user's runtime directory account
for aggregate reserved CPU and memory and current host headroom. A new
admission recovers a dead supervisor's lease only after systemd confirms the
owned unit has stopped. An old singleton unit requires operator inspection.
Cancellation and timeout stop the owned cgroup. The service runtime still
applies if the Web process exits. The [manual Web guide](manual-web-testing.md)
covers the Lab service.

## Managed Linux

Use a trusted operator account in an appropriately provisioned, isolated
container or instance. The backend needs Linux procfs with readable
`/proc/thread-self/children`, Linux child-subreaper support and writable
`/tmp`. Keep all Agent processes for one instance in the same PID and mount
namespaces, with the same Unix service user and `/tmp` view. The private
reservation path includes the kernel boot and namespace identities so separate
containers can share a filesystem. Keep the reservation directory available
throughout the instance lifetime. Managed execution reserves one active native
worker across Agent processes in that instance. Nested native commands remain
under that worker, and existing annotation branch capacity is one.

The watchdog starts the same worker in a separate process session. It monitors
the Web process, the cancellation channel and the monotonic deadline. It
adopts orphaned descendants, including commands that create independent
sessions. The watchdog signals only its own children and keeps their PIDs
reserved until they can be reaped. Cleanup is verified when Linux confirms the
watchdog has no children. A fresh reservation can reclaim verified orphan state
and its unpublished staging directories. Managed in-flight publication recovery
requires the matching attempt to have produced a bounded success response and verified cleanup before
the existing scientific receipt is verified. Already accepted
publications retain their exact identities.

If the watchdog itself is killed, Linux terminates the worker when its verified
watchdog parent dies. Native descendants may survive without the subreaper.
The outstanding ownership record fences further execution when cleanup is
unconfirmed. Inspect the private diagnostic path and recycle the isolated
compute instance to clear unresolved descendants. Restarting Web alone cannot
clear that ownership record. Interrupted science requires a fresh explicit
request.

Agent observes readable cgroup v1 or v2 limits and their controller paths,
alongside CPU affinity. Unreadable or omitted controllers leave the corresponding
platform limits unknown. Visible RAM in `/proc/meminfo` does not establish a
container allocation. The task memory declaration, reported platform limits and
per-process peak RSS are separate measurements. Agent does not apply a managed
task memory or CPU cgroup. Establish platform limits and GPU capacity with the
compute operator before running sizeable work.

### Start Web directly

Activate the existing Agent Conda environment and use the local operator JSON
whose workspace and scientific resource library point to the deployment's
existing directories. Credentials come from the activated environment.

```bash
conda activate /path/to/envs/agent
cd /path/to/Agent
export AGENT_NATIVE_EXECUTION_BACKEND=managed
export AGENT_NATIVE_MEMORY_BYTES="${PNE_TASK_BYTES:?Set the operator task budget in bytes}"
export AGENT_NATIVE_TIMEOUT_SECONDS=7200
# Set AGENT_NATIVE_TOTAL_MEMORY_BYTES and AGENT_NATIVE_CPU_COUNT as appropriate.
PYTHONPATH=src python -m agent.web \
  --config /path/to/agent-data/config/operator-manual.json \
  --host 127.0.0.1 --port 8000
```

Set `PNE_TASK_BYTES` to a positive integer before running the commands.
Check `curl --fail --silent http://127.0.0.1:8000/api/v1/health`, then use the
deployment's approved tunnel or access path. Finish or cancel active work and
stop the foreground Web process with Ctrl-C. Use a small native analysis first
and check its diagnostic for `backend=managed`, `cleanup=verified` and the
observed platform limits.

## Matrix runtime preflight

The Agent Conda environment runs Web, the execution supervisor, and the
configured model backends. Native matrix operations also require the
isolated epiScanpy 0.4.0 and Scanpy 1.9.8 environment and the separate
SnapATAC2 2.9.0 environment. From the source root, in the activated Agent
environment, point the library root at the deployed `resources/library`.
First provision any missing environments in their final locations.

```bash
runtime_root="$(dirname "$AGENT_SCIENTIFIC_RESOURCE_ROOT")/runtimes"
matrix_env="$runtime_root/episcanpy-0.4.0/env"
snap_env="$runtime_root/native-matrix-1/env"
python -m venv "$matrix_env"
"$matrix_env/bin/python" -m pip install -r requirements/native/episcanpy-0.4.0.txt
"$matrix_env/bin/python" -m pip check
python -m venv "$snap_env"
"$snap_env/bin/python" -m pip install -r requirements/native/snapatac2-2.9.0.txt
"$snap_env/bin/python" -m pip check
```

For existing qualified environments at other paths, set
`AGENT_EPISCANPY_PYTHON`, `AGENT_SCANPY_PYTHON`, or
`AGENT_SNAPATAC2_PYTHON` in the actual launch environment. Scanpy and
epiScanpy use the same isolated environment by default. With the intended
execution backend and positive memory budget already set, run the preflight
from the same activated environment before starting Web.

```bash
PYTHONPATH=src python -m agent.tools.analysis.native_runtimes
```

The preflight checks the resolved executables, package versions and representative
native callables, then builds a small neighbor graph with the normal matrix
execution owner. For deployments that enable other capabilities, provision
their separately qualified environments and scientific assets as described in
their guides. [Raw scATAC](raw-scatac-processing.md) ·
[Native research objects](native-research-objects.md) ·
[Motif enrichment](motif-enrichment.md) ·
[Motif accessibility](motif-accessibility.md) ·
[MACS3](macs3-peak-calling.md) · [Model backends](backends.md)

## Operational diagnostics

Output-producing calls keep private diagnostics in `.OUTPUT-execution.json`
beside the output directory. Direct commands use `LOG.execution.json`. The
record carries the selected backend, process identity, budget, runtime and
cleanup outcome, platform or kernel evidence and available resource usage.
Bootstrap or reservation failures may be reported before a task diagnostic
exists. A verified systemd `oom-kill` and a worker allocation exception have
different evidence. An unexplained managed worker exit is an execution failure.
The scientific receipt and acceptance remain with their existing owners.
Environment contents and credentials are private.

The boundary applies to operations that use the existing native worker and
command runner, including native matrix tools, annotation work, enrichment and
foundation-model execution. Other Python tools retain their existing execution
paths. The [SRV-2C execution-safety report](../../../agent-data/acceptance/scientific-results/srv-2c/execution-safety-2026-11-07/REPORT.md)
records historical systemd qualification.

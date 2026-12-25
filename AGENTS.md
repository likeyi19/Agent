# Working on Agent

Agent helps researchers analyze single-cell epigenomic data, especially
scATAC-seq. It connects research questions and structured inputs to scientific
software, records how results were produced, and makes verified outputs
available for inspection, download and further analysis.

Start with the [README](README.md) for usage and the [documentation index](docs/README.md)
for topic guides. Check the relevant implementation, registrations and tests
for current behavior. Older examples, tool counts and acceptance reports
describe particular versions. **Historical task authorizations never grant
permission for current work.** Follow the current request, including its scope
for data, services, compute and publication.

The architecture below describes the current implementation. Use it to find
where a change belongs. An explicitly requested redesign can change these
boundaries. Keep this file focused on durable guidance and put method details
and verification results in their respective guides and records.

## Engineering approach

- Prefer simple, direct, general solutions. Trace the cause to the component
  that owns the behavior and fix it there. Reuse existing mechanisms across
  callers. Generalize around concrete needs.
- Remove unnecessary abstractions, restrictions, checks, intermediate copies,
  repeated computation and file reads. Keep validation where it protects a
  real scientific, security or integrity boundary. Reuse verified information
  while its identity, scope and freshness still hold.
- Avoid patches keyed to particular datasets, test fixtures, prompt wording
  or languages. Keep scientific decisions independent of UI labels, example
  workflows and benchmark expectations.
- Respect original publications and native implementations. Delegate scientific
  computation, parameter validation, model loading, defaults and error handling
  to the native software wherever possible. Preserve useful native diagnostics
  within the application's privacy and error-handling boundaries.
- Agent owns interaction, workflow organization, invocation, data integration
  and result management. Keep adaptations small and explicit. Select methods
  by scientific suitability and the researcher's instructions. A failure does
  not justify silently substituting a method or changing its settings.

Unless explicitly requested otherwise, complete implementation and
self-verification, provide reviewable changes and stop for independent
review before staging, committing or pushing. Do not extend work into
subsequent development tasks without authorization.

## Following a request through the code

Paths here are relative to [src/agent/](src/agent/). The CLI and Web entry
points are `python -m agent` and `python -m agent.web`. The application layer
coordinates requests. Shared types live in `schemas/`, provider integrations
in `providers/`, and browser and HTTP code in `web/`.

### Two ways to request work

**AI Research** uses the model for interpretation, scientific decisions and
grounded explanations. Offer methods and Session objects together. Supply the chosen
definitions for the operation and argument decision. Keep scientific intent
in the Session task and its operations in `application/scientific_task.py`.
Use operation-local arguments for file and product references. Update pending
operations by ID. Execution records preserve the submitted work. See
`application/turn_decisions.py`, `orchestration/semantic_prompt.py`,
`orchestration/semantic_compiler.py` and `application/operation_questions.py`.

Resolve each call against its registered ports after applying edits. Keep
unavailable inputs, questions and failures on the affected operation. Submit
independent calls when ready. A result edit starts new operations from accepted
arguments and recorded dependencies. Native Functions supplies structured
operations directly. Both modes use the same call resolver and Run records.

- Register an ordinary trusted scalar calculation with `ToolSpec.from_callable`.
  For files, ordered inputs and published objects keep binding and extraction
  with the callable's registration. Resolve actual references at use time.
  Avoid method rankings, producer lists, family tables and workflow recipes.
- Preserve complete objects and user selections. Pagination, previews and
  operator resource controls serve separate purposes. Scope model context to
  the current decision and retrieve missing details from their owners.
- Respect explicit values, structured choices and edits to a selected result.
  Bind each to the intended source, operation and parameter. Preserve the
  distinction between user instructions, proposed values and native defaults.
- When a supported objective needs a file, argument, resource or decision, preserve
  the objective and captured inputs through the existing typed clarification
  flow. Ask only for what remains unresolved. Avoid guessing from names,
  matching the first candidate or inferring dependencies from step order.
- Use the [scientific binding guide](docs/guides/scientific-binding.md) for
  source scope, value grounding and continuation. For result edits, follow
  recorded dependencies and reuse unaffected accepted outputs where supported.

**Native Functions** takes explicit, structured package calls through
`application/native_functions.py`. It uses installed API metadata and makes
zero language-model provider calls. Each call is independent of conversational
interpretation and planning. Omitted arguments retain native defaults. An
explicit null is a supplied value. See the [Native Functions guide](docs/guides/native-functions.md).

For explicit Native Functions calls, delegate scientific input compatibility
and parameter validity to the native implementation. Agent should adapt
inputs, invoke the function and deliver outputs. Inferred parameter types
guide interaction and must not introduce additional admission rules. Retain
necessary security, ownership and data integrity protections.

### Shared execution and results

Both modes use the scientific execution, verification, persistence and delivery
infrastructure. Look for existing responsibilities before adding another path.

- **Invocation.** `orchestration/registry.py` defines the executable
  `ToolRegistry` and tool contracts. The Executor preflights the whole
  `AgentPlan` before scientific side effects and runs registered steps
  when their inputs and execution prerequisites are ready. Only explicitly
  concurrent tools without durable hooks may overlap. `PLAN_ONLY` executes no scientific tools. Keep providers away
  from callables, the filesystem and RunStore. Never run arbitrary Python,
  shell or R supplied through a request or model output.
- **Scientific work.** `tools/` contains scientific integrations, model
  interfaces and native workers. Use the [native execution guide](docs/guides/native-execution.md)
  for process isolation, operator budgets, cancellation and timeouts. Preserve
  the selected runtime and its resource controls. Native publication and
  `orchestration/verifier.py` enforce method-specific output contracts before
  downstream use. Avoid rerunning a native algorithm just to verify completion.
- **Persistence.** `orchestration/runtime.py` and `orchestration/run_store.py`
  coordinate durable Runs, checkpoints, traces, cancellation and recovery.
  Preserve atomic writes, integrity checks, execution leases and revision
  checks against concurrent updates. Use recorded state transitions and trace
  order for causality. Wall clocks can move backwards.
- **Sessions.** In `application/`, Interaction records conversational intent,
  clarification and displayed responses. A clarification alone creates no
  scientific Run. SessionTurn links a request to its Run and named verified
  products. Read any Session result directly, including a successful upstream
  step in a failed or cancelled Run. Navigation only changes conversational
  context. Existing result URLs use the originating turn's stable identifier.
  See [scientific binding](docs/guides/scientific-binding.md).
- **Delivery.** `report/` and the application evidence and delivery modules
  build reports, figures, answers and downloads from verified results.
  Preserve attribution, citation validity and evidence freshness. Distinguish
  supported facts from interpretation. Display text, previews and browser
  state confer no execution authority. Keep scientific success separate from
  response or delivery failures. Recovering saved presentation must never
  restart science. An interruption alone grants no retry authority.

## Scientific integrity

- Keep original inputs and accepted artifacts intact. Record actual methods,
  effective parameters, model and checkpoint identities, resources and
  provenance. Never silently change batch size, device, precision, truncation
  or overwrite behavior to recover from errors.
- Bind exact datasets, collection members, input roles and prior outputs.
  Check measurement semantics, matrix slots, species, assemblies, coordinates
  and ordered cell or feature identities as the method requires. A filename,
  equal shape or shared barcode string cannot establish correspondence.
  Never silently align, reorder, drop or relabel inputs.
- Keep experimental units and evaluation data scientifically meaningful.
  For example, cells cannot stand in for independent biological replicates,
  and held-out evaluation labels must stay out of model or cluster selection.
- Stop affected work on ambiguous bindings, incompatible inputs, corrupt
  artifacts or unsupported provenance. Preserve unknowns and explain limits.
  A checksum identifies bytes. It cannot establish biological suitability.
  Preserve the original meaning of accepted evidence across format changes.
- Keep sparse matrices sparse. Never densify an entire scATAC-seq matrix.
  Bound reads, conversions and batches to available host and device memory.
  Lab has a 24 GB GPU. Host memory controls do not cap GPU use.

## Lab environment and storage

Run from the repository root with `PYTHONPATH=src` and the activated `agent`
Conda environment. For noninteractive commands use
`PYTHONPATH=src conda run --no-capture-output -n agent python -m agent --help`.
Invoking the environment's Python binary alone skips activation variables
used by native tools and providers. Optional dependencies live in
`requirements/`. See the [development guide](docs/guides/operating-and-development.md).

`third_party/epizoo/` and `third_party/epiagent/` contain managed upstream
source snapshots. Reuse the original backends and preserve source identities
and notices. The [backend guide](docs/guides/backends.md) covers installation.
Keep datasets, weights, operator configuration and execution output outside Git.

Lab stores operational data under `/home/likeyi/program/agent-data/`, beside
the repository. See the [storage guide](docs/guides/scientific-storage.md).

| Path under `agent-data/` | Responsibility |
| --- | --- |
| `datasets/` | Curated inputs grouped by project or model family. See `datasets/DATASETS.txt`. |
| `resources/library/` | Single shared ScientificResourceLibrary index. Managed files live in sibling category directories under `resources/`. See `resources/RESOURCES.txt`. |
| `workspaces/researcher-manual/` | Manual service ManagedWorkspace with private uploads, registrations, Sessions, Runs and results. |
| `config/operator-manual.json` | Private manual service configuration. |
| `acceptance/` | Retained verification evidence and reports. |
| `tmp/<task>/` | Task-owned disposable work under the private top-level `tmp/`. |

Use the [manual Web guide](docs/guides/manual-web-testing.md) for service
startup, health checks, connection and shutdown. Keep the service on loopback.
Check credential presence without printing values. Keep secrets out of prompts,
logs, diagnostics, saved state and review materials. Preserve Session privacy
and the existing upload and download protections.

Use isolated development workspaces. Shared installation belongs to the
resource library. For new resources, prefer official releases and record
origin, version, scientific scope, compatibility and file identities. Do not
silently replace installed resources or production defaults. Before cleanup,
identify ownership and remove only disposable outputs within scope.

## Verification

Choose checks proportional to the actual risk. Start with the affected tests
under `tests/` and small fixtures. For example, a focused invocation is

```bash
PYTHONPATH=src conda run --no-capture-output -n agent python -m pytest tests/dual_mode/test_direct_native.py
```

Expand to integration, real native execution, browser delivery or benchmarks
when the change needs that evidence. Check the actual saved file when claiming
a download succeeded. Stop when the requested objectives are verified.

Report what ran, what was simulated or skipped, and any remaining uncertainty.
Separate engineering success, scientific correctness and model performance.
A passing workflow confirms execution within the tested conditions. Scientific
claims need appropriate inputs and method checks. Performance claims need an
appropriate evaluation design and data.

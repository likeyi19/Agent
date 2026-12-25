# Scientific input binding in AI Research

AI Research accepts ordinary scientific language, such as “分辨率设置为0.8” or
“set the clustering resolution to 0.8.” The Interpreter associates the request
with Registry operations, parameters and selected scientific objects. Agent binds the
actual supplied values and recorded identities. Native scientific tools retain
parameter validity, algorithms and defaults.

The consuming operation selects the object through an argument. A BAM,
external fragments file or matrix retains its registration identity when
used in several roles. A setting bound to one operation and port does not
propagate to another call, even if the same package and file are used.

## Selecting Session objects

The first research decision sees tools, files and products together. Current
uploads and UI selections accompany the researcher's words. The model chooses
the operands for the operation or question. For example, a researcher may
highlight three results and ask to compare two of them. Only those two results
belong in the comparison. An explicitly empty file selection uses no uploads.

Result descriptions include ordered direct inputs from recorded arguments.
The model can request tool definitions, file fields, result properties
and individual current operations together through `inspect_capabilities`. Field names are read on demand and reused during the
request. A missing operand is collected for its specific operation argument.

## Defining and selecting capabilities

Start at ToolRegistry. For a trusted keyword callable that consumes ordinary
scalar data and returns a mapping, register
`ToolSpec.from_callable(function, results={"score": (float, "Mean score")})`.
Type annotations give parameter types. The signature supplies requiredness
and defaults. The docstring or explicit purpose explains the calculation.
Use `arguments` to document individual parameters. Use an explicit ToolSpec
for files, model identities, structured data, execution controls or publication.

* Use SemanticConsumerPortSpec.supplied for a request whose source fields
  match the adapter. A path and its integrity members form one operand.
  Declare aliases, different member mappings and branch lineage explicitly.
  Source admission uses the physical types declared on the tool. Supply
  separate encodings when attachment categories and formats differ.
* For an ordered collection, register one consumer port with its actual
  minimum cardinality. For example, concat_cells accepts datasets in order.
  Join controls feature intersection or union. Keys and a label preserve
  source membership. Bind the uploads to that port by their exact registration
  handles. In a v4 decision repeat the datasets target once per operand in
  scientific order, mixing those handles, previous results and producer ports
  as needed. The adapter receives one input_paths sequence. A handle identifies
  a file independently of its position in that sequence.
* Use a producer port for a scientific output that can be consumed. Its
  publication field or primary member identifies its product. Declare
  additional_products for independently valuable readings or downloads.
  Use a collection template for members known only after execution. The
  selected native function and arguments constrain availability, and the
  verified publication determines what actually exists.
* The callable supplies omission defaults. A null adapter default may delegate
  to native software. A researcher-supplied null remains a supplied value
  where the interface accepts it. An offered planner choice is distinct from
  a declaration. For AI package calls, NativeFunctionCatalog binds reviewed
  function names and keywords to their owner. For direct Native Functions
  the installed API remains independently discoverable without a model call.

The overview pairs each function name with its purpose. The interpretation
decision names candidates. Agent passes their definitions directly to the
operation decision. Both decisions can request `inspect_capabilities`. A null
function retrieves the entire tool, including native keyword descriptions.
A named function retrieves its own details. Overlap and repetition are fine.
A later request replaces the current detail view. It never changes execution
authority. No tool family or proposed workflow restricts the choice.

The planning response gives the step ID, tool, sources and any control-only
dependencies. A supplied handle names an authorized input. A context handle
names an exact accepted object. An upstream step and optional output name
create a data dependency. Use a scalar `value` for a model-selected setting
only where the definition offers `model_value`. A declaration quoted from
the researcher and an explicit structured setting retain separate origins.
Model values cannot set paths or internal execution controls.

## Ordered arguments

For registered parameters that accept both exact text and lists, the Interpreter
can declare an ordered array of verbatim strings in `items` with one exact
`evidence` quote. Each item must have a unique placement in sequence within
that quote. Agent records the item offsets, preserves duplicates and source
scope, and passes the array through plan binding. The scientific consumer
decides whether repeated values are valid. Ambiguous placements enter the
existing parameter clarification flow. Explicit JSON arrays keep their JSON
types. A single exact string and structured form submissions remain supported.

## Reusing scientific objects in a Session

AI Research shows concise Session file and verified result descriptions alongside
the tool overview. The model identifies the relevant tools, files and results.
The planning decision receives their definitions and the selected scientific
details together. A shared inspection request can also ask for more information.
Current uploads, explicit selections and previous use are separate facts.

Select files by their offered references and prior products by their originating
Run and verified step. Operations can consume part of a group and mix uploaded
and generated inputs in the requested order. Reading an older product requires
no switch. Each producing Run keeps its own outputs. A completed upstream step
remains accessible when later work fails or is cancelled. The Session stores
the result links. The Run and actual artifacts supply the scientific facts.

A dataset's confirmed species, assembly, and measurement apply to its exact
recorded source. The model publication supplies its method and preprocessing
identity. A new dataset needs its own applicable evidence. An explicit
correction applies to the identified source in later work. Confirmed
declarations remain available even if the task that requested them fails.
Training settings stay with their training operation. Native Functions continue
to consume their explicitly supplied operands.

## The current task

The Session stores tasks and an active task identifier. Each task has an
objective, a version, operations and requested products. A step ID is stable
within that task. A Run ID and step ID identify an execution. Use the original
Session result handle for an accepted object. Files use the handle derived from
their resource ID. Changing order leaves these references intact.

A new plan supplies operations once. To edit a task, the model identifies
the task and supplies additions, changes to specific ports, removals and
any requested ordering and product changes. Use `kind=keywords` on the `kwargs` port with a JSON map to change
individual native keywords. Use `kind=json` to replace the whole map,
including when withdrawing a keyword. A grounded `set_arguments`
decision can directly change a pending operation. Submitted operations retain
their Run links. Additional calculations need fresh IDs. A structured edit
of a prior execution binds the recorded arguments in a new execution.

Historical values are source selections on specific target ports. A
`parameter` names the earlier result and argument. An `observation`
names a recorded observation choice or an exact `obs.` field on that
result. These references supply values only. The operation selects its data
separately. Native keyword maps retain their package and function scope.
A model-defined `collection` addresses the consuming argument and names
the selected model or awaits that model selection. The model adapter checks
identity, membership, order and any requested count.

The current task is sufficient to recover pending choices. A question captures
its applicable operation, argument, optional member and available choices.
A structured answer identifies the original question and updates that argument.
After another task runs, the question still addresses its own task if it
remains current there. The Session store checks generation and task version
at publication. A competing
answer cannot silently replace a newer selection. Language that changes
the scientific request still goes to the interpreter.

## Executing operations

The task holds the scientific plan. The model chooses tools, input ports,
settings, data and control dependencies, and requested products. Applying a
change by operation ID releases the displaced binding before any file check.
No earlier conversation needs to be replayed to find the current settings.

`resolve_call` binds one operation using its Registry entry. Ordered input
positions survive binding. A current producer supplies an output reference.
A verified earlier producer supplies an accepted output binding. Only a
registered identity-preserving port can refer back to the original input.
The selected tool can report missing values or eligible choices. Omitted
optional parameters keep their native defaults. An installed reference can be
offered as a single choice. A dependency already identified by a selected
publication can be resolved by that identity.

A question, a damaged file or a rejected call blocks that operation and its
dependents. An independent operation can run in the same turn. The Executor
preflights the executable subset before reservation. A failure naming one
call can narrow that subset before any scientific work begins. After
reservation the Run owns execution, verification and checkpoints. Recovery
uses those records. Retrying a failed calculation requires an explicit request.

A parameter edit of an accepted result starts a new task from its recorded
calls. The task's recorded dependencies connect successful consumers across
Runs, including a consumer that waited for clarification. Each copied operation
retains its original Run and step identity. Only a matching changed producer
becomes a dependency of the new execution. Other accepted products keep their
bindings. Recorded collection positions keep uploaded and published operands
in the order used by the accepted call. Fused native steps that lack
independent outputs stay together.
The same call resolver handles the resulting operations. An earlier result
retains its original identity and URL.

A task records which operations were submitted, their outcomes and result
handles. Inspect the Run for actual arguments, errors, verified outputs and
checkpoints. Inspect the Interaction for what the researcher saw, including
old questions and the evidence behind each answer. Historical display records
can predate direct task storage. Reading them does not create a task.

## History and Native Functions

Historical scientific records and displays remain readable. The current
task stores the operation settings and missing arguments. An accepted
execution keeps the actual submitted arguments and verified outputs.
An explicit response retry uses saved evidence and leaves execution alone.

Native Functions supplies a structured operation without a provider call.
It shares call resolution, submission, execution, recording and downloads.
The package owns parameter validity. The Session keeps a separate task ID for
this call so conversational focus does not change.

See the [implementation and acceptance report](../../../agent-data/acceptance/general-scientific-binding-2026-11-11/REPORT.md)
for representative tests, real Firefox/official-provider execution, startup failures,
actual downloads, preserved historical identities and remaining limits.

The [combined closeout](../../../agent-data/acceptance/dual-mode-binding-closeout-2026-11-11/REPORT.md)
records the subsequent qualitative Firefox check and Git closeout. Contextual
controls can read the exact selected Revision through the existing result-parameter
endpoint to show a uniquely matching recorded upstream setting. That display never
changes the submitted value or selects an execution step.

## Bounded clustering selection

Explicit ASW selection invokes the scientific scan inside the chosen clustering
implementation. Ordinary omission preserves native defaults. If the native
method has no default, obtain the missing setting before invocation.

If ASW cannot recommend a required epiScanpy kmeans/hc count, its scientific Run
remains failed with retained diagnostics. The Interaction captures the same scoped
`kwargs.num_clusters` question used for missing native defaults. Admitted intent
and failed Run/SessionTurn identities remain immutable. A structured numeric answer
uses the recorded operation and accepted input references, with a new Run and
direct native count binding; no provider chooses the value or repeats planning.

Selected effective parameters are ordinary accepted result values. Result edits
pin these before applying changes, preserving exact step/source scope, Revision
continuation and unaffected upstream reuse. An internal clustering metric alone
cannot establish a universal biological optimum. Native Functions remains
unoptimized. The [acceptance report](../../../agent-data/acceptance/scientific-clustering-parameter-selection-2026-11-11/REPORT.md)
separates real native science, scripted planning, focused tests and limitations.

## Interpreter context and ordinary clarification

The interpreter receives concise descriptions from the Registry alongside
the conversation, current task, available objects, results and resources.
Selected definitions and requested details support the next decision.
Structured settings identify their target step, function and argument.
The application applies the supplied value directly. A literal quoted in a
new decision is grounded against that turn before waiting on dependencies.

The current response schema specializes the existing proposal grammar to captured
source, result, candidate, resource and question offers. Parameter clarification
choices come only from a current parameter question, not the entire Registry.
Large exact offer sets use lossless finite membership patterns to stay within the
provider's global enum budget. Independent admission still checks associations,
source bytes, question scope/version, grounding and accepted authority.

An unspecified operation can remain `clarify/ambiguous_subject` without creating a
Task. Recent ordinary clarification utterances and actual saved questions are read
through the existing immutable previous-turn link. Each scientific operation
requires its own explicit source selections.
Failed interpretation retains the user's utterance without granting accepted
intent. A precise follow-up can update the current operation. An unrelated
objective receives its own task and explicit source bindings.
Terminal invalid interpretation is saved truthfully without a model retry. Its
structured error remains visible without a language-specific fallback. Saved
historical displays stay exact.
Native Functions and structured result edits can create operations without a model call.


## Sources, options and conversational delivery

The operation argument identifies the selected object. Keep source bytes,
accepted outputs, consumer ports and question versions exact. An attachment
catalog alone grants no selection. When the user uploads a file in response to
an operand question, bind its registration to the requested argument.

The common question contract offers shallow, private-name-filtered source fields
from the selected consumer's source and registered axis. Existing production
observation parameters use `obs`. The contract also represents `var` fields and
scalar `uns` keys when a consumer explicitly registers that applicability;
nested metadata is not an arbitrary scientific option. Current parameters without
that Registry metadata retain their existing declaration/clarification behavior.
Field names confer no biological identity or preference, even when only one field
is offered. Preparation can display bounded observed category counts without
loading the scientific matrix. A reference choice used in the exact accepted
analysis lineage can be shown first when it is still present on the selected
source. An explicit request binds the exact column name. In a field choice,
an axis prefix in the display caption is separate from the underlying value
and the source pin. Presentation follows the effective UI locale while saved
historical questions and scientific identifiers retain their original text.

Clustering evaluation accepts selected predicted and reference label columns
from one H5AD or from separate H5ADs with unique, identical ordered cell IDs.
The selected columns must be distinct in a shared file. Native invocation
provenance is recorded when available. A grouping from an unresolved Agent
target-count search still requires an accepted candidate. If reference category
count guided the clustering search, agreement describes the fixed grouping
conditional on that target.

The Results summary displays the semantic selection of accepted facts with a
shared fallback. It applies locale-aware display precision to counts, metrics
and proportions without changing stored values. Figures retain their
inspection controls. Technical reports are available in Downloads.

Reference-dependent Gene Activity preparation observes conventional H5AD assembly
claims (`uns.assembly`, `var.genome`, `uns.source.assembly/reference`) without
reading X. Observations retain their exact source hash, origin and completeness;
they are dataset-supplied claims, not independent certification. A valid researcher
assembly can supply an unknown fact. Conflicting positive claims, including
same-lineage raw declarations, cannot be silently replaced. Unknown assembly does
not match an installed GTF merely because its species is human. Reference label
equivalence still requires the resource owner's exact qualified FASTA, FAI and
ordered-contig identity evidence. Supplied GTF paths/hashes and explicit resource
choices undergo the same applicability and integrity checks. Unrelated operations
and Native Functions retain their own existing prerequisites; mapping a sequence
source can legitimately select its reference without a preexisting coordinate
assembly. When a selected data dependency actually descends from Chromap mapping,
the exact planned FASTA input and its qualified FAI association can establish the
downstream assembly. This is recorded as planned reference provenance, not a
completed mapping or a rewritten FASTQ declaration. Saved executions retain
the reference identities and provenance used during that invocation.

Ordinary conversational scientific completion uses the existing grounded response
and review owners, including when the Interpreter returned an empty delivery list
or the researcher requested a result file. The explicit `files_only` delivery
intention suppresses explanatory prose. Response generation receives the current
utterance, relevant conversation and explicit language instructions, while
scientific identifiers remain exact. The existing Interpreter can record the
presentation language with its decision. New requests inherit the last resolved
conversation language while their own language is being resolved. Explicit
language switches take effect when resolved, and value-only continuations
retain the conversation language. Web controls support English and Chinese,
with English wording as the fallback for other languages. Deterministic
actions, resume and status need no extra completion. Clarification and failure
explanations use the same response owner. Previously saved presentations remain
immutable.

The [SPP-1F report](../../../agent-data/acceptance/scientific-plan-preparation/spp-1f-2026-11-17/REPORT.md)
records bounded offline checks and independent review. It does not establish
final SPP-1 live acceptance or authorize Git publication.

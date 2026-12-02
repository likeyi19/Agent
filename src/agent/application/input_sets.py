"""Existing operator InputSet declarations shared by HTTP and dialogue admission."""
from collections.abc import Mapping
from dataclasses import dataclass
import json
import re
from agent.schemas.orchestration import _serialize, freeze_json_mapping
from .session_state import digest
from .local_resources import ResourceConfigurationError

WebConfigurationError = ResourceConfigurationError
_IDENTIFIER = re.compile(r"^[a-z][a-z0-9_-]{0,63}$")

def _label(value):
    if (type(value) is not str or not value.strip() or len(value) > 512
            or any(not c.isprintable() for c in value)):
        raise WebConfigurationError("Display labels must be nonempty printable text.")
    return value


@dataclass(frozen=True)
class ScientificInputSet:
    """One explicit operator-admitted structured science input mapping."""

    input_set_id: str
    label: str
    execution_inputs: Mapping[str, object]
    h5ad_companion: bool = False
    fragments_companion: bool = False
    fragments_default: bool = False
    bam_companion: bool = False
    bam_default: bool = False
    fastq_companion: bool = False
    fastq_default: bool = False
    fastq_whitelist: Mapping[str, object] | None = None

    def __post_init__(self):
        if type(self.input_set_id) is not str or not _IDENTIFIER.fullmatch(self.input_set_id):
            raise WebConfigurationError("Input-set identifiers must be safe lowercase identifiers.")
        _label(self.label)
        if type(self.h5ad_companion) is not bool:
            raise WebConfigurationError("H5AD companion designation must be boolean.")
        if type(self.fragments_companion) is not bool or type(self.fragments_default) is not bool:
            raise WebConfigurationError("Fragments companion and default designations must be boolean.")
        if type(self.bam_companion) is not bool or type(self.bam_default) is not bool:
            raise WebConfigurationError("BAM companion and default designations must be boolean.")
        if type(self.fastq_companion) is not bool or type(self.fastq_default) is not bool:
            raise WebConfigurationError("FASTQ companion and default designations must be boolean.")
        if sum((self.h5ad_companion, self.fragments_companion, self.bam_companion,
                self.fastq_companion)) > 1:
            raise WebConfigurationError("An input set must have one explicit scientific companion role.")
        if self.fragments_default and not self.fragments_companion:
            raise WebConfigurationError("A fragments default must designate a fragments companion.")
        if self.bam_default and not self.bam_companion:
            raise WebConfigurationError("A BAM default must designate a BAM companion.")
        if self.fastq_default and not self.fastq_companion:
            raise WebConfigurationError("A FASTQ default must designate a FASTQ companion.")
        if self.fastq_whitelist is not None:
            from agent.tools.data.scatac_library_context import _whitelist
            if not self.fastq_companion or {'library_context_path', 'library_context_sha256'}.intersection(self.execution_inputs):
                raise WebConfigurationError('Reusable FASTQ resources cannot carry a source-specific context.')
            try:
                _whitelist(_serialize(self.fastq_whitelist))
                object.__setattr__(self, 'fastq_whitelist', freeze_json_mapping(self.fastq_whitelist, 'fastq_whitelist'))
            except (ValueError, TypeError) as exc:
                raise WebConfigurationError('Invalid pinned FASTQ whitelist identity.') from exc
        from .interactive import _inputs
        try:
            if not isinstance(self.execution_inputs, Mapping):
                raise TypeError("Input-set structured inputs must be a mapping.")
            inputs = _inputs(self.execution_inputs)
            if self.h5ad_companion and {"checkpoint_path", "expected_resource_identity"}.intersection(inputs):
                raise ValueError("Qualified resources must use the separate resource selection.")
            if self.fragments_companion and {"source_path", "source_sha256", "source_index_path",
                                              "source_index_sha256"}.intersection(inputs):
                raise ValueError("Fragments source identities must come from the selected registration.")
            if self.bam_companion and {"source_path", "source_sha256", "raw_input_paths",
                                      "source_index_path", "source_index_sha256"}.intersection(inputs):
                raise ValueError("BAM source identities must come from the selected registration.")
            if self.fastq_companion and {"source_path", "source_sha256", "raw_input_paths",
                    "source_index_path", "source_index_sha256", "raw_assay", "fastq_layout"}.intersection(inputs):
                raise ValueError("FASTQ source, assay and layout declarations must come from the completed library.")
            if len(json.dumps(inputs, allow_nan=False).encode("utf-8")) > 65_536:
                raise ValueError("Input-set mapping exceeds the submission bound.")
            object.__setattr__(self, "execution_inputs", freeze_json_mapping(inputs, "execution_inputs"))
        except (ValueError, TypeError, RecursionError) as exc:
            raise WebConfigurationError("Input-set structured inputs are invalid.") from exc

    def choice(self):
        """Client-safe metadata; deliberately contains no scientific paths."""
        choice = {"input_set_id": self.input_set_id, "display_label": self.label}
        if self.h5ad_companion:
            choice["h5ad_companion"] = True
        if self.fragments_companion:
            choice["fragments_companion"] = True
        if self.fragments_default:
            choice["fragments_default"] = True
        if self.bam_companion:
            choice["bam_companion"] = True
        if self.bam_default:
            choice["bam_default"] = True
        if self.fastq_companion:
            choice["fastq_companion"] = True
        if self.fastq_default:
            choice["fastq_default"] = True
        return choice

    def inputs(self):
        """Return a fresh mapping suitable for the existing submit contract."""
        return _serialize(self.execution_inputs)

    def definition(self):
        # Preserve exact legacy choice/catalog digests when this extension is absent.
        return {name: _serialize(getattr(self, name)) for name in self.__dataclass_fields__
                if name != 'fastq_whitelist' or self.fastq_whitelist is not None}

    def resource_choice(self):
        """Return exact operator choice identity, separate from scientific inputs.

        The definition digest captures all declarations and selection policy. It
        records a configured choice and does not qualify that choice scientifically.
        """
        definition = self.definition()
        return dict(input_set_id=self.input_set_id, definition_sha256=digest(definition))




def captured_models(sessions, state):
    """Project exact captured outputs; never discover another Session's models."""
    from agent.orchestration.verification_authority import _accepted_step
    if state.active_revision_id is None:
        return ()
    revisions={r.revision_id:r for r in state.revisions}
    choices={};revision=revisions[state.active_revision_id];distance=0
    while revision is not None:
        sessions._validate_revision(revision)
        for output in revision.outputs:
            run=sessions._application.run_store.load(output.run_id)
            steps={s.step_id:s for s in run.steps}
            planned={s.step_id:s for s in run.plan.steps}
            pending=[output.step_id];seen=set()
            while pending:
                step_id=pending.pop()
                if step_id in seen: continue
                seen.add(step_id);step=steps[step_id]
                pending.extend(planned[step_id].depends_on)
                if step.tool_name in ('fine_tune_foundation_model','train_cell_type_classifier','train_imputation_model','integrate_reference_data','train_osp_model', 'train_pt_model'):
                    _accepted_step(sessions._application.run_store, output.run_id, step_id)
                    values = dict(trained_model_path=step.result['manifest_path'],
                                  trained_model_sha256=step.result['manifest_sha256'])
                elif step.tool_name in ('simulate_ccre_knockout','build_cell_state_reference','extract_cell_embeddings','predict_cell_types','impute_accessibility','predict_osp_response', 'predict_pt_response') and step.resolved_arguments.get('trained_model_path'):
                    _accepted_step(sessions._application.run_store, output.run_id, step_id)
                    values = {k:step.resolved_arguments[k] for k in ('trained_model_path','trained_model_sha256')}
                elif step.tool_name in ('adapt_epizoo_species','posttrain_epizoo_model'):
                    _accepted_step(sessions._application.run_store,output.run_id,step_id)
                    values=dict(target_model_manifest_path=step.result['manifest_path'],
                        target_model_manifest_sha256=step.result['manifest_sha256'],
                        target_model_source_run_id=output.run_id,target_model_source_step_id=step_id)
                elif step.tool_name=='epizoo_embed_cells' and all(step.resolved_arguments.get(k) for k in
                        ('target_model_manifest_path','target_model_manifest_sha256','target_model_source_run_id','target_model_source_step_id')):
                    _accepted_step(sessions._application.run_store,output.run_id,step_id)
                    values={k:step.resolved_arguments[k] for k in ('target_model_manifest_path',
                        'target_model_manifest_sha256','target_model_source_run_id','target_model_source_step_id')}
                else: continue
                identity='captured-model-'+digest(values)[:40]
                if identity in choices: continue
                if 'trained_model_path' not in values:
                    values.update(captured_revision_id=revision.revision_id,captured_model_distance=distance)
                title = ('Model from accepted result '+str(revision.revision_id[:12])+' ('+step.tool_name+')')
                if step.tool_name == 'integrate_reference_data':
                    title = (f"RDI model and integrated reference · {step.result['n_cells']} cells · "
                             f"publication {values['trained_model_sha256'][:12]}")
                choices[identity]=ScientificInputSet(identity,title,values,h5ad_companion=True)
        revision=revisions.get(revision.parent_revision_id);distance+=1
    return tuple(choices.values())

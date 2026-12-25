"""Existing operator InputSet declarations shared by HTTP and dialogue admission."""
from collections.abc import Mapping
from dataclasses import dataclass
import re
from agent.schemas.orchestration import _serialize, freeze_json_mapping
from .session_state import digest
from .local_resources import ResourceConfigurationError

WebConfigurationError = ResourceConfigurationError
_IDENTIFIER = re.compile(r"^[a-z][a-z0-9_-]{0,63}$")

def _label(value):
    if (type(value) is not str or not value.strip()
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
        # Preserve operator metadata in recorded definitions, without choosing
        # a consumer or limiting the same resource to one kind of upload.
        for name in self.__dataclass_fields__:
            if name.endswith(('_default', '_companion')) and type(getattr(self, name)) is not bool:
                raise WebConfigurationError("Invalid operator designation.")
        if self.fastq_whitelist is not None:
            from agent.tools.data.scatac_library_context import _whitelist
            if {'library_context_path', 'library_context_sha256'}.intersection(self.execution_inputs):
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
            if (self.fragments_companion or self.bam_companion or self.fastq_companion) and {
                    "source_path", "source_sha256", "source_index_path", "source_index_sha256",
                    "raw_input_paths", "raw_assay", "fastq_layout"}.intersection(inputs):
                raise ValueError("Source identity and layout belong to the selected registration.")
            object.__setattr__(self, "execution_inputs", freeze_json_mapping(inputs, "execution_inputs"))
        except (ValueError, TypeError, RecursionError) as exc:
            raise WebConfigurationError("Input-set structured inputs are invalid.") from exc

    def choice(self):
        """Client-safe metadata; deliberately contains no scientific paths."""
        return {"input_set_id": self.input_set_id, "display_label": self.label}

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

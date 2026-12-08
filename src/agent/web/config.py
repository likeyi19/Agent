"""Operator-owned composition for the thin local HTTP application.

Profiles use the existing immutable planning factory registry. Named input sets
are deployment configuration: browsers receive labels and identifiers only.
Credentials are read by the existing provider adapters from server environment.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import json
from pathlib import Path
import re
from types import MappingProxyType

from agent.application import InteractiveAgentApplication
from agent.application.input_sets import ScientificInputSet, _label
from agent.application.local_resources import ResourceConfigurationError
from agent.application.workspace import ManagedWorkspace, ApplicationWorkspaceError
from agent.application.uploads import DEFAULT_UPLOAD_BYTES, validate_upload_limit
from agent.orchestration import PlanningModelProfile
from agent.providers import PlanningModelFactoryRegistry, build_default_planning_model_factory_registry


_CONFIGURATION_BYTES = 1_048_576
_IDENTIFIER = re.compile(r"^[a-z][a-z0-9_-]{0,63}$")


# Preserve the established import and exception contract while resource
# declarations are reusable by the transport-independent application.
WebConfigurationError = ResourceConfigurationError


@dataclass(frozen=True)
class WebConfiguration:
    workspace_root: Path
    model_profiles: tuple[PlanningModelProfile, ...]
    default_profile_id: str | None
    display_labels: Mapping[str, str] = field(default_factory=dict)
    input_sets: tuple[ScientificInputSet, ...] = ()
    upload_root: Path | None = None
    upload_max_bytes: int = DEFAULT_UPLOAD_BYTES
    upload_max_concurrent: int = 2
    scientific_resource_root: Path | None = None

    def __post_init__(self):
        if not isinstance(self.workspace_root, (str, Path)) or not str(self.workspace_root).strip():
            raise WebConfigurationError("A server workspace is required.")
        # Preserve a final symlink for the existing ManagedWorkspace rejection;
        # resolving it here would erase a deployment safety check owned there.
        object.__setattr__(self, "workspace_root", Path(self.workspace_root).expanduser().absolute())
        profiles = self.model_profiles
        if (type(profiles) is not tuple or not 0 <= len(profiles) <= 64
                or any(not isinstance(p, PlanningModelProfile) for p in profiles)
                or len({p.profile_id for p in profiles}) != len(profiles)):
            raise WebConfigurationError("Profiles must be a bounded unique tuple of existing model profiles.")
        default = next((p for p in profiles if p.profile_id == self.default_profile_id), None)
        if profiles and (default is None or not default.enabled or not default.supports_structured_output) or not profiles and self.default_profile_id is not None:
            raise WebConfigurationError("The default profile must be enabled and support structured output.")
        if not isinstance(self.display_labels, Mapping):
            raise WebConfigurationError("Profile labels must be a mapping.")
        labels = dict(self.display_labels)
        if set(labels) - {p.profile_id for p in profiles}:
            raise WebConfigurationError("Profile labels reference an unconfigured profile.")
        for label in labels.values():
            _label(label)
        object.__setattr__(self, "display_labels", MappingProxyType(labels))
        if (type(self.input_sets) is not tuple or len(self.input_sets) > 64
                or any(not isinstance(s, ScientificInputSet) for s in self.input_sets)
                or len({s.input_set_id for s in self.input_sets}) != len(self.input_sets)):
            raise WebConfigurationError("Input sets must have bounded unique identities.")
        for item in self.input_sets:
            keys = set(item.inputs())
            if (keys in ({'annotation_spec_path', 'annotation_spec_sha256'},
                         {'qc_reference_manifest_path', 'qc_reference_manifest_sha256'})
                    or {'qualified_genome', 'library_genome'}.intersection(keys)):
                raise WebConfigurationError('Install common references in ScientificResourceLibrary; input sets describe task bindings.')
        try:
            validate_upload_limit(self.upload_max_bytes)
        except ValueError as exc:
            raise WebConfigurationError(str(exc)) from exc
        if type(self.upload_max_concurrent) is not int or not 1 <= self.upload_max_concurrent <= 4:
            raise WebConfigurationError("Concurrent attachments must be between one and four.")
        if self.scientific_resource_root is not None:
            root = Path(self.scientific_resource_root).expanduser().absolute()
            if root.is_relative_to(self.workspace_root) or self.workspace_root.is_relative_to(root):
                raise WebConfigurationError("The scientific library must be separate from task storage.")
            object.__setattr__(self, "scientific_resource_root", root)
        if self.upload_root is not None:
            if not isinstance(self.upload_root, (str, Path)) or not str(self.upload_root).strip():
                raise WebConfigurationError("An attachment root must be a workspace directory.")
            root = Path(self.upload_root).expanduser()
            if '..' in root.parts:
                raise WebConfigurationError("The attachment root must not contain parent traversal.")
            if not root.is_absolute():
                root = self.workspace_root / root
            root = root.absolute()
            if root == self.workspace_root or not root.is_relative_to(self.workspace_root):
                raise WebConfigurationError("The attachment root must be contained below the workspace.")
            object.__setattr__(self, 'upload_root', root)


def _pairs(items):
    result = {}
    for key, value in items:
        if key in result:
            raise WebConfigurationError("Operator JSON contains duplicate keys.")
        result[key] = value
    return result


def _reject_constant(value):
    raise WebConfigurationError("Operator JSON contains a non-finite number.")


def load_web_configuration(path):
    """Load strict JSON. Relative workspace paths resolve beside the config file.

    Scientific input paths are preserved exactly as declared by the operator;
    this loader does not infer or silently repair scientific input locations.
    """
    try:
        path = Path(path).expanduser().resolve()
        with path.open("rb") as stream:
            content = stream.read(_CONFIGURATION_BYTES + 1)
        if len(content) > _CONFIGURATION_BYTES:
            raise WebConfigurationError("Operator configuration exceeds one MiB.")
        value = json.loads(content.decode("utf-8"), object_pairs_hook=_pairs, parse_constant=_reject_constant)
        if isinstance(value, dict) and 'epizoo_resources' in value:
            raise WebConfigurationError('Inline EpiZoo catalogs are retired. Install models in ScientificResourceLibrary and configure scientific_resource_root.')
        allowed = {"workspace_root", "model_profiles", "default_profile_id", "input_sets",
                   "upload_root", "upload_max_bytes", "upload_max_concurrent", "scientific_resource_root"}
        required = {"workspace_root"}
        if type(value) is not dict or set(value) - allowed or required - set(value):
            raise WebConfigurationError("Operator configuration fields are invalid.")
        workspace = value["workspace_root"]
        if type(workspace) is not str or not workspace.strip():
            raise WebConfigurationError("A server workspace path is required.")
        workspace = Path(workspace).expanduser()
        if not workspace.is_absolute():
            workspace = path.parent / workspace
        profile_values = value.get("model_profiles", [])
        if type(profile_values) is not list or not 0 <= len(profile_values) <= 64:
            raise WebConfigurationError("Operator model profiles must be a bounded list.")
        profiles, labels = [], {}
        profile_keys = {"profile_id", "provider_id", "model_id", "enabled", "supports_structured_output",
                        "request_timeout_seconds", "display_label", "provider_max_price",
                        "reasoning_effort"}
        for item in profile_values:
            if type(item) is not dict or set(item) - profile_keys:
                raise WebConfigurationError("Operator profile fields are invalid.")
            values = {key: val for key, val in item.items() if key != "display_label"}
            profile = PlanningModelProfile(**values)
            profiles.append(profile)
            if "display_label" in item:
                labels[profile.profile_id] = _label(item["display_label"])
        input_values = value.get("input_sets", [])
        if type(input_values) is not list or len(input_values) > 64:
            raise WebConfigurationError("Operator input sets must be a bounded list.")
        input_sets = []
        for item in input_values:
            if (type(item) is not dict or set(item) - {"input_set_id", "label", "execution_inputs", "h5ad_companion",
                                                     "fragments_companion", "fragments_default",
                                                     "bam_companion", "bam_default",
                                                     "fastq_companion", "fastq_default", "fastq_whitelist"}
                    or {"input_set_id", "label", "execution_inputs"} - set(item)):
                raise WebConfigurationError("Operator input-set fields are invalid.")
            input_sets.append(ScientificInputSet(**item))
        library = value.get('scientific_resource_root')
        if library is not None:
            if type(library) is not str or not library.strip(): raise WebConfigurationError('A resource library path is required.')
            library = Path(library).expanduser()
            if not library.is_absolute(): library = path.parent / library
        return WebConfiguration(workspace, tuple(profiles), value.get("default_profile_id"), labels, tuple(input_sets),
            value.get('upload_root'), value.get('upload_max_bytes', DEFAULT_UPLOAD_BYTES),
            value.get('upload_max_concurrent', 2), library)
    except WebConfigurationError:
        raise
    except (ValueError, TypeError, OSError, UnicodeError, RecursionError) as exc:
        raise WebConfigurationError("Operator configuration could not be loaded safely.") from exc


def build_interactive_application(configuration, *, planning_model_factory_registry=None,
                                  registry=None, executor=None):
    """Compose the existing facade without constructing any provider client."""
    if not isinstance(configuration, WebConfiguration):
        raise WebConfigurationError("Expected WebConfiguration.")
    factory = (build_default_planning_model_factory_registry()
               if planning_model_factory_registry is None else planning_model_factory_registry)
    if not isinstance(factory, PlanningModelFactoryRegistry):
        raise WebConfigurationError("Expected the existing planning-model factory registry.")
    if any(p.enabled and p.supports_structured_output and p.provider_id not in factory.provider_ids
           for p in configuration.model_profiles):
        raise WebConfigurationError("An enabled model profile uses an unregistered provider.")
    approved_source_roots = ()
    if configuration.upload_root is not None:
        try:
            if configuration.upload_root != configuration.upload_root.resolve(strict=False):
                raise ValueError('Noncanonical attachment root.')
            workspace = ManagedWorkspace(configuration.workspace_root)
            # Walk the declared descendant using the existing workspace owner,
            # checking every parent before a registration can approve this root.
            root = workspace.root
            for component in configuration.upload_root.relative_to(configuration.workspace_root).parts:
                root = workspace._ensure_directory(root / component)
            if root != root.resolve(strict=True):
                raise ValueError('Noncanonical attachment root.')
            approved_source_roots = (root,)
        except (ApplicationWorkspaceError, ValueError, OSError, RuntimeError) as exc:
            raise WebConfigurationError('The attachment root could not be initialized safely.') from exc
    return InteractiveAgentApplication(configuration.workspace_root,
        model_profiles=configuration.model_profiles, default_profile_id=configuration.default_profile_id,
        display_labels=configuration.display_labels, planning_model_factory_registry=factory,
        registry=registry, executor=executor, approved_source_roots=approved_source_roots,
        scientific_resource_root=configuration.scientific_resource_root)

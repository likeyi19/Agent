"""Local UI resources shared by Preparation and Web presentation."""
from collections import Counter
from functools import lru_cache
from importlib.resources import files
import json
import re


RESOURCE_ERROR_IDS = {
    'PT_GO_MISSING': 'error.ptGoMissing',
    'PT_GO_INVALID': 'error.ptGoInvalid',
    'PT_MODEL_INVALID': 'error.ptModelInvalid',
    'HGNC_RESOURCE_MISSING': 'error.hgncMissing',
    'HGNC_RESOURCE_AMBIGUOUS': 'error.hgncAmbiguous',
    'HGNC_RESOURCE_INVALID': 'error.hgncInvalid',
    'MULTI_INPUT_ROLE_INVALID': 'error.multiInputRoleInvalid',
    'MULTI_INPUT_SOURCE_MISMATCH': 'error.multiInputSourceMismatch',
    'LOCAL_RESOURCE_UNAVAILABLE': 'error.localResourceUnavailable',
    'LOCAL_RESOURCE_ACCESS_INVALID': 'error.localResourceAccessInvalid',
    'LOCAL_RESOURCE_INTEGRITY_INVALID': 'error.localResourceIntegrityInvalid',
    'LOCAL_RESOURCE_TYPE_UNSUPPORTED': 'error.localResourceTypeUnsupported',
    'LOCAL_RESOURCE_RECORD_INVALID': 'error.localResourceRecordInvalid',
    'LOCAL_RESOURCE_CONFLICT': 'error.localResourceConflict',
    'LOCAL_RESOURCE_BINDING_INVALID': 'error.localResourceBindingInvalid',
    'LOCAL_RESOURCE_CONSUMPTION_MISMATCH': 'error.localResourceConsumptionMismatch',
    'LOCAL_RESOURCE_OPERATION_UNSUPPORTED': 'error.localResourceOperationUnsupported',
    'LOCAL_RESOURCE_DECLARATION_REQUIRED': 'error.localResourceDeclarationRequired',
    'LOCAL_RESOURCE_DISCOVERY_LIMIT': 'error.localResourceDiscoveryLimit',
    'FRAGMENTS_SOURCE_REQUIRED': 'error.fragmentsSourceRequired',
    'FRAGMENTS_RESOURCE_REQUIRED': 'error.fragmentsResourceRequired',
    'FRAGMENTS_RESOURCE_AMBIGUOUS': 'error.fragmentsResourceAmbiguous',
    'FRAGMENTS_REFERENCE_REQUIRED': 'error.fragmentsReferenceRequired',
    'FRAGMENTS_PROFILE_REQUIRED': 'error.fragmentsProfileRequired',
    'FRAGMENTS_NAMESPACE_REQUIRED': 'error.fragmentsNamespaceRequired',
    'FRAGMENTS_SOURCE_MISMATCH': 'error.fragmentsSourceMismatch',
    'BAM_SOURCE_REQUIRED': 'error.bamSourceRequired',
    'BAM_RESOURCE_AMBIGUOUS': 'error.bamResourceAmbiguous',
    'BAM_LIBRARY_CONTEXT_REQUIRED': 'error.bamLibraryContextRequired',
    'BAM_REFERENCE_REQUIRED': 'error.bamReferenceRequired',
    'BAM_PROFILE_REQUIRED': 'error.bamProfileRequired',
    'BAM_SOURCE_MISMATCH': 'error.bamSourceMismatch',
    'FASTQ_SOURCE_REQUIRED': 'error.fastqSourceRequired',
    'FASTQ_COLLECTION_REQUIRED': 'error.fastqCollectionRequired',
    'FASTQ_COLLECTION_INVALID': 'error.fastqCollectionInvalid',
    'FASTQ_COLLECTION_INCOMPLETE': 'error.fastqCollectionIncomplete',
    'FASTQ_RESOURCE_AMBIGUOUS': 'error.fastqResourceAmbiguous',
    'FASTQ_LIBRARY_CONTEXT_REQUIRED': 'error.fastqLibraryContextRequired',
    'FASTQ_REFERENCE_REQUIRED': 'error.fastqReferenceRequired',
    'FASTQ_SOURCE_MISMATCH': 'error.fastqSourceMismatch',
    'H5AD_SPECIES_REQUIRED': 'error.h5adSpeciesRequired',
    'H5AD_SOURCE_MISMATCH': 'error.h5adSourceMismatch',
    'EPIZOO_RESOURCE_REQUIRED': 'error.epizooResourceRequired',
    'EPIZOO_RESOURCE_CONSUMPTION_MISMATCH': 'error.epizooResourceConsumptionMismatch',
}

DOWNLOAD_ERROR_IDS = {
    'MATRIX_DOWNLOAD_UNAVAILABLE': 'error.matrixUnavailable',
    'MATRIX_DOWNLOAD_LIMIT': 'error.matrixLimit',
    'MATRIX_DOWNLOAD_BUSY': 'error.downloadBusy',
    'SCIENTIFIC_DOWNLOAD_FAILED': 'error.filePreparationFailed',
    'SCIENTIFIC_DOWNLOAD_UNAVAILABLE': 'error.fileUnavailable',
    'SCIENTIFIC_DOWNLOAD_LIMIT': 'error.fileLimit',
    'MODEL_DOWNLOAD_LIMIT': 'error.modelLimit',
    'SCIENTIFIC_DOWNLOAD_BUSY': 'error.downloadBusy',
}

INTERACTIVE_ERROR_IDS = {
    'INTERACTIVE_INPUT_INVALID': 'error.invalidInput',
    'INTERACTIVE_SESSION_INVALID': 'error.invalidSession',
    'INTERACTIVE_SESSION_NOT_FOUND': 'error.missingSession',
    'INTERACTIVE_GENERATION_CONFLICT': 'error.changedSession',
    'INTERACTIVE_TURN_CONFLICT': 'error.turnConflict',
    'INTERACTIVE_REFERENCE_INVALID': 'error.missingReference',
    'INTERACTIVE_MODEL_UNAVAILABLE': 'error.modelUnavailable',
    'INTERACTIVE_OPERATION_ACTIVE': 'error.processing',
    'INTERACTIVE_PROCESSING_INTERRUPTED': 'error.processingInterrupted',
    'INTERACTIVE_APPLICATION_FAILED': 'error.applicationFailed',
    'INTERACTIVE_PRESENTATION_UNAVAILABLE': 'error.missingPresentation',
    'INTERACTIVE_ARTIFACT_UNAVAILABLE': 'error.missingArtifact',
    'INTERACTIVE_SCIENTIFIC_ARTIFACT_UNAVAILABLE': 'error.missingScientificFile',
    'PREPARATION_QUESTION_STALE': 'preparation.questionStale',
    'PREPARATION_CONTEXT_CHANGED': 'preparation.contextChanged',
}

PUBLIC_ERROR_IDS = {
    **{code: (identity,) for code, identity in RESOURCE_ERROR_IDS.items()},
    **{code: (identity,) for code, identity in DOWNLOAD_ERROR_IDS.items()},
    'UPLOAD_REQUEST_INVALID': ('error.uploadRequestInvalid',),
    'UPLOAD_TOO_LARGE': ('error.uploadTooLarge',),
    'UPLOAD_INTERRUPTED': ('error.uploadInterrupted',),
    'UPLOAD_CONFLICT': ('error.uploadConflict',),
    'UPLOAD_BUSY': ('error.uploadBusy',),
    'UPLOAD_STORAGE_INVALID': ('error.uploadStorageInvalid',),
    'UPLOAD_STORAGE_EXHAUSTED': ('error.uploadStorageExhausted',),
    'UPLOAD_STORAGE_LIMIT': ('error.uploadStorageLimit',),
    **{code: (identity,) for code, identity in INTERACTIVE_ERROR_IDS.items()},
    'INTERACTIVE_REFERENCE_INVALID': (INTERACTIVE_ERROR_IDS['INTERACTIVE_REFERENCE_INVALID'], 'error.savedEvidence'),
    'INTERACTIVE_APPLICATION_FAILED': (INTERACTIVE_ERROR_IDS['INTERACTIVE_APPLICATION_FAILED'], 'error.requestFailed'),
    'PREPARATION_INTERRUPTED': ('preparation.interrupted',),
    'PREPARATION_RESUME_UNAVAILABLE': ('preparation.resumeUnavailable',),
    'RESPONSE_UNAVAILABLE': ('error.unreadable',),
    'CONNECTION_UNAVAILABLE': ('error.unreachable',),
    'WEB_WORKERS_BUSY': ('error.workersBusy',),
    'WEB_REQUEST_INVALID': ('error.invalidHttp', 'error.sendJson', 'error.requestSize', 'error.httpOperation'),
    'INTERACTIVE_INTENT_BINDING_INVALID': ('error.intentBinding',),
    'WEB_ORIGIN_INVALID': ('error.sameOrigin',),
    'WEB_UPLOAD_UNAVAILABLE': ('error.attachmentsDisabled',),
    'WEB_UPLOAD_REQUEST_INVALID': ('error.uploadRequest', 'error.binaryStream', 'error.incompleteIndex'),
    'INVALID_ARGUMENT': ('error.scientificArgumentsInvalid',),
    'RUN_CANCELLED': ('error.runCancelled',),
    'EXECUTION_CANCELLED': ('error.stepCancelled',),
    'NATIVE_SCIENTIFIC_RUNTIME_UNAVAILABLE': ('error.nativeScientificRuntime',),
    'NATIVE_EXECUTION_UNAVAILABLE': ('error.nativeExecutionUnavailable',),
    'NATIVE_EXECUTION_BUSY': ('error.nativeExecutionBusy',),
    'NATIVE_EXECUTION_FAILED': ('error.nativeExecutionFailed',),
    'NATIVE_EXECUTION_TIMEOUT': ('error.nativeExecutionTimeout',),
    'EXACT_OT_FAILED': ('error.exactOtFailed',),
    'NATIVE_MEMORY_EXHAUSTED': ('error.nativeMemoryExhausted',),
    'PLANNING_PROVIDER_ERROR': ('error.providerFailure',),
    'PROVIDER_AUTHENTICATION_FAILED': ('error.providerAccess',),
    'PROVIDER_REQUEST_TOO_LARGE': ('error.providerSize',),
    'PROVIDER_RATE_LIMITED': ('error.providerRate',),
    'PROVIDER_TIMEOUT': ('error.providerTimeout',),
    'PLANNER_OUTPUT_INVALID': ('error.plannerOutput',),
    'PLANNED_FIGURE_UNAVAILABLE': ('error.plannedFigure',),
    'PROVIDER_CONNECTION_FAILED': ('error.providerConnection',),
    'PROVIDER_UNAVAILABLE': ('error.providerUnavailable',),
    'PROVIDER_QUOTA_EXCEEDED': ('error.providerQuota',),
    'PROVIDER_INVALID_REQUEST': ('error.providerRequest',),
    'PROVIDER_SCHEMA_INVALID': ('error.providerSchema',),
    'PROVIDER_COMPLETION_INCOMPLETE': ('error.providerIncomplete',),
    'PROVIDER_OUTPUT_MISSING': ('error.providerMissing',),
    'PROVIDER_REFUSED': ('error.providerRefused',),
    'PLANNING_INTERRUPTED_BEFORE_PLAN_AVAILABLE': ('error.planningInterrupted',),
    'REFERENCE_ARTIFACT_UNAVAILABLE': ('error.referenceQualification',),
    'REFERENCE_BED_INVALID': ('error.referenceQualification',),
    'REFERENCE_CONTRACT_INVALID': ('error.referenceQualification',),
    'REFERENCE_DIGEST_MISMATCH': ('error.referenceQualification',),
    'REFERENCE_EXPECTATION_MISMATCH': ('error.referenceQualification',),
    'REFERENCE_FAI_INVALID': ('error.referenceQualification',),
    'REFERENCE_JSON_INVALID': ('error.referenceQualification',),
    'REFERENCE_OUTPUT_CONFLICT': ('error.referenceQualification',),
    'REFERENCE_PUBLICATION_FAILED': ('error.referenceQualification',),
    'REFERENCE_SOURCE_CHANGED': ('error.referenceQualification',),
    'REFERENCE_SOURCE_INVALID': ('error.referenceQualification',),
    'REFERENCE_SOURCE_UNAVAILABLE': ('error.referenceQualification',),
}


# Embedded by the browser asset generator as well. Explicit script wins.
CATALOG_ALIASES = {
    'zh-CN': r'zh(?:-Hans(?:-[a-z]{2}|-[0-9]{3})?|-CN|-SG)?',
    'zh-TW': r'zh(?:-Hant(?:-[a-z]{2}|-[0-9]{3})?|-TW|-HK|-MO)',
}
# A matching prefix consists of language, optional script, and optional region.
# Variants and extensions can qualify that prefix but cannot choose a catalog.
LOCALE_TAG = (r'([a-z]{2,8}(?:-[a-z]{4})?(?:-[a-z]{2}|-[0-9]{3})?)'
              r'((?:-(?:[a-z0-9]{5,8}|[0-9][a-z0-9]{3}))*)'
              r'((?:-[0-9a-wy-z](?:-[a-z0-9]{2,8})+)*)'
              r'(?:-x(?:-[a-z0-9]{1,8})+)?')
SLOT = re.compile(r'\{([a-zA-Z][a-zA-Z0-9_]*)\}')
TAG = re.compile(r'</?[A-Za-z][^<>]*>')


@lru_cache(maxsize=1)
def catalog_names():
    return tuple(sorted(p.name[:-5] for p in files(__package__).iterdir()
                        if p.name.endswith('.json') and p.name.count('.') == 1))


def matching_prefix(language):
    tag = re.fullmatch(LOCALE_TAG, language, re.I | re.ASCII) if isinstance(language, str) else None
    if not tag:
        return None
    variants = tag[2].lower().split('-')[1:]
    extensions = [part for part in tag[3].lower().split('-') if len(part) == 1]
    if len(set(variants)) != len(variants) or len(set(extensions)) != len(extensions):
        return None
    return tag[1]


def resolve_locale(language, previous=None):
    if not isinstance(language, str) or not language or language.lower() == 'und':
        return previous if previous in catalog_names() else 'en'
    for name in catalog_names():
        if name.lower() == language.lower():
            return name
    prefix = matching_prefix(language)
    if not prefix:
        return 'en'
    for name in catalog_names():
        if name.lower() == prefix.lower():
            return name
    for name, pattern in CATALOG_ALIASES.items():
        if name in catalog_names() and re.fullmatch(pattern, prefix, re.I | re.ASCII):
            return name
    base = language.lower().split('-')[0]
    return base if base in catalog_names() else 'en'


@lru_cache(maxsize=None)
def _catalog(locale):
    data = json.loads(files(__package__).joinpath(locale + '.json').read_text(encoding='utf-8'))
    return data if locale == 'en' else data['messages']


@lru_cache(maxsize=None)
def glossary(locale):
    return json.loads(files(__package__).joinpath(locale + '.glossary.json').read_text(encoding='utf-8'))


@lru_cache(maxsize=None)
def protected_pattern(locale):
    tokens = glossary(locale)['protected']
    if not tokens:
        return r'(?!)'
    return r'(?<![A-Za-z0-9_])(?:' + '|'.join(map(re.escape, tokens)) + r')(?![A-Za-z0-9_])'


@lru_cache(maxsize=1024)
def _template(locale, identity):
    source = _catalog('en')[identity]
    if locale == 'en':
        return source
    try:
        value = _catalog(locale).get(identity)
        terms = glossary(locale)['terms']
        protected = re.compile(protected_pattern(locale))
    except (OSError, ValueError, AttributeError, KeyError, TypeError):
        return source
    if (isinstance(value, str) and value.strip() and not re.search('[{}]', SLOT.sub('', value))
            and Counter(SLOT.findall(source)) == Counter(SLOT.findall(value))
            and TAG.findall(source) == TAG.findall(value)
            and all(term in value for pattern, term in terms.items()
                    if re.search(pattern, source, re.I | re.ASCII))):
        counts = Counter(protected.findall(value))
        if all(counts[token] == count for token, count in Counter(protected.findall(source)).items()):
            return value
    return source


def message(language, identity, **slots):
    return _template(resolve_locale(language), identity).format_map(slots)


def task_message_id(tool):
    identity = 'task.' + re.sub(r'_([a-z])', lambda m: m[1].upper(), tool.lower())
    return identity if identity in _catalog('en') else None


def task_message(language, tool):
    return message(language, task_message_id(tool) or 'task.analysis')


def localized_public_error(language, code, description):
    """Return catalog prose only for a complete, recognized wire description."""
    for identity in PUBLIC_ERROR_IDS.get(code, ()):
        if message('en', identity) == description:
            return message(language, identity)
    if code == 'NATIVE_SCIENTIFIC_RUNTIME_UNAVAILABLE' and isinstance(description, str):
        identity = 'error.nativeScientificRuntimeNamed'
        prefix, suffix = _catalog('en')[identity].split('{runtime}')
        match = re.fullmatch(re.escape(prefix) + r'([a-zA-Z][a-zA-Z0-9]{0,31} [0-9]{1,4}(?:\.[0-9]{1,4}){1,3})'
                             + re.escape(suffix), description)
        if match:
            return message(language, identity, runtime=match[1])
    if code == 'UPLOAD_TOO_LARGE' and isinstance(description, str):
        identity = 'error.uploadTooLargeDetailed'
        prefix, suffix = _catalog('en')[identity].split('{max_bytes}')
        match = re.fullmatch(re.escape(prefix) + r'([1-9][0-9]*)' + re.escape(suffix), description)
        if match:
            return message(language, identity, max_bytes=match[1])
    return None

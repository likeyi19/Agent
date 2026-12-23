"""Existing native completion/publication lifecycle shared by compatible owners.

No scientific replay or new authority: exact manifests, completion and file
closures are admitted by the existing VerificationContext and RunStore hooks.
"""
from pathlib import Path
from agent.schemas.orchestration import _serialize
from agent.schemas.verification_authority import AuthorityError, VerifiedArtifactAuthority, digest
from agent.tools.data.authority_context import current, owned_verification
from agent.tools._file_identity import pins, snapshot
from .sequence_prediction import read


def accepted_sources(path, contract):
    """Recover missing scientific identities only from the selected file's accepted record."""
    context = current()
    if context is None:
        return None
    for accepted in context.accepted.values():
        record = accepted['record']
        if record['artifact_contract'] == contract and any(p['path'] == str(path) for p in record['files']):
            if context.files([path])[0] not in record['files']:
                raise AuthorityError('Selected scientific result changed after acceptance')
            return {p['path']: p['sha256'] for p in record['historical_sources']}


class NativePublication:
    def __init__(self, *, tool, kind, contract, profile, verifier, files, arguments, outputs,
                 historical_profiles=()):
        self.tool, self.kind, self.contract = tool, kind, contract
        self.profile, self.verifier, self.files = profile, verifier, files
        self.arguments, self.outputs = arguments, outputs
        self.historical_profiles = frozenset(historical_profiles)
        self._verified_result = owned_verification(kind)(self._verified_result)

    def load(self,path,sha=None):
        context = current()
        value = context.read_manifest(path, sha, read) if context is not None else read(path, sha)
        root = Path(path).parent
        files = self.files(value) if callable(self.files) else self.files
        if (value['contract']!=self.contract or value['profile'] not in {self.profile, *self.historical_profiles} or root!=Path(value['arguments']['output_dir'])
                or Path(path).name!='manifest.json' or value['native_completion']!='succeeded'
                or {r['path'] for r in value['files']}!={str(root/name) for name in files} or len(value['files'])!=len(files)):
            raise AuthorityError('Invalid native scientific publication identity or membership')
        if sha is not None:
            # read() checked the exact parsed bytes against sha. Keep the file
            # type check without reading and hashing those same bytes again.
            if context is None:
                snapshot(path)
            return value,sha
        return value, pins([path])[0]['sha256']


    def result(self,value,path,sha):
        result = dict(value['result'], manifest_path=str(path), manifest_sha256=sha)
        outputs = self.outputs(value) if callable(self.outputs) else self.outputs
        files = {Path(row['path']).name: row for row in value['files']}
        for prefix, name in outputs.items():
            if name is None:
                result.update({prefix+'_path': None, prefix+'_sha256': None})
                continue
            pin = files[name]
            result.update({prefix+'_path': pin['path'], prefix+'_sha256': pin['sha256']})
        return result


    def verify_publication(self,path,*,expected_sha256):
        value,sha = self.load(path,expected_sha256)
        return self._verified_result(path, value, expected_sha256=sha)


    def _verified_result(self, path, value, *, expected_sha256):
        # VerificationContext already checked the artifact closure in describe()
        # and snapshots both it and the sources around first verification.
        expected = value['sources']
        if current() is None:
            expected = expected + value['files']
        if pins(row['path'] for row in expected) != sorted(expected, key=lambda row: row['path']):
            raise AuthorityError('Native scientific publication or source integrity changed')
        return self.result(value, path, expected_sha256)


    def selected(self, path, sha):
        context = current()
        value, sha = self.load(path, sha)
        if context is not None and ((str(path), sha) in context.accepted or
                context.locations.get((self.kind, str(path)), (None, None))[1] == sha):
            return value, self.result(value, path, sha)
        return value, self._verified_result(path, value, expected_sha256=sha)


    def verify_result(self,args,output):
        path, sha = output['manifest_path'], output['manifest_sha256']
        value, sha = self.load(path, sha)
        if (value['arguments'] != self.arguments(args)
                or _serialize(output) != self._verified_result(path, value, expected_sha256=sha)):
            raise AuthorityError('Native scientific result differs from its producing request')


    def recover(self,args,execution_identity):
        args = self.arguments(args);path = Path(args['output_dir'])/'manifest.json';value,sha = self.load(path)
        if value['arguments']!=args or value['execution_identity']!=execution_identity:
            raise AuthorityError('Recovery cannot authorize a native retry')
        return self.verify_publication(path, expected_sha256=sha)


    def describe(self,path,sha,context):
        value,actual = self.load(path,sha);files = context.files([path,*(r['path'] for r in value['files'])])
        if [r for r in files if r['path']!=str(path)]!=value['files']:
            raise AuthorityError('Native scientific artifact integrity changed')
        return self.description(path, actual, value, files, context)


    def description(self, path, actual, value, files, context):
        identity = dict(kind=self.kind,manifest=value,files=files,historical_sources=value['sources'],upstream={},
            execution_identity=context.execution_for(self.kind,path),profile=value['profile'],verifier=self.verifier,qualification={})
        return dict(kind=self.kind,manifest_path=str(path),manifest_sha256=actual,manifest=value,proof_identity=identity,
            files=files,historical_sources=value['sources'],upstream={},profile=value['profile'],verifier=self.verifier,qualification={})


    def reuse_result(self,kind,description,proof,kwargs):
        return self.result(description['manifest'],description['manifest_path'],description['manifest_sha256'])


    def proof_metadata(self,kind,output,context):
        return dict(output)


    def publication_record(self,context,tool_name,args,output,execution_identity,result_metadata):
        description,key = context.describe(self.kind,Path(output['manifest_path']),output['manifest_sha256'])
        value,sha = description['manifest'],description['manifest_sha256']
        serialized_output = _serialize(output)
        profile = value['profile']
        if profile != self.profile:
            saved = context.accepted.get((str(output['manifest_path']), sha))
            if (profile not in self.historical_profiles or saved is None
                    or saved['record']['science_profile'] != profile
                    or saved['record']['execution_identity'] != execution_identity):
                raise AuthorityError('Historical scientific profiles require their existing accepted authority')
        if (tool_name!=self.tool or value['execution_identity']!=execution_identity or value['arguments']!=self.arguments(args)
                or _serialize(result_metadata)!=serialized_output or self.result(value,output['manifest_path'],sha)!=serialized_output):
            raise AuthorityError('Native scientific publication lacks its exact producing execution')
        return VerifiedArtifactAuthority(dict(schema_version=2,artifact_type='agent.'+self.kind,artifact_contract=self.contract,
            publication_path=output['manifest_path'],manifest_sha256=sha,files=description['files'],execution_identity=execution_identity,
            arguments_sha256=digest(self.arguments(args)),receipt_sha256=sha,upstream={'producer_inputs':digest(description['proof_identity'])},
            resources=dict(scientific_proof_sha256=key,manifest_identity=value,result_metadata=serialized_output),science_profile=profile,
            producer_qualification={},verifier=self.verifier,scope='scientific_correctness.v1',completion='succeeded',
            integrity_scope='artifact_integrity_lineage_historical_sources.v1',source_policy='historical_verified_sources.v1',historical_sources=description['historical_sources']))

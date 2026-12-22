"""Request attachment ports shared by inference operations."""
from pathlib import Path

from .registry import (SemanticConsumerPortSpec as Consumer, PlanningSourceEligibility as Source,
    ArtifactSemanticKind as Artifact, _planning_argument as arg, _semantic_argument_port as scalar,
    _semantic_member as member, _semantic_request as request, _semantic_request_member as rm)


def model_inputs(optional, ports, *, labels=None, weights=('pth','pt','bin'), **companions):
    encodings = dict(weights=weights, model_config=('json',), **companions)
    for role in encodings:
        path, pin = role+'_path', role+'_sha256'
        optional[path] = arg((str, Path), 'Attached '+role.replace('_',' '),
            source=Source.REQUEST_INPUT_ONLY, artifacts=(Artifact.EPIZOO_CHECKPOINT,))
        optional[pin] = arg((str,), 'Selected file identity.', source=Source.REQUEST_INPUT_ONLY)
        ports.append(Consumer(role, (member('path',path), member('sha256',pin)), False,
            request_sources=(request(path, rm('path',path), rm('sha256',pin)),)))
    if labels:
        optional['model_labels'] = arg((str,list,tuple), labels, scientific_parameter=True,
                                       conversational_exact_string=True)
        ports.append(scalar('model_labels', required=False))
    return encodings

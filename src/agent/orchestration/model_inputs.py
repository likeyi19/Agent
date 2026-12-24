"""Request attachment ports shared by inference operations."""
from pathlib import Path

from .registry import (SemanticConsumerPortSpec as Consumer, PlanningSourceEligibility as Source,
    ArtifactSemanticKind as Artifact, _planning_argument as arg, _semantic_argument_port as scalar,
    _semantic_member as member)


def model_inputs(optional, ports, *, labels=None, weights=('pth','pt','bin'), **companions):
    encodings = dict(weights=weights, model_config=('json',), **companions)
    for role in encodings:
        path, pin = role+'_path', role+'_sha256'
        optional[path] = arg((str, Path), 'Attached '+role.replace('_',' '),
            source=Source.REQUEST_INPUT_ONLY, artifacts=(Artifact.EPIZOO_CHECKPOINT,))
        optional[pin] = arg((str,), 'Selected file identity.', source=Source.REQUEST_INPUT_ONLY)
        ports.append(Consumer.supplied(role, (member('path',path), member('sha256',pin)), False))
    if labels:
        optional['model_labels'] = arg((str,list,tuple), labels, scientific_parameter=True,
                                       conversational_exact_string=True)
        ports.append(scalar('model_labels', required=False))
    return encodings

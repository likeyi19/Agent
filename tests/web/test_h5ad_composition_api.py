"""The retired standard model selector has no public endpoint."""
from fastapi.testclient import TestClient

from agent.application.local_resources import LocalResourceAdmission
from agent.application.uploads import H5ADUploadAdmission
from agent.web.config import ScientificInputSet
from agent.web.app import create_app
from helpers import harness


def web_composition(tmp_path, *, companions=None):
    """Build the upload-enabled HTTP fixture used by structured continuation tests."""
    backend = harness(tmp_path)
    workspace = backend.service._application._workspace
    root = workspace.root / 'uploads'
    root.mkdir()
    backend.service.resources = LocalResourceAdmission(workspace, approved_source_roots=(root,),
        registry=backend.service._application.registry)
    uploads = H5ADUploadAdmission(backend.service.resources, root)
    if companions is None:
        companions = (ScientificInputSet('mouse', 'Mouse declarations', {'species': 'mouse'}, h5ad_companion=True),)
    return backend, uploads, create_app(backend.service, uploads=uploads, input_sets=companions)


def test_retired_checkpoint_selector_is_rejected(tmp_path):
    with TestClient(create_app(harness(tmp_path).service)) as client:
        assert client.get('/api/v1/epizoo-resources').status_code == 404

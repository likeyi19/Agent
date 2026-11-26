"""Exact grouping adaptation contracts using controlled accepted proof records."""
from types import SimpleNamespace

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from agent.tools.analysis.native_gene_activity import project_grouping
from agent.tools.analysis.native_matrix import EPISCANPY, SCANPY
from agent.tools.data.authority_context import authority_operation
from agent.tools._file_identity import file_sha256
from agent.schemas.verification_authority import AuthorityError


@pytest.fixture
def lineage(tmp_path):
    original=tmp_path/'original.h5ad'
    data=ad.AnnData(np.ones((6,4)),obs=pd.DataFrame(index=[f'c{i}' for i in range(6)]))
    data.write_h5ad(original)
    activity=tmp_path/'activity.h5ad'
    activity_data = data.copy()
    activity_data.X = np.arange(24).reshape(6, 4)
    activity_data.write_h5ad(activity)
    grouped=tmp_path/'grouped.h5ad'
    local = data[[4, 1, 3]].copy()
    local.obs['leiden'] = pd.Categorical(['0', '1', '0'])
    local.obs['research_group'] = pd.Categorical(['B', 'A', 'B'])
    local.write_h5ad(grouped)
    proofs={}
    def proof(path,method,params,slots):
        native=dict(function_name=method,matrix_path=str(path),matrix_sha256=file_sha256(path),
            manifest_path=str(path)+'.json',manifest_sha256='a'*64,
            contract_version='native-'+method.split('.')[0]+'-matrix.v1',parameters=params,
            source_identity={'sha256':file_sha256(original)},result_slots=slots)
        proofs[str(path)]=SimpleNamespace(result_metadata=native,
            description={'manifest':{'arguments':{'input_path':str(original)}}})
        return native
    proof(activity,'episcanpy.tl.geneactivity',{},[])
    group=proof(grouped,'snapatac2.tl.leiden',{'cell_subset':{'positions':[4,1,3]}},['obs.leiden'])
    context=SimpleNamespace(proofs=proofs,validate_anchors=lambda:None)
    return SimpleNamespace(activity=activity,grouped=grouped,original=original,context=context,group=group)


def project(lineage, groupby='leiden', **options):
    args = dict(input_path=str(lineage.activity), grouping_path=str(lineage.grouped),
                function_name='tl.rank_genes_groups', kwargs={'groupby': groupby}, **options)
    with authority_operation(lineage.context):
        return project_grouping(ad.read_h5ad(lineage.activity), args, dict(sha256=file_sha256(lineage.activity)))


def test_exact_subset_projection_preserves_activity_values(lineage):
    matrix, record = project(lineage)
    assert record['activity_positions'] == [4, 1, 3]
    assert record['groupby'] == 'leiden'
    assert record['source']['sha256'] == file_sha256(lineage.grouped)
    assert record['accepted_publication']['manifest_sha256'] == lineage.group['manifest_sha256']
    assert 'origin' not in record
    assert matrix.obs_names.tolist() == ['c4', 'c1', 'c3']
    assert matrix.obs['leiden'].tolist() == ['0', '1', '0']
    np.testing.assert_array_equal(matrix.X, ad.read_h5ad(lineage.activity).X[[4, 1, 3]])


def test_explicit_researcher_column_does_not_claim_clustering(lineage):
    with pytest.raises(AuthorityError, match='selected native clustering'):
        project(lineage, 'research_group')
    matrix, record = project(lineage, 'research_group', group_column='research_group')
    assert record['origin'] == 'user_supplied'
    assert 'derivation not validated' in record['qualification']
    assert matrix.obs['research_group'].tolist() == ['B', 'A', 'B']


@pytest.mark.parametrize('mutation',['foreign','changed_axis','manifest','duplicate','raw_grouping','changed_bytes'])
def test_equal_names_or_forged_metadata_never_establish_join(lineage,mutation):
    f=lineage
    if mutation=='foreign':
        f.context.proofs[str(f.activity)].description['manifest']['arguments']['input_path']=str(f.original)+'.other'
    elif mutation=='changed_axis':
        data=ad.read_h5ad(f.grouped); data.obs_names=['c1','c4','c3'];data.write_h5ad(f.grouped)
        f.group['matrix_sha256']=file_sha256(f.grouped)
    elif mutation=='manifest':
        f.group['source_identity']['accepted_publication']={'manifest_path':'wrong','manifest_sha256':'b'*64}
    elif mutation=='duplicate':
        f.group['parameters']['cell_subset']['positions']=[4,4,3]
    elif mutation=='raw_grouping':
        f.context.proofs.pop(str(f.grouped))
    elif mutation=='changed_bytes':
        data = ad.read_h5ad(f.grouped)
        data.obs['leiden'] = pd.Categorical(['1', '0', '1'])
        data.write_h5ad(f.grouped)
    with pytest.raises(AuthorityError):
        project(f)


@pytest.mark.parametrize('groupby, options, message', [
    ('wrong', {}, 'selected native clustering'),
    ('leiden', {'group_column': 'research_group'}, 'explicitly selected source column'),
    ('absent', {'group_column': 'absent'}, 'absent from the accepted source'),
    ('leiden', {'cell_subset': {'positions': [0]}}, 'select or orient inputs upstream'),
    ('leiden', {'input_orientation': 'features_by_cells'}, 'select or orient inputs upstream'),
])
def test_projection_refuses_conflicting_operands(lineage, groupby, options, message):
    with pytest.raises(AuthorityError, match=message):
        project(lineage, groupby, **options)


def test_projection_operands_are_scanpy_ranking_only():
    with pytest.raises(ValueError, match='requires its grouping source'):
        SCANPY.native_arguments(dict(function_name='tl.rank_genes_groups', group_column='leiden'))
    for owner, function in [(SCANPY, 'pp.log1p'), (EPISCANPY, 'pp.log1p')]:
        with pytest.raises(ValueError, match='only to scanpy.tl.rank_genes_groups'):
            owner.native_arguments(dict(function_name=function, grouping_path='/grouping.h5ad'))

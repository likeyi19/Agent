"""Bounded hierarchical annotation facts from the single publication owner."""
from agent.tools.analysis.hierarchical_annotation import RESULT_FIELDS
CONTRACT_FIELDS = frozenset(RESULT_FIELDS)
FACT_FIELDS = tuple(k for k in RESULT_FIELDS if k != 'status' and not k.endswith(('_path','_sha256')))
REPORT_FIELDS = FACT_FIELDS
METHOD_FIELDS = ('native_methods', 'native_methods_omitted', 'interpretation_parameters',
                 'identity_reference', 'cellmarker_identity', 'initial_grouping',
                 'marker_reference_sha256', 'residual_inheritance')


def method_facts(result):
    """Read the accepted hierarchy's actual methods; never reconstruct science."""
    from agent.tools.analysis.hierarchical_annotation import read_evidence as read
    h = read(result['hierarchy_path'], result['hierarchy_sha256'])
    methods = []
    for op in h['operations']:
        native = op['native_result']
        for member in native.get('scientific_operations', [native]):
            methods.append(dict(branch_id=op['branch_id'],
                operation_id=op['operation_id'] if member is native else member['function_name'].partition('.')[2],
                function=member['function_name'], parameters=member['parameters'],
                software_versions=member.get('software_versions', {}),
                producing_run_id=op['binding']['run_id'], accepted_step_sha256=op['binding']['accepted_step_sha256'],
                manifest_sha256=native['manifest_sha256']))
    grouping = h['grouping']
    initial = ({k: grouping[k] for k in ('origin', 'groupby', 'qualification')}
        if grouping.get('origin') == 'user_supplied' else dict(origin='accepted_native'))
    initial['source_sha256'] = h['source']['sha256']
    residual = [row for row in h.get('branches', ()) if row['stopping_reason'] == 'partial_supported_subdivision']
    return dict(initial_grouping=initial, native_methods=methods[:100], native_methods_omitted=max(0,len(methods)-100),
        interpretation_parameters=h['interpretation'], **(
            dict(identity_reference={k: v for k, v in h['marker_reference'].items() if k not in ('database', 'approved_hgnc', 'descriptor')},
                 marker_reference_sha256=h['marker_reference']['database']['sha256'],
                 residual_inheritance=dict(populations=len(residual),
                     cells=sum(len(row['residual_positions']) for row in residual)))
            if 'marker_reference' in h else (
                dict(identity_reference={k:v for k,v in h['identity_reference'].items() if k != 'concepts'})
                if 'identity_reference' in h else dict(cellmarker_identity=h['cellmarker']))))

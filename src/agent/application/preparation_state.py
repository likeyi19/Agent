"""Immutable scientific preparation records in existing Interaction history.

This module owns identities and answer reduction, not scientific qualification.
Reopening history validates recorded shapes/digests without consulting providers,
files, today's Registry or native science. Live reanalysis owns those checks.
"""
from collections.abc import Mapping
from dataclasses import replace

from agent.schemas.orchestration import _serialize
from agent.orchestration.semantic_compiler import candidate_record, candidate_from_record, candidate_identity
from .session_state import SessionError, SessionConflictError, digest

VERSION = 2


def origin_record(interactions, record):
    origin = next((i for i in interactions if i.turn_id == record['task_origin']), None)
    if origin is None or origin.preparation is None or 'task' not in origin.preparation:
        raise SessionError('Preparation task origin is unavailable.')
    return origin.preparation


def candidate_for(interactions, record):
    if record['candidate_origin'] is None:
        return None
    origin = next((i for i in interactions if i.turn_id == record['candidate_origin']), None)
    if origin is None or origin.preparation is None or 'candidate' not in origin.preparation:
        raise SessionError('Canonical candidate is unavailable.')
    return candidate_from_record(origin.preparation['candidate'])


def head(interactions, task_id):
    return next((i for i in reversed(interactions) if i.preparation is not None
                 and i.preparation['task_id'] == task_id), None)


def start(session_id, interaction, objective, *, candidate=None, contract_identity=None, sources=None, context=None):
    task_id = digest(dict(session=session_id, origin=interaction.turn_id))
    record = dict(version=VERSION, task_id=task_id, task_origin=interaction.turn_id,
        candidate_origin=None if candidate is None else interaction.turn_id,
        candidate_id=None if candidate is None else candidate_identity(candidate),
        previous=None, answers=[], task=dict(objective=objective, submission_turn_id=interaction.turn_id,
            sources=_serialize(sources or {}), context=_serialize(context or {}),
            base_generation=interaction.base_generation, base_revision_id=interaction.base_revision_id))
    if candidate is not None:
        record.update(candidate=candidate_record(candidate), contract_identity=contract_identity)
    return record


def question(record, interaction, requirements, *, blocked=(), status='NEEDS_INPUT', diagnostics=()):
    rows = [_serialize(r.to_dict() if hasattr(r, 'to_dict') else r) for r in requirements]
    basis = dict(task_id=record['task_id'], candidate_id=record['candidate_id'],
        binding_head=interaction.turn_id, base_generation=interaction.base_generation,
        base_revision_id=interaction.base_revision_id, requirements=rows)
    return dict(version=record['version'], status=status, requirements=rows, blocked_checks=_serialize(blocked),
                diagnostics=_serialize(diagnostics), question_version=digest(basis))


def observation(interaction):
    return (interaction.prerequisite or {}).get('preparation_question') or (interaction.admitted or {}).get('preparation_result')


def choices(interaction):
    record, result = interaction.preparation, observation(interaction)
    if record is None or result is None:
        return ()
    if result['status']=='READY':
        return (dict(handle='spp.'+result['question_version']+'.execute',task_id=record['task_id'],
            question_version=result['question_version'],action='execute_preparation',label='Run prepared analysis'),)
    if result['status']!='NEEDS_INPUT':
        return ()
    options = []
    for req in result['requirements']:
        token = 'spp.' + result['question_version'] + '.' + req['requirement_id']
        identity = dict(handle=token, task_id=record['task_id'], candidate_id=record['candidate_id'],
            requirement_id=req['requirement_id'], question_version=result['question_version'],
            step_id=req['step_id'], tool=req['tool_name'], port=req['port'], argument=req['argument'],
            label=req['step_id'] + ' · ' + req['argument'])
        if req.get('native_function') is not None:
            identity['native_function'] = req['native_function']
        if req.get('member') is not None:
            identity['member'] = req['member']
        if req['kind']=='external_input' or req.get('applicability',{}).get('source_input_types'):
            options.append(dict(identity, handle=token+'.upload', action='upload_source', label='Upload '+req['argument']))
        if req['kind'] == 'scalar' and not req.get('choices'):
            option = dict(identity, action='parameter')
            selection = req.get('applicability', {})
            if 'multiple_selection' in selection:
                option.update(multiple_selection=selection['multiple_selection'], select_all=selection['select_all'])
            for field in ('offer_select_all', 'selection_mapping', 'selection_builder', 'indexed_selection'):
                if field in selection:
                    option[field] = selection[field]
            options.append(option)
        offers = req.get('offers', ())
        if req['kind'] in ('scope', 'scalar') and req.get('choices'):
            offers = [dict(handle=str(value), label=str(value), value=value) for value in req['choices']]
        for index, option in enumerate(offers):
            public = {key: value for key, value in option.items() if key not in ({'component','source','role'} if req['kind'] == 'input_role' else {'component'})}
            options.append({**identity, **public, 'choice_identity': option['handle'], 'handle': token + '.' + str(index)})
    return tuple(options)


_POPULATION_LABELS = {
    'uncalled_single_sample': ('One sample with no previous cell calling', '单个样本，尚未筛选细胞条形码'),
    'study_selected': ('Cells already selected by the study', '细胞已由原研究选定'),
    'depth_prefiltered': ('Barcodes already filtered by fragment count', '条形码已按片段数预筛选'),
    'multiple_samples': ('Barcodes from multiple samples', '条形码来自多个样本'),
}
_OPERAND_LABELS = {
    'sequence_model_resource': ('trained sequence model', '训练好的序列模型'),
    'sequence_ids': ('DNA records', 'DNA 序列记录'),
    'track_windows': ('oriented genomic windows', '带方向的基因组窗口'),
    'pair_choices': ('sequence and group pairs', '序列与群体组合'),
    'attribution_ids': ('sequence and group attributions', '序列与群体归因结果'),
    'chrom_sizes_path': ('chromosome sizes reference', '染色体长度参考'),
    'gene_anno_path': ('gene annotation reference', '基因注释参考'),
    'reference_path': ('reference genome', '参考基因组'),
    'qc_population': ('cell selection history', '细胞筛选历史'),
    'effective_genome_size': ('effective genome size', '有效基因组大小'),
    'genome_size_basis': ('basis for the effective genome size', '有效基因组大小的依据'),
    'clusters': ('Louvain clusters', 'Louvain 簇'),
    'anchor_annotation_id': ('anchor species gene annotation', '锚物种基因注释'),
    'partner_annotation_id': ('partner species gene annotation', '伙伴物种基因注释'),
    'gene_relationship_id': ('cross-species gene relationships', '跨物种基因关系表'),
    'go_clusters': ('macro-cCRE groups', '宏观 cCRE 分组'),
    'go_species': ('species', '物种'),
    'go_directions': ('pairing directions', '配对方向'),
    'motif_clusters': ('regulatory groups', '调控元件分组'),
    'motif_species': ('species', '物种'),
    'motif_category': ('regulatory category', '调控元件类别'),
    'gene_column': ('study gene identifier column', '目标基因标识符列'),
    'background_column': ('background gene identifier column', '背景基因标识符列'),
    'group_column': ('cell grouping field', '细胞分组字段'),
    'second_group_column': ('second input grouping field', '第二个输入的分组字段'),
    'control_group_column': ('control grouping field', '对照分组字段'),
    'primary_groups': ('primary populations', '主要序列组'),
    'second_groups': ('second input populations', '第二个输入的序列组'),
    'control_bindings': ('control populations', '对照序列组'),
    'coordinate_system': ('coordinate convention', '坐标约定'),
    'second_coordinate_system': ('second input coordinate convention', '第二个输入的坐标约定'),
    'control_coordinate_system': ('control coordinate convention', '对照坐标约定'),
    'pool': ('population analysis', '序列组的分析方式'),
    'tissue': ('tissue scope', '组织范围'),
    'num_clusters': ('number of clusters', '聚类数'),
    'barcode_tag': ('barcode tag', 'BAM 条形码标签'),
    'barcode_regex': ('barcode regex', '条形码正则表达式'),
}
_BARCODE_LABELS_ZH = {
    'native-parameter.barcode_tag': '从 BAM 标签提取条形码',
    'native-parameter.barcode_regex': '用正则表达式提取条形码',
}


def operand_label(requirement, language=None):
    name = requirement.get('member') or requirement['argument']
    if name == 'kwargs' and any(o['handle'] in _BARCODE_LABELS_ZH for o in requirement.get('offers', ())):
        return '条形码提取方式' if language == 'zh' else 'barcode extraction'
    if name == 'clusters' and requirement.get('applicability', {}).get('grouping_field', 'louvain') != 'louvain':
        return '细化分组' if language == 'zh' else 'refined groups'
    if requirement.get('applicability', {}).get('field_selection'):
        return ('分组字段' if language == 'zh' else 'grouping field')
    label = _OPERAND_LABELS.get(name)
    return label[language == 'zh'] if label else name if language == 'zh' else name.replace('_', ' ')


def choice_label(requirement, value, language=None):
    if is_annotation_tissue(requirement) and language == 'zh' and value == 'Unknown tissue / No tissue restriction':
        return '不知道组织 / 不限制组织范围'
    if requirement['argument'] == 'qc_population':
        label = _POPULATION_LABELS.get(value)
        return label[language == 'zh'] if label else value
    if requirement.get('applicability', {}).get('observed_selection'):
        labels = {'unstratified': ('Use the entire input without grouping', '分析全部输入，不分组'),
                  'zero_based_half_open': ('Zero-based, half-open', '零基半开区间'),
                  'one_based_closed': ('One-based, closed', '一基闭区间')}
        if type(value) is bool:
            return (('Pool selected populations', '合并所选序列组') if value
                    else ('Analyze independently', '分别分析'))[language == 'zh']
        if value in labels:
            return labels[value][language == 'zh']
    if requirement['argument'] == 'motif_category':
        labels = {'species_specific': ('Species-specific', '物种特异'), 'shared': ('Shared', '共享'),
                  'all': ('All categories', '所有类别')}
        if value in labels:
            return labels[value][language == 'zh']
    if requirement['kind'] == 'scope':
        return str(value).replace('_', ' ')
    return value


def displayed_choice(choice, requirement, language):
    if choice['requirement_id'] != requirement['requirement_id']:
        return choice
    identity = choice.get('choice_identity')
    if is_annotation_tissue(requirement):
        return dict(choice, display_label=choice_label(requirement, choice['label'], language))
    if language == 'zh' and identity in _BARCODE_LABELS_ZH:
        return dict(choice, display_label=_BARCODE_LABELS_ZH[identity])
    if (requirement['argument'] in ('qc_population', 'motif_category') or requirement['kind'] == 'scope'
            or requirement.get('applicability', {}).get('observed_selection')):
        return dict(choice, display_label=choice_label(requirement, choice.get('value', choice['label']), language))
    return choice


def is_annotation_tissue(requirement):
    return (requirement.get('tool_name') == 'annotate_scATAC_cell_types'
            and requirement.get('argument') == 'tissue' and requirement.get('kind') == 'resource')


def current_requirement(result):
    if result and result['status'] == 'NEEDS_INPUT':
        return next(iter(result['requirements']), None)
    return None


def question_text(requirement, language=None):
    from .dialogue_evidence import _unsafe_fact_value
    name = requirement['argument']
    label = operand_label(requirement, language)
    if requirement.get('applicability', {}).get('reference_upload'):
        return requirement['messages'][0]
    applicability = requirement.get('applicability', {})
    if applicability.get('association_scopes'):
        scopes = ', '.join(applicability['association_scopes'])
        return (f'请提供适用于 {scopes} 的性状关联基因组坐标。' if language == 'zh' else
                f'Supply trait-associated genomic coordinates for {scopes}.')
    if applicability.get('field_selection'):
        return '请选择分组字段。' if language == 'zh' else 'Select the grouping field.'
    if applicability.get('unavailable_control'):
        return ('供给的对照至少有一个没有可用序列。请选择可用的对照组或明确使用原生随机打乱对照。'
                '若要更换对照文件，请将替换文件附加到新请求中。' if language == 'zh' else
                'A supplied control has no usable sequences. Choose an available control population or explicitly choose '
                'native shuffled controls. To replace the control file, attach the replacement to a new request.')
    if applicability.get('selection_mapping'):
        return ('请为每个分析组选择一个对照。' if language == 'zh'
                else 'Select a control population for each primary population.')
    if applicability.get('selection_builder'):
        return ('请逐项添加要分析的群体，然后确认列表。' if language == 'zh'
                else 'Add each population to the pending list, then finish the selection.')
    if applicability.get('indexed_selection'):
        return ('请搜索并添加性状，然后确认列表。' if language == 'zh'
                else 'Search and add traits, then finish the selection.')
    if name in ('motif_clusters', 'motif_species', 'motif_category', 'primary_groups', 'second_groups'):
        return f'请选择用于 motif 富集分析的{label}。' if language == 'zh' else f'Select the {label} for motif enrichment.'
    if requirement.get('applicability', {}).get('multiple_selection'):
        if requirement.get('tool_name') == 'score_dna_variants' and name == 'groups':
            return ('请选择要评估的参考细胞群体。' if language == 'zh'
                    else 'Select the reference cell groups to evaluate.')
        if requirement.get('tool_name') in ('interpret_regulatory_sequences', 'annotate_regulatory_motifs'):
            if name == 'groups':
                return ('请选择模型细胞群体。每个所选群体都将对每条所选 DNA 序列单独计算归因。' if language == 'zh'
                        else 'Select model cell groups. Each group will be analyzed with every selected DNA record.')
            return f'请选择一个或多个{label}。' if language == 'zh' else f'Select one or more {label}.'
        if requirement.get('tool_name') == 'train_regulatory_sequence_model' and name == 'groups':
            return ('请选择同时用于细胞嵌入和峰可及性的群体。' if language == 'zh'
                    else 'Select the groups that contribute to both the embeddings and peak accessibility.')
        if name in ('go_clusters', 'go_species', 'go_directions'):
            return f'请选择要分析的{label}。' if language == 'zh' else f'Select one or more {label} for GO enrichment.'
        if name == 'clusters':
            return (f'请选择一个或多个{label}。每项列出共享与物种特异 cCRE token 的数量。'
                    if language == 'zh' else f'Select one or more {label}. Each option shows the counts of shared and species-specific cCRE tokens.')
        if name == 'training_genes':
            return ('请选择参与训练的扰动基因。括号内为实测细胞数，取消勾选会留出该基因的全部扰动细胞。'
                    if language == 'zh' else 'Select the perturbations to train on. Counts show measured cells. '
                    'Uncheck a gene to hold out all its perturbed cells.')
        if name == 'target_genes':
            return ('请选择要独立预测的一个或多个基因。括号内为各基因的训练角色。' if language == 'zh' else
                    'Select one or more genes for independent predictions. Each label shows its training role.')
    if is_annotation_tissue(requirement):
        anatomy = requirement.get('applicability', {}).get('tissue_context')
        if language == 'zh':
            lines = ['请选择细胞类型注释的组织范围。']
            if anatomy and not _unsafe_fact_value(anatomy):
                lines.append(f'当前数据的组织描述：{anatomy}。')
            lines.append('组织范围可以缩小 marker 候选身份的搜索范围。如果不知道组织，可以使用全部组织的 marker 证据。')
        else:
            lines = ['Choose the tissue scope for cell-type annotation.']
            if anatomy and not _unsafe_fact_value(anatomy):
                lines.append(f'Current anatomical description: {anatomy}.')
            lines.append('A tissue scope narrows the search for candidate identities. If the tissue is unknown, you can use marker evidence from all tissues.')
        return '\n\n'.join(lines)
    if language == 'zh':
        if name == 'qc_population':
            return '这份数据中的细胞条形码是如何筛选的？'
        if name == 'effective_genome_size':
            return '在此组装和分析范围内，MACS3 应使用多少碱基作为有效基因组大小？'
        if requirement['kind'] == 'input_resource':
            return '此输入应使用哪一个已配置的科学资源？'
        if requirement['kind'] in ('resource', 'external_input', 'input_role'):
            return f'本次分析应使用哪个{label}？'
        if requirement['kind'] == 'scope':
            return f'应在哪个分析步骤使用「{label}」这一设置？'
        return f'请提供本次分析所用的「{label}」。'
    if name == 'qc_population':
        return 'How were the cell barcodes in this source selected?'
    if name == 'effective_genome_size':
        return 'What effective genome size in bases should MACS3 use for this assembly and analysis scope?'
    if requirement['kind'] == 'input_resource':
        return 'Which configured scientific resource should be used for this source?'
    if requirement['kind'] in ('resource', 'external_input', 'input_role'):
        return f'Which {label} should be used for this analysis?'
    if requirement['kind'] == 'scope':
        return f'Which analysis step should use this {label} setting?'
    if requirement['kind'] == 'scalar':
        return f'What value should be used for {label}?'
    return next((m for m in requirement.get('messages', ()) if not _unsafe_fact_value(m)),
                f'Please provide the {label} for this analysis.')


def displayed_answers(interaction, preceding, language=None):
    """Read exact human answers without displaying internal source identities."""
    from .dialogue_evidence import _unsafe_fact_value
    if interaction.utterance or interaction.preparation is None:
        return ()
    by_id = {item.turn_id: item for item in preceding}
    rows = []
    for answer in interaction.preparation['answers']:
        if answer['provenance'] != 'exact_submission':
            continue
        asked = observation(by_id[answer['question_turn_id']])
        requirement = next(r for r in asked['requirements'] if r['requirement_id'] == answer['requirement_id'])
        value = answer['value']
        if isinstance(value, Mapping) and answer['kind'] != 'scalar':
            value = (_BARCODE_LABELS_ZH.get(value.get('handle'), value.get('label'))
                     if language == 'zh' else value.get('label'))
        applicability = requirement.get('applicability', {})
        if applicability.get('offer_select_all') and isinstance(value, (tuple, list)):
            labels = {row['value']: row.get('confirmation_label', row['label']) for row in applicability['multiple_selection']}
            selected = [labels[item] for item in value]
            title = '已选群体' if language == 'zh' else 'Selected populations'
            if not _unsafe_fact_value(selected):
                rows.append(dict(text=title + ('：' if language == 'zh' else ': ') + ', '.join(selected)))
            continue
        if isinstance(value, (tuple, list)) and requirement.get('tool_name') in (
                'interpret_regulatory_sequences', 'annotate_regulatory_motifs'):
            options = applicability.get('multiple_selection') or applicability.get('selection_builder', {}).get('items')
            if options:
                labels = {row['value']: row['label'] for row in options}
                selected = [labels[item] for item in value]
                if not _unsafe_fact_value(selected):
                    rows.append(dict(label=operand_label(requirement, language), value=', '.join(selected)))
                continue
        if isinstance(value, Mapping) and applicability.get('selection_mapping'):
            title = '已选对照' if language == 'zh' else 'Selected controls'
            pairs = []
            for row in applicability['selection_mapping']:
                choice = next(option for option in row['choices'] if option['value'] == value[row['key']])
                label = choice.get('confirmation_label', choice['label'])
                if language == 'zh' and label == 'Native shuffled control':
                    label = '原生随机打乱对照'
                pairs.append(f"{row.get('confirmation_label', row['label'])} → {label}")
            if not _unsafe_fact_value(pairs):
                rows.append(dict(text='\n'.join([title, *pairs])))
            continue
        if value is not None and not _unsafe_fact_value(value):
            rows.append(dict(label=operand_label(requirement, language),
                value=_serialize(choice_label(requirement, value, language))))
    return tuple(rows)


def validate_exact_submission(interactions, interaction, previous):
    """Replay received input identity as well as the exact offered answer."""
    received = interaction.submission or {}
    admitted = previous.admitted or {}
    record = previous.preparation
    if any(key not in admitted.get('inputs', {}) or _serialize(value) != _serialize(admitted['inputs'][key])
           for key, value in received.get('execution_inputs', {}).items()):
        raise SessionConflictError('Exact answer changed the captured scientific inputs.')
    if received.get('registered_input') is not None:
        original = next(i for i in interactions if i.turn_id == record['task_origin'])
        identities = [admitted.get('registered_input'), (original.submission or {}).get('registered_input')]
        offered = previous.snapshot.get('dialogue', {}).get('source_view', {}).get('registered_input')
        if (offered is not None and offered.get('composition') == 'scientific-role-selection.v1'
                and offered.get('attachment_candidates') is True and _serialize(offered.get('roles')) == []
                and offered.get('resource_choice') is None):
            # The Web may retransmit its still-staged catalog on an exact click.
            # Only this question's complete neutral offer identity is reusable;
            # the selected Answer and source owner still bind the actual input.
            identities.append(offered)
        if not any(_serialize(received['registered_input']) == _serialize(value) for value in identities):
            raise SessionConflictError('Exact answer changed the captured source selection.')


def answer_question(interactions, interaction, *, values, interpreted=False):
    """Reduce one exact offered question, with no interpretation or planning.

    Caller supplies already typed values indexed by requirement identity. A
    question is consumed once even if another Interaction uses its token.
    """
    selection = (interaction.submission or {}).get('clarification_choice')
    if interpreted:
        _, previous = intake_context(interaction, interactions)
    else:
        if selection is None:
            raise SessionConflictError('An exact preparation question is required.')
        previous = next((i for i in interactions if i.turn_id == selection['question_turn_id']), None)
    if previous is None or previous.preparation is None:
        raise SessionConflictError('Unknown scientific preparation question.')
    record, result = previous.preparation, observation(previous)
    if (head(interactions, record['task_id']) != previous or result is None
            or result['status'] != 'NEEDS_INPUT' or previous.status != 'clarification'
            or previous.base_generation != interaction.base_generation
            or previous.base_revision_id != interaction.base_revision_id):
        raise SessionConflictError('Scientific preparation question is stale or consumed.')
    if not all(r['kind'] == 'input_resource' for r in result['requirements']):
        validate_exact_submission(interactions, interaction, previous)
    offered = {row['handle']: row for row in choices(previous)}
    if interpreted:
        matches = [(r, option) for r in result['requirements'] if r['kind'] in ('input_resource', 'resource')
                   for option in r.get('offers', ()) if values == {r['requirement_id']: _serialize(option)}]
        if len(matches) != 1:
            raise SessionConflictError('Interpreted resource was not exactly offered.')
        req, option = matches[0]
        selected = next(c for c in offered.values() if c['requirement_id'] == req['requirement_id']
                        and c['choice_identity'] == option['handle'])
    else:
        selected = offered.get(selection['handle'])
    if selected is None:
        raise SessionConflictError('Preparation question version or choice changed.')
    requirements = {r['requirement_id']: r for r in result['requirements']}
    if set(values) != {selected['requirement_id']}:
        raise SessionConflictError('Answer does not address this preparation question.')
    selected_requirement = requirements[selected['requirement_id']]
    if selected_requirement['kind'] in ('resource','scope','input_role','input_resource','declaration') or selected_requirement.get('choices'):
        index = int(selected['handle'].rsplit('.', 1)[1])
        expected = (selected_requirement['choices'][index] if selected_requirement['kind'] in ('scope', 'scalar')
                    else selected_requirement['offers'][index])
        if set(values) != {selected['requirement_id']} or _serialize(values[selected['requirement_id']]) != _serialize(expected):
            raise SessionConflictError('Answer changed the exact offered identity.')
    applicability = selected_requirement.get('applicability', {})
    value = _serialize(values[selected['requirement_id']])
    if rows := applicability.get('multiple_selection'):
        if not isinstance(value, list) or not value or any(type(item) not in (str, int, float, bool) for item in value):
            raise SessionConflictError('Select exact, distinct offered options.')
        identities = {(type(item), item) for item in value}
        allowed = {(type(row['value']), row['value']) for row in rows}
        if len(identities) != len(value) or not identities <= allowed:
            raise SessionConflictError('Select exact, distinct offered options.')
    if rows := applicability.get('selection_mapping'):
        if (not isinstance(value, dict) or set(value) != {row['key'] for row in rows}
                or any(value[row['key']] not in [entry['value'] for entry in row['choices']] for row in rows)):
            raise SessionConflictError('Map each offered population to an exact offered option.')
    if builder := applicability.get('selection_builder'):
        allowed = {row['value'] for row in builder['items']}
        if (not isinstance(value, list) or not value or not all(type(item) is str for item in value)
                or len(set(value)) != len(value) or not set(value) <= allowed):
            raise SessionConflictError('Select exact, distinct offered list entries.')
    if applicability.get('indexed_selection'):
        from agent.tools.analysis.gwas_catalog import selection_shape
        if not selection_shape(value):
            raise SessionConflictError('Select exact, distinct indexed identities and ontology scopes.')
    return record_answers(previous, interaction, values, provenance='interpreted_resource' if interpreted else 'exact_submission')


def record_answers(previous, interaction, values, *, provenance):
    record, result = previous.preparation, observation(previous)
    requirements = {r['requirement_id']:r for r in result['requirements']}
    if set(values) - set(requirements):
        raise SessionError('Answer is outside the captured scientific question.')
    answers = [dict(requirement_id=key, value=_serialize(value), answering_interaction=interaction.turn_id,
        question_version=result['question_version'], question_turn_id=previous.turn_id,
        step_id=requirements[key]['step_id'], argument=requirements[key]['argument'],
        member=requirements[key].get('member'), kind=requirements[key]['kind'],
        provenance=provenance) for key, value in values.items()]
    return dict(version=VERSION, task_id=record['task_id'], task_origin=record['task_origin'],
        candidate_origin=record['candidate_origin'], candidate_id=record['candidate_id'],
        previous=previous.turn_id, answers=answers)


def continued_admission(interactions, record, request_id):
    """Replay exact scalar/scope admission from its immutable question owner.

    A scope click changes a consumer identity, never the original declaration's
    value or grounding text. A resource choice is replayed separately by its exact
    operation input owner; it cannot rewrite the admitted source or declarations.
    """
    previous = next(i for i in interactions if i.turn_id == record['previous'])
    admitted = {k: _serialize(v) for k, v in previous.admitted.items()
                if k not in {'preparation_result', 'native_resource_bindings', 'choices', 'resource_options'}}
    requirements = {r['requirement_id']: r for r in observation(previous)['requirements']}
    for answer in record['answers']:
        if answer['provenance'] not in ('exact_submission', 'interpreted_resource', 'interpreted_parameter') or answer['kind'] not in ('scope', 'scalar', 'resource'):
            raise SessionError('This answer requires its scientific input owner.')
        if answer['kind'] != 'scope':
            continue
        req = requirements[answer['requirement_id']]
        if req['step_id'].startswith('@request:'):
            index = int(req['step_id'].split(':')[1])
            row = admitted['requested_parameters'][index]
            if isinstance(row, str):
                row = dict(tool=admitted['tool'], argument=row)
                admitted['requested_parameters'][index] = row
            rows = [row]
        else:
            rows = [r for r in admitted.get('arguments', ()) if r['tool'] == req['tool_name']
                and r['argument'] == req['argument'] and r.get('native_function') == req['native_function']]
        if len(rows) != 1:
            raise SessionError('Scope answer requires one originating declaration.')
        rows[0]['step_id'] = answer['value']
    from .source_observations import apply_source_choices
    from agent.orchestration.registry import build_default_tool_registry
    admitted = apply_source_choices(admitted, record['answers'], requirements, build_default_tool_registry(),
        captured_group=previous.snapshot.get('dialogue', {}).get('source_view', {}).get('registered_input'))
    admitted['request_id'] = request_id
    return admitted


def argument_origin(interactions, interaction):
    """Find the text that actually admitted a declaration, not an empty click."""
    by_id = {i.turn_id: i for i in interactions}
    while interaction is not None and interaction.preparation is not None:
        record = interaction.preparation
        if not record['previous'] or ('resume' not in record and 'authorization' not in record and (not record['answers'] or any(
                a['provenance'] not in ('exact_submission', 'interpreted_resource', 'interpreted_parameter') or a['kind'] not in ('scope', 'scalar', 'resource')
                for a in record['answers']))):
            break
        interaction = by_id[record['previous']]
    return interaction


def scalar_bindings(interactions, record):
    """Replay only the selected task's exact predecessor chain."""
    bound = {}
    for answer, _ in active_answers(interactions, record):
        if answer['kind'] == 'resource' and answer['value'].get('argument') == answer['argument'] and 'value' in answer['value']:
            values = bound.setdefault(answer['step_id'], {})
            value = _serialize(answer['value']['value'])
            if answer['argument'] == 'kwargs' and 'kwargs' in values:
                values['kwargs'].update(value)
            else:
                values[answer['argument']] = value
            continue
        if answer['kind'] != 'scalar':
            continue
        values = bound.setdefault(answer['step_id'], {})
        if answer['member'] is None:
            values[answer['argument']] = _serialize(answer['value'])
        else:
            values.setdefault(answer['argument'], {})[answer['member']] = _serialize(answer['value'])
    return bound


def validate_record(session_id, interaction, preceding):
    """Versioned historical decoding. Never requalifies scientific bindings."""
    record = interaction.preparation
    if 'preparation' in interaction.snapshot and not (interaction.submission or {}).get('resume_task_id'):
        intake_context(interaction, preceding, require_current=False)
    if record is None:
        return
    required = {'version','task_id','task_origin','candidate_origin','candidate_id','previous','answers'}
    if record.get('version') not in (1, VERSION) or set(record) - required - ({'task','candidate','contract_identity','source_pins','declarations','resume','authorization'} if record.get('version') == 2 else {'task','candidate','contract_identity'}) or not required <= set(record):
        raise SessionError('Invalid scientific preparation record.')
    if 'task' in record:
        if (record['task_origin'] != interaction.turn_id or record['previous'] is not None
                or record['task_id'] != digest(dict(session=session_id, origin=interaction.turn_id))
                or not isinstance(record['task'].get('objective'), str) or not record['task']['objective'].strip()):
            raise SessionError('Invalid preparation task origin.')
    else:
        original = origin_record(preceding, record)
        if original['task_id'] != record['task_id']:
            raise SessionError('Preparation changed task identity.')
    if 'candidate' in record:
        if (record['candidate_origin'] != interaction.turn_id
                or candidate_identity(candidate_from_record(record['candidate'])) != record['candidate_id']
                or not isinstance(record.get('contract_identity'), str)):
            raise SessionError('Canonical candidate identity changed.')
    elif record['candidate_origin'] is not None:
        if candidate_identity(candidate_for(preceding, record)) != record['candidate_id']:
            raise SessionError('Candidate reference changed.')
    elif record['candidate_id'] is not None:
        raise SessionError('Candidate has no canonical origin.')
    if 'source_pins' in record:
        import re
        pins = record['source_pins']
        if ('candidate' not in record or not isinstance(pins, (tuple, list))
                or any(set(pin) not in ({'source_path'}, {'source_path','source_sha256'})
                    or not isinstance(pin['source_path'], str) or not pin['source_path']
                    or ('source_sha256' in pin and (not isinstance(pin['source_sha256'], str)
                        or re.fullmatch('[0-9a-f]{64}', pin['source_sha256']) is None)) for pin in pins)
                or len({pin['source_path'] for pin in pins}) != len(pins)):
            raise SessionError('Invalid candidate source byte identities.')
    if record['previous'] is not None:
        previous = head(preceding, record['task_id'])
        if previous is None or previous.turn_id != record['previous']:
            raise SessionError('Preparation binding head changed.')
        if record['version'] < previous.preparation['version']:
            raise SessionError('Preparation record version cannot be downgraded.')
        if previous.preparation['candidate_origin'] is not None and record['version'] >= 2:
            if ('candidate' in record or record['candidate_origin'] != previous.preparation['candidate_origin']
                    or record['candidate_id'] != previous.preparation['candidate_id']):
                raise SessionError('Preparation cannot replace its immutable candidate.')
        if 'authorization' in record:
            result=observation(previous)
            selection=(interaction.submission or {}).get('clarification_choice') or {}
            if (record['answers'] or result is None or result['status']!='READY' or previous.status!='answered'
                    or record['authorization']!=dict(question_turn_id=previous.turn_id,question_version=result['question_version'])
                    or selection!=dict(question_turn_id=previous.turn_id,handle='spp.'+result['question_version']+'.execute')):
                raise SessionError('Prepared execution requires the exact current READY authorization.')
        if 'resume' in record:
            if (record['version'] < 2 or record['answers'] or record['resume'] != dict(
                    base_generation=previous.base_generation, base_revision_id=previous.base_revision_id)
                    or (interaction.submission or {}).get('resume_task_id') != record['task_id']):
                raise SessionError('Preparation resume has no exact task authority.')
        elif (previous.base_generation != interaction.base_generation
                or previous.base_revision_id != interaction.base_revision_id):
            raise SessionError('Preparation answer changed the captured context.')
        if record['version'] >= 2 and any(a['provenance'] == 'exact_submission' and a['kind'] not in {'input_resource', 'declaration'} for a in record['answers']):
            validate_exact_submission(preceding, interaction, previous)
        answer_ids = [a['requirement_id'] for a in record['answers']]
        if len(set(answer_ids)) != len(answer_ids):
            raise SessionError('Duplicate preparation answers.')
        for answer in record['answers']:
            if answer['provenance'] not in (('exact_submission', 'interpreted_declaration', 'interpreted_role', 'interpreted_resource', 'interpreted_source', 'interpreted_parameter') if record['version'] >= 2 else ('exact_submission', 'interpreted_declaration')):
                raise SessionError('Unknown preparation answer provenance.')
            if answer['answering_interaction'] != interaction.turn_id:
                raise SessionError('Answering Interaction changed.')
            result = observation(previous)
            if result is None or answer['question_version'] != result['question_version']:
                raise SessionError('Preparation answer question changed.')
            matches = [r for r in result['requirements'] if r['requirement_id'] == answer['requirement_id']]
            if len(matches) != 1 or any(answer[k] != matches[0].get(k) for k in ('step_id','argument','member','kind')):
                raise SessionError('Preparation answer scope changed.')
            if answer['question_turn_id'] != previous.turn_id:
                raise SessionError('Answer question identity changed.')
            if answer['provenance'] == 'interpreted_parameter':
                if (answer['kind'] != 'scalar' or interaction.snapshot.get('preparation', {}).get('binding_turn_id') != previous.turn_id
                        or parameter_value(interaction, matches[0], answer['grounding']) != _serialize(answer['value'])):
                    raise SessionError('Interpreted parameter changed its captured value or scope.')
            if answer['provenance'] == 'interpreted_source':
                if (answer['kind'] != 'declaration' or matches[0]['step_id'] != '@task'
                        or interaction.snapshot.get('preparation', {}).get('binding_turn_id') != previous.turn_id):
                    raise SessionError('Source declaration has no captured task authority.')
            if answer['provenance'] == 'interpreted_resource':
                if (answer['kind'] not in ('input_resource', 'resource') or answer['value'] not in matches[0].get('offers', ())
                        or interaction.snapshot.get('preparation', {}).get('binding_turn_id') != previous.turn_id):
                    raise SessionError('Interpreted resource changed its captured offer.')
            if answer['provenance'] == 'interpreted_role':
                value, requirement = answer['value'], matches[0]
                role = value.get('role', {})
                if (record['version'] < 2 or answer['kind'] != 'input_role'
                        or set(value) != {'handle','label','role','source'}
                        or role.get('tool') != requirement['tool_name']
                        or role.get('port') != requirement['port']
                        or role.get('source') != value['handle']
                        or value['label'] != value['source'].get('label')):
                    raise SessionError('Interpreted role answer changed its exact consumer or source.')
            if answer['provenance'] == 'exact_submission':
                selection = (interaction.submission or {}).get('clarification_choice') or {}
                valid = [c for c in choices(previous) if c['handle'] == selection.get('handle')]
                if selection.get('question_turn_id') != previous.turn_id or not valid:
                    raise SessionError('Answer has no exact submitted question token.')
                if answer['kind'] in ('resource','scope','input_role','input_resource','declaration') or matches[0].get('choices'):
                    index = int(selection['handle'].rsplit('.', 1)[1])
                    expected = (matches[0]['choices'][index] if answer['kind'] in ('scope', 'scalar') else matches[0]['offers'][index])
                    if (valid[0]['requirement_id'] != answer['requirement_id']
                            or _serialize(expected) != _serialize(answer['value'])):
                        raise SessionError('Answer changed the selected offered identity.')
                if answer['kind'] == 'scalar' and not matches[0].get('choices'):
                    settings = [r for r in (interaction.submission or {}).get('parameter_overrides', ())
                        if r.get('step_id') == answer['step_id'] and r.get('argument') == answer['argument']
                        and r.get('tool') == matches[0]['tool_name']
                        and (record['version'] == 1 or r.get('native_function') == matches[0]['native_function'])]
                    if len(settings) != 1:
                        raise SessionError('Scalar answer has no exact submitted parameter.')
                    supplied = settings[0]['value']
                    if answer['member'] is not None:
                        supplied = supplied[answer['member']]
                    if _serialize(supplied) != _serialize(answer['value']):
                        raise SessionError('Scalar answer differs from its submitted value.')
    elif record['answers']:
        raise SessionError('Preparation answer has no predecessor.')
    if record['version'] >= 2:
        if any(a['provenance'] == 'interpreted_declaration' for a in record['answers']):
            raise SessionError('Source declarations cannot satisfy resource requirements.')
        if 'declarations' in record and interaction.admitted is not None:
            previous = next(i for i in preceding if i.turn_id == record['previous'])
            field = (interaction.admitted.get('continuation') or {}).get('field') or intake_task(preceding, record)
            if field is None or _serialize(record['declarations']) != declaration_changes(
                    previous, interaction, interaction.admitted, field, origin_record(preceding, record)['task']['sources']):
                raise SessionError('Preparation declaration provenance changed.')
    result = observation(interaction)
    if result is not None:
        if result['status'] not in ('READY','NEEDS_INPUT','INVALID'):
            raise SessionError('Invalid preparation disposition.')
        expected = question(record, interaction, result['requirements'], blocked=result['blocked_checks'],
                            status=result['status'], diagnostics=result['diagnostics'])
        if _serialize(result) != expected:
            raise SessionError('Scientific preparation question changed.')
        if result['status'] == 'READY' and result['requirements']:
            raise SessionError('Unresolved requirements cannot be READY.')


from agent.orchestration.preparation_dependencies import operation_sources, operation_dependencies


def active_answers(interactions, record):
    """Reduce answers and source-scoped declaration deltas along one task ledger.

    Requirements carry dependencies from their scientific owner and source
    operands from the compiler graph. This is a projection of that graph, not
    another plan or lifecycle. Invalidated historical answers remain immutable.
    """
    chain, by_id, seen = [record], {i.turn_id:i for i in interactions}, set()
    while chain[-1]['previous'] is not None:
        ref = chain[-1]['previous']
        if ref in seen or ref not in by_id:
            raise SessionError('Broken preparation answer chain.')
        seen.add(ref)
        chain.append(by_id[ref].preparation)
    active = {}
    for row in reversed(chain):
        for change in row.get('declarations', ()):
            paths = source_identities(change['scope']['sources'])
            declaring = by_id.get(change.get('evidence', {}).get('interaction_id'))
            admission = {} if declaring is None else declaring.admitted or {}
            selected = (admission.get('raw_resource_choice') or '').removeprefix('resource.')
            components = (admission.get('raw_resource_evidence', {}).get(selected) or {}).get('components', {})
            def affected(requirement):
                sources = set(requirement.get('source_dependencies', ()))
                if not sources and isinstance(requirement.get('applicability', {}).get('source'), str):
                    sources.add(requirement['applicability']['source'])
                # Pre-migration questions have no graph projection. A matching
                # declaration dependency must be reasked, never blindly replayed.
                source_match = (bool(paths & sources) if 'source_dependencies' in requirement
                                else not sources or bool(paths & sources))
                dependencies = requirement.get('dependencies', ())
                member = change['member']
                declared = any(d.endswith(':declaration:' + member) for d in dependencies)
                reference_change = member in {'resource', 'resource_preference'} and (
                    requirement['port'] in components if components
                    else any(d.endswith(':declaration:assembly') for d in dependencies))
                return source_match and (declared or reference_change or member in {'source', 'members'})
            active = {key: value for key, value in active.items() if not affected(value[1])
                      or (value[0]['kind'] == 'resource' and change['value'] is not None
                          and value[0]['value'].get('coordinates', {}).get(change['member']) == change['value'])}
        for answer in row['answers']:
            question_turn = by_id[answer['question_turn_id']]
            requirement = next(r for r in observation(question_turn)['requirements']
                               if r['requirement_id'] == answer['requirement_id'])
            if answer['kind'] == 'resource' and requirement['port'] == 'reference':
                paths = set(requirement.get('source_dependencies', ()))
                active = {key: value for key, value in active.items()
                    if not (any(d.endswith(':reference:fasta') for d in value[1].get('dependencies', ()))
                            and (answer['step_id'] in value[1].get('source_steps', ())
                                if 'source_steps' in value[1] else not paths or paths & set(value[1].get('source_dependencies', ()))))}
            active[(answer['step_id'], answer['argument'], answer.get('member'))] = (answer, requirement)
    return tuple(active.values())


def resource_bindings(interactions, record):
    result = {}
    for answer, _ in active_answers(interactions, record):
        if answer['kind'] == 'resource' and answer['provenance'] in ('exact_submission', 'interpreted_resource'):
            result.setdefault(answer['step_id'], {})[answer['argument']] = _serialize(answer['value'])
    return result


def intake_task(interactions, record):
    return origin_record(interactions, record)['task'].get('context', {}).get('intake_owner')


def capture_intake(interactions, generation, revision_id, submission, predecessor=None):
    """Capture a canonical input question, never an executable task selection."""
    if predecessor is not None or not interactions:
        return None
    selection = (submission or {}).get('clarification_choice') or {}
    prior = (next((i for i in interactions if i.turn_id == selection.get('question_turn_id')), None)
             if selection else interactions[-1])
    if (prior is not None and (prior.status == 'failed' or (prior.admitted or {}).get('intent') == 'guidance') and prior.preparation is None
            and (prior.snapshot.get('preparation') or {}).get('binding_turn_id')):
        reference = prior.snapshot['preparation']
        prior = next((i for i in interactions if i.turn_id == reference['binding_turn_id']), None)
    if (prior is None or prior.preparation is None or prior.status != 'clarification'
            or prior.base_generation != generation or prior.base_revision_id != revision_id
            or head(interactions, prior.preparation['task_id']) != prior
):
        return None
    return dict(task_id=prior.preparation['task_id'], binding_turn_id=prior.turn_id,
                question_version=observation(prior)['question_version'])


def intake_context(interaction, preceding, *, require_current=True):
    ref = interaction.snapshot.get('preparation')
    if ref is None:
        raise SessionConflictError('No captured preparation task.')
    previous = next((i for i in preceding if i.turn_id == ref['binding_turn_id']), None)
    if (previous is None or previous.preparation is None
            or ref != dict(task_id=previous.preparation['task_id'], binding_turn_id=previous.turn_id,
                           question_version=observation(previous)['question_version'])
            or require_current and head(preceding, ref['task_id']) != previous
            or previous.base_generation != interaction.base_generation
            or previous.base_revision_id != interaction.base_revision_id):
        raise SessionConflictError('Preparation intake question is stale or changed.')
    original = next(i for i in preceding if i.turn_id == previous.preparation['task_origin'])
    return original, previous


def declaration_members(admitted, field, captured_source, registry=None):
    """Resolve the intake's source through its actual registered consumer.

    A source omitted from a declaration may already be selected by a role. The
    attachment list is only an identity catalog, never selection authority.
    """
    declaration = admitted.get(field, {})
    captured = admitted.get(field + '_sources', {})
    handles = ([row['source'] for row in declaration.get('members', ())]
               if field == 'fastq' else [declaration.get('source')])
    if handles == [None] and admitted.get('roles'):
        if registry is None:
            from agent.orchestration.registry import build_default_tool_registry
            registry = build_default_tool_registry()
        from agent.orchestration.registry import ArtifactSemanticKind
        tool = registry.get(admitted['tool'])
        ports = {port.name for port in tool.semantic_planning.consumer_ports
            if any(member.field_name in tool.required_arguments
                and tool.required_arguments[member.field_name].planning is not None
                and ArtifactSemanticKind.RAW_SCATAC in
                    tool.required_arguments[member.field_name].planning.accepted_artifact_kinds
                for member in port.members)}
        handles = sorted({row['source'] for row in admitted['roles']
                          if row['tool'] == tool.name and row['port'] in ports})
        if len(handles) > 1:
            raise SessionConflictError('Declaration requires an exact consumer source selection.')
    members = []
    for handle in handles:
        if handle is None:
            continue
        index = int(handle.split('.')[1])
        catalog = captured.get('members', ())
        if index >= len(catalog):
            raise SessionError('Declaration source is outside its captured members.')
        member = catalog[index]
        # The source owner validates the immutable prefix and explicitly
        # authorized appends. Initial unselected offers are not an admission
        # gate for a file supplied later to answer the same task's prerequisite.
        members.append(member)
    return tuple(members)


def declaration_source(admitted, field, captured_source):
    """Identify only the declared original source, never another offered file."""
    pins = [{key: _serialize(member[key]) for key in
             ('resource_id', 'record_sha256', 'source_path', 'source_sha256') if key in member}
            for member in declaration_members(admitted, field, captured_source)]
    if not pins and captured_source.get('accepted_results'):
        pins = [dict(accepted_binding=_serialize(binding)) for binding in captured_source['accepted_results']]
    if not pins:
        # Accepted-result declarations retain their exact selected result/context
        # identities; an absent source is not an invented input identity.
        pins = [_serialize(admitted.get('annotation_source_evidence', {}))] if field == 'annotation' else []
    if (not pins or any(not pin for pin in pins)) and captured_source.get('source_path') == admitted.get('inputs', {}).get('input_path') and captured_source.get('source_sha256'):
        pins = [_serialize(captured_source)]
    if not pins or any(not pin for pin in pins):
        raise SessionConflictError('Declaration correction has no exact captured scientific source identity.')
    return dict(owner=field, sources=pins)


def declaration_changes(previous, interaction, admitted, field, captured_source):
    before = previous.admitted or {}
    if field not in before or field not in admitted:
        raise SessionError('Declaration has no captured scientific owner.')
    scope = declaration_source(before, field, captured_source)
    if scope != declaration_source(admitted, field, captured_source):
        raise SessionConflictError('Declaration correction changed its scientific source identity.')
    old, new = _serialize(before[field]), _serialize(admitted[field])
    evidence = dict(interaction_id=interaction.turn_id, utterance_sha256=digest(interaction.utterance),
                    addition=_serialize(admitted.get(field + '_addition', {})),
                    unknown_fields=_serialize(admitted.get('unknown_fields', ())))
    return [dict(scope=scope, member=member, old_value=old.get(member), value=new.get(member), evidence=evidence)
            for member in sorted(set(old) | set(new)) if old.get(member) != new.get(member)]


def captured_owner(interaction, preceding):
    """Resolve a captured canonical task's scientific intake owner, without a pending projection."""
    if 'preparation' not in interaction.snapshot:
        return None
    _, previous = intake_context(interaction, preceding)
    return intake_task(preceding, previous.preparation)


def source_context(interaction, preceding):
    """Canonical ancestry for scientific declaration replay, including fresh tasks."""
    record = interaction.preparation
    if record is not None:
        if record['previous'] is None:
            return interaction, None
        return (next(i for i in preceding if i.turn_id == record['task_origin']),
                next(i for i in preceding if i.turn_id == record['previous']))
    return intake_context(interaction, preceding)


def public_question(interaction, preceding):
    """Transient projection of the one captured preparation observation."""
    if 'preparation' not in interaction.snapshot:
        return None
    origin, previous = intake_context(interaction, preceding)
    field = intake_task(preceding, previous.preparation)
    result = dict(handle='@roles' if field in {'roles','fastq','bam','fragments','annotation'} else '@resources',
        field=field or 'preparation', tool=previous.admitted.get('tool'),
        objective=origin.preparation['task']['objective'], task_id=previous.preparation['task_id'],
        missing=[m for r in observation(previous)['requirements'] for m in r.get('messages', ())],
        choices=[dict(handle=c['choice_identity'], label=c['label']) for c in choices(previous) if 'choice_identity' in c],
        resource_options=[_serialize(c) for c in choices(previous)])
    if field == 'roles':
        result.update(required_roles=_serialize(origin.admitted['required_roles']), roles=_serialize(previous.admitted['roles']))
    elif field in {'fastq','bam','fragments','annotation'}:
        result['declarations'] = _serialize(previous.admitted[field])
        result['source_declaration_field'] = field
    requirements = observation(previous)['requirements']
    resource_requirements = {r['requirement_id'] for r in requirements if r['kind'] in ('resource', 'input_resource')}
    result['resource_answer_choices'] = [dict(handle=c['handle'], label=c['label'])
        for c in choices(previous) if c['requirement_id'] in resource_requirements and 'choice_identity' in c]
    if previous.preparation['candidate_origin'] is not None and requirements and all(r['kind']=='scalar' for r in requirements):
        result.update(handle='@parameters', field='parameters',
            missing=[{k:r[k] for k in ('step_id','tool_name','native_function','argument','member')} for r in requirements])
    return result


def parameter_value(interaction, requirement, grounding, registry=None):
    """Replay grounded text using the existing scientific parameter owner."""
    from .dialogue_execution import _bind_arguments
    from .turn_decisions import _scientific_arguments, ExplicitArgument
    if registry is None:
        from agent.orchestration.registry import build_default_tool_registry
        registry = build_default_tool_registry()
    declaration, = _scientific_arguments([_serialize(grounding)])
    if (declaration.tool != requirement['tool_name'] or declaration.argument != requirement['argument']
            or getattr(declaration, 'native_function', None) != requirement['native_function']
            or getattr(declaration, 'step_id', requirement['step_id']) != requirement['step_id']):
        raise SessionError('Parameter declaration changed its consumer scope.')
    if isinstance(declaration, ExplicitArgument) and _serialize(grounding) not in _serialize((interaction.submission or {}).get('parameter_overrides', ())):
        raise SessionError('Structured parameter is not in the received submission.')
    values = _bind_arguments(registry, interaction.utterance, {}, (declaration,))
    if len(values) != 1:
        raise SessionError('Parameter declaration has no single registered operand.')
    value, = values.values()
    if requirement.get('member') is not None:
        value = value[requirement['member']]
    if requirement.get('choices') and value not in requirement['choices']:
        raise SessionError('Parameter value is outside the captured choices.')
    return _serialize(value)


def source_identities(pins):
    """Exact source paths and accepted atomic-output anchors, never display names."""
    result = {pin['source_path'] for pin in pins if pin.get('source_path')}
    from agent.orchestration.preparation_dependencies import accepted_source_identity
    result.update(accepted_source_identity(pin['accepted_binding']) for pin in pins if pin.get('accepted_binding'))
    return result

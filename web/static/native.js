"use strict";

const nativeView = {fields:[]};
const nativeError = error => report(error, "native-error");
const nativeAvailability = () => controls();
const uploadNativeFile = upload;
const nativeOption = (value, label) => { const e = document.createElement('option'); e.value = value; e.textContent = label; return e; };
function nativeMessageOption(value, id) {
  return bindMessage(nativeOption(value, ''), id, nativeLanguage());
}
function nativeMessage(tag, id, css = '') {
  return bindMessage(nativeText(tag, '', css), id, nativeLanguage());
}
function nativeText(tag, text, css = '') {
  const node = document.createElement(tag);
  node.textContent = text;
  node.className = css;
  if (['code', 'pre', 'td'].includes(tag)) node.lang = '';
  return node;
}
const nativeLabel = id => uiMessage(nativeLanguage(), id);
function nativeArgumentLabel(control, id, name) {
  bindMessageLabel(control, id, nativeLanguage(), {name});
}
function nativeField(spec) {
  const {row, enabled, controls, mode, editor, choice, prior, sync} = parameterEditor(spec.name, spec);
  const supply = nativeText('p', '', 'native-argument-state');
  const error = nativeText('p', '', 'native-field-error'); error.hidden = true; error.setAttribute('role', 'alert');
  error.id = 'native-field-error-' + spec.name;
  editor.append(supply, error);
  const language = element('native-package').selectedOptions[0]?.dataset.language;
  const python = language === 'Python', r = language === 'R';
  const formats = [['value','native.value'], ['null','native.nullOption']];
  if (python) formats.push(['saved','native.savedInput'], ['anndata','native.h5adAnndata']);
  if (r) formats.push(['r_matrix','native.h5adRMatrix']);
  formats.push(['text','native.text'], ['json','json'], ['file','native.nativeFileInput'], ['files','native.files'], ['directory','native.directory']);
  if (python || r) formats.push(['dataframe','native.csvTsvDataframe'], ['column','native.csvTsvColumnList'],
    ['matrix','native.csvTsvMatrix'], ['array','native.numericArray'], ['sparse','native.sparseMatrix'], ['numpy','native.numpyArrayFile']);
  if (element('native-package').value === 'epizoo') formats.push(['state_dict','native.uploadedCheckpointStateDictionary'],
    ['library_state_dict','native.libraryCheckpointStateDictionary']);
  formats.push(['output','native.managedOutputFilename'], ['outputDirectory','native.outputDirectory']);
  for (const [key, label] of formats) mode.append(key === 'json' ? nativeOption(key,'JSON') : nativeMessageOption(key, label));
  if (python) mode.append(nativeOption('tuple','tuple'), nativeOption('mapping','dict · [[key, value], …]'), nativeOption('float32','NumPy float32'));
  if (r) mode.append(nativeOption('rds','RDS'), nativeOption('vector','vector'), nativeOption('list','list'));
  const modelPackage = ['epiagent','epizoo'].includes(element('native-package').value);
  if (modelPackage) mode.append(nativeMessageOption('weights','native.weights'));
  if (element('native-package').value === 'epiagent') mode.append(nativeOption('classifier','classifier · JSON'));
  const fn = element('native-function').value;
  const trainer = modelPackage && spec.name === 'self' && fn.startsWith('train.');
  const modelInput = ['model','seam_model'].includes(spec.name) || (spec.name === 'self' && modelPackage && !trainer);
  const sequenceModel = spec.input_kind === 'epizoo_seq_model' || ['inference.seq.predict_seq_accessibility','inference.track.predict_genomic_track'].includes(fn) || fn.includes('EpiZooSeqTrainer');
  const construction = {model:'native.modelFromLibrary',seam_model:'native.seamCheckpointFromLibrary',dataloader:'native.nativeDataloader',train_dataloader:'native.nativeDataloader',self:'native.epizooTrainer'};

  const goStudy = spec.input_kind === 'goea_study';
  const genomeInput = spec.input_kind === 'genome_reference';
  if (genomeInput) { mode.append(nativeMessageOption('library_genome', 'native.indexedReferenceGenome')); mode.value = 'library_genome'; }
  const sequenceTokenizer = spec.input_kind === 'seam_tokenizer';
  if (sequenceTokenizer) { mode.append(nativeMessageOption('seam_tokenizer', 'native.pinnedDnabert2Tokenizer')); mode.value = 'seam_tokenizer'; }
  if (spec.configuration) {
    mode.append(nativeOption('configuration',spec.configuration + ' · JSON'));
    mode.value = 'configuration';
  }
  const sequenceConfig = spec.input_kind === 'seam_config';
  if (sequenceConfig) {
    mode.append(nativeMessageOption('construction', 'native.pinnedSeamConfiguration'));
    mode.value = 'construction';
  }
  if (goStudy) {
    mode.append(nativeMessageOption('goea_study', 'native.libraryGoStudy'));
    mode.value = 'goea_study';
  }
  if (modelPackage && construction[spec.name] && (spec.name !== 'self' || trainer)) {
    mode.append(nativeMessageOption('construction', construction[spec.name]));
    mode.value = 'construction';
  }
  if (modelInput && spec.name === 'self') mode.value = 'weights';
  if (spec.name === 'state_dict' && modelPackage) mode.value = 'state_dict';
  if (spec.name === 'classifier_model' && modelPackage) mode.value = 'classifier';
  const objectInput = spec.required && (/AnnData/.test(spec.annotation) || ['adata', 'data'].includes(spec.name));
  if (objectInput && python) mode.value = 'anndata';
  if (spec.input_kind === 'file') mode.value = spec.kind === 'list' ? 'files' : 'file';
  if (spec.input_kind === 'directory') mode.value = 'directory';
  if (spec.input_kind === 'dataframe') mode.value = 'dataframe';
  if (r && /^(input|in)[._]?files$/i.test(spec.name)) mode.value = 'files';
  if (spec.input_kind === 'output_directory') mode.value = 'outputDirectory';
  if (spec.input_kind === 'output') mode.value = 'output';
  if (python && spec.annotation === 'torch.Tensor') mode.value = 'array';
  if (spec.parameter_kind === 'VAR_KEYWORD' || spec.parameter_kind === 'VAR_POSITIONAL') mode.value = 'json';
  if (language !== 'CLI' && mode.value === 'value' && !spec.required && spec.default_known && spec.default === null) mode.value = 'null';
  const value = document.createElement(['list','dict','value'].includes(spec.kind) ? 'textarea' : 'input');
  nativeArgumentLabel(value, "native.argumentValue", spec.name);
  const initial = spec.default_known ? inputText(spec.kind, spec.default) : '';
  value.value = mode.value === 'value' ? initial : '';
  if (['value','list','dict'].includes(spec.kind)) bindPlaceholder(value, 'native.jsonValueListOrObject', nativeLanguage());
  else value.placeholder = spec.kind;
  const files = [];
  function fileControl(name, label) {
    const source = document.createElement('select'); source.className = 'native-wide';
    const upload = document.createElement('input'); upload.type = 'file'; upload.hidden = true;
    const browse = nativeMessage('button', label, 'secondary native-wide');
    browse.type = 'button'; browse.addEventListener('click', () => upload.click());
    nativeArgumentLabel(source, 'native.argumentSource', name);
    for (const field of [upload, browse]) nativeArgumentLabel(field, 'native.argumentUpload', name);
    const file = {source, upload, browse};
    files.push(file);
    upload.addEventListener('change', () => uploadFiles(file));
    return file;
  }
  const {source, upload, browse} = fileControl(spec.name, 'attachment.upload');
  const weights = trainer && fileControl('model', 'native.uploadWeights');
  const embeddings = (trainer || modelInput) && element('native-package').value === 'epizoo' &&
    fileControl('group_embeddings', 'native.uploadEmbeddings');
  const validation = trainer && fn.includes('AnnotationTrainer') && fileControl('val_loader', 'native.uploadValidation');
  const separator = document.createElement('select'); nativeArgumentLabel(separator, "native.argumentTableFormat", spec.name);
  separator.append(nativeMessageOption(',', 'native.csvCommaSeparated'), nativeMessageOption('\t', 'native.tsvTabSeparated'));
  const column = document.createElement('input');
  bindPlaceholder(column, 'native.exactColumnName', nativeLanguage());
  nativeArgumentLabel(column, "native.argumentColumn", spec.name);
  const sparseFormat = document.createElement('select'); nativeArgumentLabel(sparseFormat, "native.argumentSparseFormat", spec.name);
  sparseFormat.append(nativeOption('mtx', 'Matrix Market'), nativeOption('npz', 'SciPy NPZ'));
  const orientation = document.createElement('select'); nativeArgumentLabel(orientation, "native.argumentMatrixOrientation", spec.name);
  orientation.append(nativeMessageOption('unchanged', 'native.cellsFeatures'), nativeMessageOption('transpose', 'native.featuresCellsTranspose'));
  const members = [];
  const selection = nativeText('div', '', 'native-wide native-members');
  const save = document.createElement('input'); save.type = 'checkbox';
  const saveLabel = nativeText('label', '', 'native-wide');
  saveLabel.append(save, nativeMessage('span','native.saveAfter'));
  function renderSelection() {
    selection.replaceChildren();
    for (const [index, item] of members.entries()) {
      const line = nativeText('div', '');
      if (mode.value === 'files') {
        for (const action of ['↑', '×']) {
          const button = nativeText('button', action, 'secondary');
          button.type = 'button'; button.disabled = action === '↑' && index === 0;
          nativeArgumentLabel(button, action === '↑' ? 'native.moveUp' : 'native.remove', item.label);
          button.onclick = () => {
            members.splice(index, 1);
            if (action === '↑') members.splice(index - 1, 0, item);
            renderSelection();
          };
          line.append(button);
        }
      }
      line.append(nativeText('code', item.relative_path || item.label));
      selection.append(line);
    }
  }
  const modelChoice = document.createElement('select');
  bindMessageLabel(modelChoice, 'native.model', nativeLanguage());
  modelChoice.append(nativeMessageOption('', 'native.model'));
  if (trainer) modelChoice.append(nativeMessageOption('weights', 'native.weights'));
  for (const model of (nativeView.models || []).filter(m => m.package === element('native-package').value
    && (!sequenceModel || ['sequence_predictor','seam'].includes(m.kind))
    && (spec.input_kind !== 'seam_model' || m.kind === 'seam')))
    modelChoice.append(nativeOption(model.id, model.label));
  const genomeChoice = document.createElement('select');
  genomeChoice.hidden = !genomeInput;
  if (genomeInput) {
    bindMessageLabel(genomeChoice, 'native.reference', nativeLanguage());
    genomeChoice.append(nativeMessageOption('', 'native.selectReferenceGenome'),
      ...(nativeView.genomes || []).map(genome => nativeOption(genome.id, genome.label + ' · ' + genome.assembly)));
  }
  const goOntology = document.createElement('select');
  const goAnnotation = document.createElement('select');
  for (const [field, kind, label] of [[goOntology, 'go_ontology', 'native.goOntology'], [goAnnotation, 'go_annotation', 'native.goAnnotation']]) {
    bindMessageLabel(field, label, nativeLanguage());
    field.append(nativeMessageOption('', kind === 'go_ontology' ? 'native.selectGoOntology' : 'native.selectGoAnnotation'));
    for (const ref of (nativeView.goReferences || []).filter(r => r.kind === kind))
      field.append(nativeOption(ref.id, ref.label + ' · ' + ref.version));
    field.hidden = !goStudy;
  }
  if (goStudy) {
    bindPlaceholder(value, 'native.populationGeneIdsAsAJsonList', nativeLanguage());
    bindMessageLabel(value, 'native.populationIds', nativeLanguage());
  }
  const goOptions = document.createElement('textarea');
  bindMessageLabel(goOptions, 'native.constructor', nativeLanguage());
  bindPlaceholder(goOptions, 'native.constructorHint', nativeLanguage());
  goOptions.hidden = !goStudy;
  const recipe = nativeText('details', '', 'native-recipe native-wide');
  recipe.append(nativeText('summary', 'JSON'));
  function auxiliaryFiles() {
    const constructing = mode.value === 'construction';
    const useWeights = mode.value === 'weights' || (trainer && constructing && modelChoice.value === 'weights');
    let showEmbeddings = false;
    if (embeddings && (useWeights || (constructing && nativeView.models.some(m => m.id === modelChoice.value && m.kind === 'seam')))) {
      try {
        const options = JSON.parse(value.value);
        const model = trainer && constructing ? options.model : options;
        showEmbeddings = model?.architecture === 'EpiZooSeq' && !Object.hasOwn(model, 'group_embeddings');
      } catch { showEmbeddings = !embeddings.browse.hidden; }
      if (!showEmbeddings) embeddings.source.value = '';
    }
    for (const [file, show] of [[weights, constructing && useWeights],
        [embeddings, showEmbeddings],
        [validation, constructing]]) {
      if (!file) continue;
      file.browse.hidden = !show;
      nativeRefreshSource(file);
    }
  }
  const update = () => {
    const constructing = mode.value === 'construction';
    modelChoice.hidden = mode.value !== 'library_state_dict' && (!constructing || !(modelInput || spec.name === 'self'));
    genomeChoice.hidden = mode.value !== 'library_genome';
    goOntology.hidden = goAnnotation.hidden = goOptions.hidden = mode.value !== 'goea_study';
    upload.multiple = ['directory','files'].includes(mode.value);
    upload.webkitdirectory = mode.value === 'directory';
    saveLabel.hidden = ['output','outputDirectory','text','null','goea_study','seam_tokenizer','library_genome'].includes(mode.value) ||
      (mode.value === 'value' && ['string','boolean','integer','number'].includes(spec.kind)) ||
      (constructing && !modelInput && !trainer) ||
      (language === 'CLI' && !['MACS3','bedtools'].includes(element('native-package').value)) ||
      (language === 'CLI' && !['file','files','directory'].includes(mode.value));
    const annotationTrainer = fn.includes('AnnotationTrainer');
    const cancerTrainer = fn.includes('EpiZooCancerTrainer');
    const rdi = fn.endsWith('for_RDI');
    const osp = fn.endsWith('for_OSP');
    const sca = annotationTrainer || fn.endsWith('for_SCA');
    if (mode.value === 'configuration') value.value = '{}';
    if (constructing && !value.value && modelInput) {
      value.value = JSON.stringify(sequenceModel ? {architecture:'EpiZooSeq'} : osp ? {architecture:'EpiAgent_OSP'} : rdi ? {architecture:'EpiAgent_BC',batch_num:2} : fn.endsWith('for_SCA') ? {architecture:'EpiAgent_supervised',classes:[]} : {});
      value.title = nativeLabel("native.modelOptions");
    }
    if (constructing && sequenceModel && !sequenceConfig && !value.value && !modelInput) {
      const loader = {sequences:[],options:{batch_size:1}};
      value.value = JSON.stringify(trainer ? {model:{architecture:'EpiZooSeq'},loader,config:{}} : loader, null, 2);
    }
    if (constructing && !value.value && !modelInput && !sequenceConfig) {
      const joint = element('native-package').value === 'epizoo';
      const training = element('native-function').value.includes('train.');
      const loader = {options:{dataset:joint ? (training ? 'CellDataset' : 'InferenceCellDataset') : (training ? 'CellDatasetForUFE' : 'CellDataset'),
          sentence_key:joint ? 'cell_indices' : 'cell_sentences', batch_size:1}};
      if (osp) {
        loader.options.dataset = 'CellDatasetForOSP';
        loader.options.condition_column = 'condition';
      }
      if (rdi) {
        loader.options.dataset = training ? 'CellDatasetForRDI' : 'TestCellDatasetForRDI';
        loader.options.batch_column = 'batch_ids';
      }
      if (sca) {
        loader.options.dataset = joint ? 'CellDatasetAnno' : 'CellDatasetForSCA';
        loader.options.label_column = '';
        loader.options.classes = [];
      }
      if (joint && !sca) loader.options.species = 0;
      if (cancerTrainer) {
        loader.options.dataset = 'CellDatasetCancer';
        loader.options.cancer_column = 'cancer_type_id';
      }
      if (fn.includes('EpiZooXPostTrainer')) {
        loader.options.dataset = 'CellDatasetX';
        delete loader.options.species;
      } else if (joint && training && !sca && spec.dataset_defaults) {
        loader.options.dataset_kwargs = {...spec.model_dimensions};
        const defaults = spec.dataset_defaults;
        value.dataset.presentationTitle = "native.datasetDimensions";
        value.presentationTitleSlots = {human: defaults.human_num_ccres, mouse: defaults.mouse_num_ccres};
        value.title = uiMessage(nativeLanguage(), value.dataset.presentationTitle, value.presentationTitleSlots);
      }
      value.value = JSON.stringify(spec.name === 'self' ?
        {model:{
          ...(annotationTrainer ? {architecture:'EpiZooAnno',classes:[]} : {}),
          ...(cancerTrainer ? {architecture:'EpiZooCancer',cancer_labels:[]} : {})},loader,config:{},lora:{}} : loader, null, 2);
    }
    if (mode.value === 'classifier' && !value.value) value.value = '{"embedding_dim":512,"num_classes":2}';
    if (mode.value === 'weights' && !value.value) value.value = JSON.stringify(sequenceModel
      ? {architecture:'EpiZooSeq',config:{}} : spec.name === 'self'
        ? {architecture:'EpiZooX',config:{}} : {}, null, 2);
    const file = ['saved','weights','anndata','r_matrix','dataframe','column','matrix','sparse','numpy','file','rds','state_dict'].includes(mode.value);
    if (trainer) bindMessage(browse, constructing ? 'native.uploadCells' : 'attachment.upload', nativeLanguage());
    const loaderFile = constructing && !modelInput && !sequenceConfig && !sequenceModel;
    browse.hidden = !file && !loaderFile && !upload.multiple;
    nativeRefreshSource(files[0]);
    auxiliaryFiles();
    recipe.hidden = !constructing || sequenceConfig;
    if (!recipe.hidden) recipe.append(value);
    else if (recipe.contains(value)) controls.insertBefore(value, choice);
    value.rows = constructing ? 10 : 2;
    separator.hidden = !['dataframe','column','matrix'].includes(mode.value); column.hidden = mode.value !== 'column';
    orientation.hidden = mode.value !== 'r_matrix';
    sparseFormat.hidden = mode.value !== 'sparse';
    value.hidden = (constructing && sequenceConfig) || !['configuration','weights','classifier','value','text','json','tuple','mapping','list','vector','array','float32','output','outputDirectory','construction','goea_study'].includes(mode.value) || mode.value === 'value' && spec.kind === 'boolean';
    choice.hidden = mode.value !== 'value' || !choice.options.length;
    if (!choice.hidden) value.hidden = true;
    mode.classList.toggle('native-wide', (value.hidden || value.tagName === 'TEXTAREA') && choice.hidden);
    updateSupply();
  };
  function updateSupply() {
    const uploading = files.some(f => f.upload.disabled);
    for (const file of files) file.browse.disabled = uploading;
    sync();
    const empty = !value.value && (mode.value === 'text' || mode.value === 'value' && spec.kind === 'string' && !spec.choices?.length);
    supply.hidden = !enabled.checked || !uploading && !empty;
    if (!supply.hidden) bindMessage(supply, uploading ? 'native.uploading' : 'native.emptyString', nativeLanguage());
  }
  function construct() {
    if (sequenceConfig) return {adapter:'seam_config'};
    const options = JSON.parse(value.value);
    const fromWeights = mode.value === 'weights';
    function model(settings) {
      const file = fromWeights ? source : weights && modelChoice.value === 'weights' ? weights.source : null;
      const result = {...settings, ...(file ? {adapter:'weights',resource_id:file.value}
        : {adapter:'model',model_resource_id:modelChoice.value})};
      if (embeddings && !embeddings.browse.hidden && embeddings.source.value && !Object.hasOwn(result, 'group_embeddings'))
        result.group_embeddings = {resource_id:embeddings.source.value};
      return result;
    }
    if (modelInput || fromWeights) return model(options);
    const loader = sequenceModel ? {...(trainer ? options.loader : options),adapter:'sequence_loader'}
      : {adapter:'cell_loader',resource_id:source.value,options:(trainer ? options.loader : options).options};
    if (!trainer) return loader;
    const result = {...options,adapter:sequenceModel ? 'sequence_trainer' : 'trainer',model:model(options.model),loader};
    if (validation && validation.source.value) result.val_loader = {
      adapter:'cell_loader',resource_id:validation.source.value,options:options.val_loader?.options || loader.options};
    return result;
  }
  const showError = (editor, message) => {
    if (recipe.contains(editor)) recipe.open = true;
    error.hidden = false; error.textContent = message;
    editor.setAttribute('aria-invalid', 'true'); editor.setAttribute('aria-describedby', error.id);
  };
  enabled.addEventListener('change', updateSupply);
  const clearError = event => {
    if (error.hidden) return;
    const invalid = controls.querySelector('[aria-invalid]');
    if (event.target !== invalid && event.target !== upload && event.target !== mode && event.target !== enabled) return;
    invalid?.removeAttribute('aria-invalid'); invalid?.removeAttribute('aria-describedby');
    error.hidden = true; error.textContent = '';
  };
  row.addEventListener('input', clearError, true);
  row.addEventListener('change', clearError, true);
  modelChoice.addEventListener('change', () => {
    if (weights) weights.source.value = '';
    if (embeddings) embeddings.source.value = '';
    auxiliaryFiles();
  });
  mode.addEventListener('change', () => {
    members.length = 0; renderSelection();
    for (const file of files) file.source.value = '';
    modelChoice.value = genomeChoice.value = goOntology.value = goAnnotation.value = goOptions.value = '';
    value.title = ''; delete value.dataset.presentationTitle;
    value.value = mode.value === 'value' ? initial : '';
    column.value = ''; separator.selectedIndex = sparseFormat.selectedIndex = orientation.selectedIndex = 0;
    choice.value = prior;
    update();
  });
  value.addEventListener('input', () => { updateSupply(); auxiliaryFiles(); });
  async function uploadFiles({upload, source, browse}) {
    const files = Array.from(upload.files);
    if (!files.length) return;
    const sessionId = state.native.id;
    upload.disabled = mode.disabled = true; nativeAvailability(); nativeError(null);
    updateSupply();
    if (mode.value !== 'files') {
      members.length = 0;
      source.value = '';
      source.dispatchEvent(new Event('change'));
      renderSelection();
    }
    try {
      const batch = [];
      for (const file of files) {
        if (mode.value === 'directory' && file.size === 0) {
          batch.push({empty:true, relative_path:file.webkitRelativePath});
          continue;
        }
        const saved = await uploadNativeFile(state.native, file);
        if (sessionId !== state.native.id || !row.isConnected) return;
        const data = {resource_id:saved.id};
        batch.push({resource_id:data.resource_id, label:state.native.objects.length + '. ' + file.name, relative_path:file.webkitRelativePath});
      }
      for (const field of nativeView.fields) field.files.forEach(nativeRefreshSource);
      if (upload.multiple) { members.push(...batch); renderSelection(); }
      else if (!browse.hidden) {
        source.value = batch[0].resource_id;
        source.dispatchEvent(new Event('change', {bubbles:true}));
      }
    } catch (error) { if (row.isConnected && sessionId === state.native.id) showError(browse, error.message); }
    finally { upload.value = ''; upload.disabled = mode.disabled = false; updateSupply(); nativeAvailability(); }
  }
  for (const control of [modelChoice, genomeChoice, goOntology, goAnnotation, goOptions]) control.classList.add('native-wide');
  controls.append(goOntology, goAnnotation, goOptions, genomeChoice, mode, value, choice, source, upload, browse, selection, separator, column, sparseFormat, orientation, modelChoice, recipe, saveLabel);
  for (const file of files.slice(1)) recipe.before(file.source, file.upload, file.browse);
  (spec.required ? element('native-inputs') : element('native-fields')).append(row); update();
  return {spec, enabled, mode, value, files, weights, embeddings, construct, upload, browse, showError, genomeChoice, goOntology, goAnnotation, goOptions, choice, source, separator, column, sparseFormat, orientation, members, save, saveLabel, modelChoice};
}

// Prefill "save after" from the same in-place hints as the batch executor.
// The user can override the suggestion. Return values are unknown before a call.
function bindSaveInputs(fields) {
  for (const row of fields) {
    if (!row.spec.save_when) continue;
    const conditions = Object.entries(row.spec.save_when)
      .filter(([key])=>key!=="return").map(([key,want])=>[fields.find(f=>f.spec.name===key),want]);
    let edited = false;
    row.save.onchange = () => { edited = true; };
    const update = () => {
      if (!edited) row.save.checked = conditions.every(([f,want])=>f && (f.enabled.checked
        ? f.mode.value==="value" && f.choice.value===JSON.stringify(want)
        : f.spec.default===want));
    };
    for (const [field] of conditions) {
      if (field) for (const input of [field.enabled,field.mode,field.choice]) input.addEventListener("change",update);
    }
    update();
  }
}

function nativeRefreshSource({source, upload, browse}) {
  const resources = [...state.native.objects.filter(o=>o.file || o.format==="directory"), ...state.resources];
  source.hidden = browse.hidden || upload.multiple || !resources.length;
  if (source.hidden) return;
  const value = source.value;
  source.replaceChildren(nativeMessageOption('', 'native.chooseAnUploadedFile'),
    ...resources.map((r,i) => nativeOption(r.id, (i+1)+'. '+(r.name ? fileName(state.native,r,nativeLanguage()) : r.summary))));
  source.value = value;
}
// Resolve siblings only for an explicitly selected checkpoint from one operation.
function bindCheckpoint(fn) {
  const field=name=>nativeView.fields.find(row=>row.spec.name===name);
  const resume=field("resume_checkpoint");
  if (!resume) return;
  const architecture=fn.endsWith("for_OSP")?"EpiAgent_OSP":fn.endsWith("for_RDI")?"EpiAgent_BC":
    fn.endsWith("for_SCA")?"EpiAgent_supervised":"EpiAgent";
  const model=field("model"), classifier=field("classifier_model");
  const automatic=new Set();
  for (const row of [model,classifier].filter(Boolean)) {
    // A manual choice, including an upload, now belongs to the user.
    for (const control of [row.source,row.mode]) control.addEventListener("change",()=>automatic.delete(row));
  }
  function syncCheckpoint() {
    for (const row of automatic) row.source.value="";
    automatic.clear();
    delete resume.history;
    if (!resume.enabled.checked || resume.mode.value!=="file") return;
    const marker=state.native.objects.find(o=>o.id===resume.source.value);
    if (!marker?.producer || !marker.name.endsWith(".pt")) return;
    const stem=marker.name.slice(0,-3);
    const related=name=>state.native.objects.find(o=>o.producer===marker.producer && o.name===name);
    function setWeights(row,name,arch) {
      if (!row) return;
      let settings;
      try { settings=JSON.parse(row.value.value); } catch {}
      if (row.mode.value!=="weights") {
        const checked=row.save.checked;
        row.mode.value="weights";
        row.mode.dispatchEvent(new Event("change"));
        row.save.checked=checked;
        row.value.value=JSON.stringify({architecture:arch,config:settings?.config,device:settings?.device});
      } else if (settings && !settings.architecture) {
        row.value.value=JSON.stringify({...settings,architecture:arch});
      }
      row.source.value=related(name)?.id||"";
      if (row.source.value) automatic.add(row);
    }
    setWeights(model,stem+".pth",architecture);
    setWeights(classifier,stem==="model"?"classifier.pth":stem+"_classifier.pth","classifier");
    const history=related("training.csv");
    if (history) resume.history={marker:marker.id,resource_id:history.id};
  }
  for (const control of [resume.source,resume.enabled,resume.mode])
    control.addEventListener("change",syncCheckpoint);
}

function installedCall() {
  let field, editor;
  const body = {package:packageMenu.value, function:functionMenu.value, inputs:{}, parameters:{}, outputs:{}, save_inputs:[]};
  try {
    for (const row of nativeView.fields) {
      if (!row.enabled.checked) continue;
      field = row;
      const key = row.spec.name, mode = row.mode.value;
      editor = row.value;
      if (mode === 'value') editor = row.choice.hidden ? row.value : row.choice;
      if (row.save.checked && !row.saveLabel.hidden) body.save_inputs.push(key);
      if (mode === 'library_genome') editor = row.genomeChoice;
      if (!editor.hidden && !editor.validity.valid) throw new Error(editor.validationMessage);
      if (mode === 'null' || mode === 'text') body.parameters[key] = readValue(mode, editor);
      else if (mode === 'output') body.outputs[key] = row.value.value;
      else if (mode === 'outputDirectory') body.outputs[key] = {directory:row.value.value};
      else if (mode === 'directory' || mode === 'files') {
        editor = row.browse;
        if (!row.members.length) throw new Error(uiMessage(nativeLanguage(), 'native.chooseFile', {name:key}));
        // webkitRelativePath includes the selected folder. The mount already represents it.
        body.inputs[key] = {adapter:mode, members:row.members.map(({resource_id, relative_path, empty}) =>
          mode === 'files' ? {resource_id} :
            {resource_id, relative_path:relative_path.slice(relative_path.indexOf('/') + 1), empty})};
      }
      else if (['array','float32','json','tuple','mapping','list','vector'].includes(mode)) {
        JSON.parse(row.value.value);
        const adapter = mode === 'json' ? 'value' : mode === 'float32' ? 'array' : mode;
        body.inputs[key] = {adapter, json:row.value.value};
        if (mode === 'float32') body.inputs[key].dtype = 'float32';
      }
      else if (mode === 'value') {
        const parsed = readValue(row.choice.hidden ? row.spec.kind : "choice", editor);
        if (parsed !== null && typeof parsed === 'object' || typeof parsed === 'number' && !row.spec.choices?.length)
          body.inputs[key] = {adapter:'value', json:row.value.value};
        else body.parameters[key] = parsed;
      }
      else if (mode === 'classifier' || mode === 'configuration') body.inputs[key] = {adapter:mode, config:JSON.parse(row.value.value)};
      else if (mode === 'seam_tokenizer') body.inputs[key] = {adapter:mode};
      else if (mode === 'library_genome') {
        if (!row.genomeChoice.value) throw new Error(nativeLabel("native.selectGenome"));
        body.inputs[key] = {adapter:mode, resource_id:row.genomeChoice.value};
      }
      else if (mode === 'library_state_dict') body.inputs[key] = {adapter:mode, model_resource_id:row.modelChoice.value};
      else if (mode === 'goea_study') {
        const population = JSON.parse(row.value.value);
        editor = row.goOptions;
        body.inputs[key] = {adapter:mode, ontology_resource:row.goOntology.value, annotation_resource:row.goAnnotation.value,
          population, options:JSON.parse(row.goOptions.value || '{}')};
      }
      else {
        for (const file of row.files) {
          if (file.browse.hidden || file !== row.files[0] && file !== row.weights) continue;
          editor = file.source.hidden ? file.browse : file.source;
          if (!file.source.value) throw new Error(uiMessage(nativeLanguage(), 'native.chooseFile', {name:key}));
        }
        editor = row.value;
        body.inputs[key] = ['construction','weights'].includes(mode) ? row.construct() : {adapter:mode, resource_id:row.source.value};
        if (mode==="file" && row.history?.marker===row.source.value)
          body.inputs[key].history={resource_id:row.history.resource_id};
        if (['dataframe','matrix','column'].includes(mode)) body.inputs[key].separator = row.separator.value;
        if (mode === 'column') body.inputs[key].column = row.column.value;
        if (mode === 'sparse') body.inputs[key].format = row.sparseFormat.value;
        if (mode === 'r_matrix') { body.inputs[key].format = 'h5ad'; body.inputs[key].orientation = row.orientation.value; }
      }
    }
    return body;
  } catch (error) {
    if (field) {
      for (let group=editor.closest('details'); group; group=group.parentElement.closest('details')) group.open=true;
      field.showError(editor,error.message);
      editor.focus();
    }
    throw error;
  }
}

function nativeFacts(container, entries) {
  const list = nativeText('dl', '', 'session-summary');
  for (const [label, value] of entries) {
    if (value == null || value === '') continue;
    list.append(nativeMessage('dt', label), nativeText('dd', value));
  }
  if (list.childElementCount) container.append(list);
}
function nativeRenderValue(container, value, image) {
  const type = value.type?.split('.').pop();
  const identity = [type, value.shape?.join(' × '), value.dtype !== type && value.dtype].filter(Boolean).join(' · ');
  if (value.encoding !== 'json' && identity) container.append(nativeText('code', identity));
  if (value.encoding === 'summary') {
    container.append(nativeMessage('p', 'native.typeOnly', 'muted small'));
    return;
  }
  if (value.encoding === 'matplotlib') {
    image(container, value.file);
    if (value.limitation) container.append(nativeMessage('p', 'native.figurePreviewOnly', 'muted small'));
  }
  if (value.encoding === 'r') {
    nativeFacts(container, [['native.rType', value.r_type], ['native.classes', value.classes?.join(', ')],
      ['native.slots', value.slots?.join(', ')], ['native.names', value.names?.join(', ')]]);
    if (value.restoration) container.append(nativeMessage('p', 'native.rdsRestoration', 'muted small'));
  }
  if (['dataframe','series','polars'].includes(value.encoding) && value.preview) {
    const polars = value.encoding === 'polars';
    const data = polars ? null : JSON.parse(value.preview);
    const columns = polars ? Object.keys(value.preview[0] || {}) : data.columns || [data.name ?? nativeLabel('native.value')];
    const rows = polars ? value.preview.map(row => columns.map(name => row[name])) : data.data;
    const table = document.createElement('table');
    const region = nativeText('div', '', 'native-table');
    region.tabIndex = 0; region.setAttribute('role', 'region'); region.setAttribute('aria-label', identity);
    const caption = table.createCaption();
    bindLocaleText(caption, nativeLanguage(),
      locale => uiMessage(locale, 'native.previewRows') + ' '
        + new Intl.NumberFormat(displayLocale(locale)).format(rows.length));
    const header = table.createTHead().insertRow();
    const numeric = columns.map((_, i) => rows.some(row => typeof (Array.isArray(row) ? row[i] : row) === 'number') &&
      rows.every(row => { const item = Array.isArray(row) ? row[i] : row; return item == null || typeof item === 'number'; }));
    if (data?.index) {
      const th = nativeText('th', data.index_name ?? nativeLabel('native.index')); th.scope = 'col'; header.append(th);
    }
    for (const [i, label] of columns.entries()) {
      const th = nativeText('th', String(label), numeric[i] ? 'numeric' : ''); th.scope = 'col'; header.append(th);
    }
    const body = table.createTBody();
    rows.forEach((values, i) => {
      const row = body.insertRow();
      if (data?.index) { const index = nativeText('th', String(data.index[i])); index.scope = 'row'; row.append(index); }
      (Array.isArray(values) ? values : [values]).forEach((item, j) => {
        row.append(nativeText('td', typeof item === 'string' ? item : JSON.stringify(item), numeric[j] ? 'numeric' : ''));
      });
    });
    region.append(table); container.append(region);
  } else if (value.preview !== undefined) container.append(nativeText('pre', typeof value.preview === 'string' ? value.preview : JSON.stringify(value.preview, null, 2)));
  if (value.items) {
    for (const [i, item] of value.items.entries()) {
      container.append(nativeText('h5', value.encoding === 'dict' ? JSON.stringify('value' in item.key ? item.key.value : item.key) : value.fields?.[i] ?? nativeLabel('native.member') + ' ' + i));
      nativeRenderValue(container, value.encoding === 'dict' ? item.value : item, image);
    }
    if (!value.items.length) container.append(nativeMessage('p', 'native.emptyCollection', 'muted small'));
  }
  if (value.encoding === 'json') container.append(nativeText('pre', JSON.stringify(value.value, null, 2)));
  if (!value.shape && !value.file && !value.items && value.preview === undefined && value.encoding !== 'json') {
    container.append(nativeMessage('p', 'native.previewUnavailable', 'muted small'));
  }
  if (value.length !== undefined) nativeFacts(container, [['native.length', value.length]]);
}

async function renderNativeValue(chat,file,section) {
  try {
    const call = {preview:await api(fileUrl(chat,file)+"?preview=true")};
    const image=(parent,name)=>{
      const figure=chat.objects.find(o=>o.task_id===file.task_id && o.name===name);
      if (figure) {
        const existing=Array.from(section.parentElement.children).find(el=>el.dataset.object===figure.id);
        parent.append(existing||preview(chat,figure));
      }
    };
    for (const [name, message] of Object.entries(call.preview.export_errors || {})) {
      section.append(bindLocaleText(nativeText('p', '', 'turn-error'), nativeLanguage(),
        locale => uiMessage(locale, 'native.exportError') + ' · ' + name + ' · ' + message));
    }
    const values = [[null, call.preview.return_value], ...Object.entries(call.preview.modified_inputs || {})];
    const rendered = new Map();
    for (const [name, value] of values) {
      const heading = name === null ? nativeMessage('span', 'native.returnValue')
        : bindLocaleText(nativeText('span', ''), nativeLanguage(),
          locale => uiMessage(locale, 'native.savedInput') + ' · ' + name);
      if (value?.file && rendered.has(value.file)) {
        const original = rendered.get(value.file);
        original.append(' · ', heading);
        continue;
      }
      const title = nativeText('h4', '');
      title.append(heading); section.append(title);
      if (value?.file) rendered.set(value.file, title);
      if (value) {
        try {
          nativeRenderValue(section, value, image);
          if (value.file?.startsWith("completed/") && file.producer) {
            const name=value.file.slice("completed/".length);
            const weights=chat.objects.filter(o=>o.producer===file.producer && o.name===name);
            if (weights.length===1) section.append(download(chat,weights[0]));
          }
        } catch { section.append(nativeMessage('p', 'native.previewUnavailable', 'turn-error')); }
      } else section.append(nativeMessage('p', 'native.previewUnavailable', 'muted small'));
    }

  } catch(error) {section.append(nativeText("p",error.message,"turn-error"));}
}

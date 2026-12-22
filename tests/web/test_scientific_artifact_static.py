"""Result placement and direct browser delivery for reviewed scientific files."""
from pathlib import Path


STATIC = Path(__file__).resolve().parents[2] / 'src' / 'agent' / 'web' / 'static'


def test_dialogue_keeps_result_navigation_without_a_duplicate_download_inventory():
    source = (STATIC / 'app.js').read_text()
    history = source[source.index('function renderHistory'):source.index('function updateControls')]
    assert 'loadRequestedArtifacts(turn)' in history
    assert 'appendScientificFiles' not in history
    assert 'message-artifacts' not in history
    assert 'buttons.append(result)' in history and 'buttons.append(button)' in history
    assert history.index('actions.append(buttons)') < history.index('(liveHere ? stages : actions).append(progress)')


def test_download_uses_server_descriptor_identity_and_normal_browser_attachment():
    source = (STATIC / 'app.js').read_text()
    files = source[source.index('function scientificArtifactPath'):source.index('function renderArtifacts')]
    assert 'scientificArtifactPath(sessionId, file.revision_id, file.handle, file.turn_id)' in files
    assert 'download.download = artifact.filename' in files
    assert 'bindLocaleText(name, language, filename)' in files
    assert 'name.title = artifact.filename' in files
    assert 'formatBytes(artifact.size_bytes)' in files
    assert 'artifact.turn_id === turn.turn_id && (artifact.revision_id === turn.revision_id' in files
    assert 'active_revision_id' not in files
    assert 'fetch(' not in files and '.blob(' not in files and 'createObjectURL' not in files
    assert 'scientific-artifacts/${encodeURIComponent(handle)}' in files


def test_completed_steps_use_turn_downloads_without_a_revision():
    from test_static import _javascript_value
    source = (STATIC / "app.js").read_text()
    functions = (source[source.index("function hasCompletedSteps"):source.index("async function readRequestedArtifacts")]
                 + source[source.index("function scientificArtifactPath"):source.index("function supportedScientificFile")])
    observed = _javascript_value(functions + """
        const turnPath = (s, t) => s + '/turns/' + t;
        const step = {run_id:"r", revision_id:null, status:"failed", steps:[{status:"SUCCEEDED"}]};
        const pending = {...step, status:"finalizing"};
        [
          [step, pending, {...pending, response:{error:{}}}, {...step, status:"cancelled"},
           {...step, revision_id:"rev"}, {...step, steps:[{status:"FAILED"}]}].map(t => Boolean(hasCompletedSteps(t))),
          scientificArtifactPath("session", null, "file", "turn")
        ];
    """)
    assert observed == [[True, False, True, False, False, False], "session/turns/turn/scientific-artifacts/file"]


def test_inventory_is_cached_per_exact_turn_and_refreshed_on_reopen():
    source = (STATIC / "app.js").read_text()
    files = source[source.index("function requestedArtifactKey"):source.index("function renderArtifacts")]
    assert "JSON.stringify([sessionId, turn.turn_id, turn.revision_id])" in files
    assert "if (state.scientificFiles.has(key)) return" in files
    assert "epoch !== state.epoch" in files
    assert "setInterval" not in files and "setTimeout" not in files
    reopen = source[source.index("async function openSession"):source.index("function newTurnId")]
    assert "state.scientificFiles.clear()" in reopen
    assert "localStorage" not in files


def test_details_report_and_figure_controls_remain_available():
    source = (STATIC / 'app.js').read_text()
    artifacts = source[source.index('function renderArtifacts'):source.index('async function viewArtifact')]
    assert 'revision.scientific_artifacts || []' in artifacts
    assert 'artifact.download_filename' in artifacts
    assert 'artifactInspectButton' not in artifacts and 'primary.append(resultFileNode(' in artifacts
    assert 'innerHTML' not in source


def test_shared_inventory_uses_server_file_names_without_a_duplicate_label_policy():
    source = (STATIC / 'app.js').read_text()
    policy = source[source.index('function supportedScientificFile'):source.index('function resultFileNode')]
    for artifact_type in ('scientific_peaks', 'scientific_matrix', 'scientific_qc_table', 'scientific_selection_table',
                          'scientific_integrated', 'scientific_analysis'):
        assert artifact_type in policy
    assert 'Original accepted matrix' not in policy and 'safe export' not in policy
    assert 'scientificFileGroups(sessionId,' in source[source.index('function loadRequestedArtifacts'):]


def test_report_and_figure_controls_reuse_the_existing_renderer_and_viewer():
    source = (STATIC / 'app.js').read_text()
    messages = source[source.index('async function readRequestedArtifacts'):source.index('function renderArtifacts')]
    assert 'renderArtifacts(cached.revision, inventory, true)' not in messages
    assert 'message-artifacts' not in messages
    assert 'api(revisionPath(sessionId, turn.revision_id))' not in messages
    assert 'Promise.allSettled' in messages
    renderer = source[source.index('function renderArtifacts'):source.index('async function viewArtifact')]
    assert 'target.replaceChildren(...nodes)' in renderer
    assert 'artifactInspectButton' not in renderer
    gallery = source[source.index('function resultFigureGallery'):source.index('function renderArtifacts')]
    assert 'artifactInspectButton(sessionId, artifact, name, language)' in gallery
    action = source[source.index('function artifactInspectButton'):source.index('function resultFigureGallery')]
    assert 'viewArtifact(sessionId, artifact.revision_id, artifact, title, displayedRevision)' in action
    assert 'figureName(artifact, locale)' in renderer
    viewer = source[source.index('async function viewArtifact'):source.index('function readableLabel')]
    assert 'await loadRevision(targetRevision)' in viewer
    assert viewer.index('const epoch = state.epoch') < viewer.index('await loadRevision(targetRevision)')
    assert viewer.index('await loadRevision(targetRevision)') < viewer.index('if (epoch !== state.epoch) return')
    assert 'showWorkspacePanel("results")' in viewer
    assert '/activate' not in messages + renderer + viewer


def test_downloads_use_scientific_figure_identity_and_honest_request_feedback():
    source = (STATIC / 'app.js').read_text()
    identity = source[source.index('function distinctFigureArtifacts'):source.index('function resultFigureArtifacts')]
    key = next(line for line in identity.splitlines() if 'const key =' in line)
    assert all(field in key for field in ('artifact.figure.manifest_sha256', 'artifact.figure.figure_id', 'artifact.sha256'))
    guard = source[source.index('function guardDownload'):source.index('function resultFileNode')]
    assert 'event.preventDefault()' in guard and 'results.requestedRetryIfNeeded' in guard
    assert '.blob(' not in guard and 'complete' not in guard.lower().split('//')[0]

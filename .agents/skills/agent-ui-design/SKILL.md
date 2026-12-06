---
name: agent-ui-design
description: Design, review, implement, refine or validate the Agent Web interface for AI Research and Native Functions using its approved Apple Native design system and existing production contracts.
---

# Agent Web UI

Read the [canonical design system](../../../docs/design/DESIGN.md) before making visual decisions. For production work, also read the [implementation plan](../../../docs/design/IMPLEMENTATION_PLAN.md), including the relevant phase, contracts and acceptance rows.

1. Identify the researcher's task, the owning pane, the visible state and the explicitly authorized change. Apply Agent's product requirements, the approved design and existing production contracts within that scope. A planning or review request grants no implementation authority.
2. Keep Scientific Results on the left and Conversation on the right. Keep them separate through empty, active and compact states. Use Results for accepted evidence and artifacts, Conversation for dialogue and follow-up. Native Functions keeps its direct configuration and saved outputs. Use the approved direction throughout.
3. Inspect the actual HTML, relevant CSS cascade, JavaScript renderer and event owners, API payloads and tests before editing. Capture the comparable rendered state. Choose the smallest coherent change to the existing owners. Consolidate affected declarations in place. Review wrappers against selectors, form ancestry, focus order and unique DOM IDs. Keep one set of mounted controls across responsive layouts.
4. Preserve typed selections, language fallback, stored drafts, event and storage contracts, read-only Revision browsing and exact download identities. Reuse the existing native frontend. New UI features, alternate design directions, frameworks, layered CSS patches, replacement state systems, changed APIs or scientific operations require a separate explicit request. Impeccable and UI/UX Pro Max are optional aids. The Agent design system governs visual choices.
5. Validate the actual rendered pages and capture before/after browser screenshots for the affected viewports. Check light and dark, Chinese and English, fallback, keyboard focus and return, independent scroll, IME-safe submission and reduced motion as relevant. Use the plan's targeted tests. Compare presentation against the approved refinement and scientific content against the actual Session, Revision or native call. Keep offline examples out of production evidence. Never supply invented values, progress or conclusions.
6. Review the complete diff, including new files. Report what the browser and tests demonstrated, which real sources were used and any remaining manual checks.

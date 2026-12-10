# Agent Web design system

`docs/design/DESIGN.md` is the single source of truth for Agent Web UI visual design.

**Direction A — Apple Native.** Agent is a Scientific Research Workspace. A researcher can read an original figure, ask a follow-up and return to the same evidence without losing their place. The approved reference is the final Phase 0.3.1 refinement. The production plan maps these decisions onto the existing application. [Matched Firefox renders](../../../agent-data/acceptance/ui-redesign-exploration/phase-0.3.1-apple-native-polish/index.html) · [Production implementation plan](IMPLEMENTATION_PLAN.md)

## Identity and content

Use opaque graphite surfaces, local system typography, restrained outline icons, fine dividers and a single clear primary action. Give plots, measurements and readable paragraphs the most space. Agent has its own wordmark and mode names. Avoid dominant green, teal, cyan or blue branding, AI gradients, glass effects, heavy shadows, nested cards, decorative badges and icons, serif display type and a transcript built from chat bubbles. Dashboard tiles, document-editor chrome and long configuration forms have no place around a saved scientific result.

| Workspace | Content owner | Reading order |
|---|---|---|
| AI Research · Scientific Results | Accepted scientific output and Revision | Result and Revision identity, title and context, summary and available metrics, original figures with qualifications, data and reports, Methods and parameters, Evidence and provenance. |
| AI Research · Conversation | Researcher and Agent interaction | Objective, files and registered resources, exact saved messages, clarifications, Guidance, selections, parameter questions, execution status and follow-up draft. A reference takes the researcher to its result. Figures, statistics panels and reports belong in Results. Preserve scientific prose exactly as spoken. |
| Native Functions · Configure call | Direct package call | Package and function, actual inputs, arguments and their supply states, validation, Run and status. |
| Native Functions · Saved outputs | Saved call and typed returns | Call identity, return and modified inputs, figures or typed data, qualifications, files and provenance. Browsing an earlier call is independent of editing the next call. |

## Colors and material

Both modes use these roles. Set the native control color scheme to the selected appearance. Colors in published scientific imagery belong to the source.

| Role | Token | Light | Dark |
|---|---|---|---|
| Canvas | `--canvas` | #F3F3F4 | #222226 |
| Toolbar | `--toolbar` | #FAFAFA | #29292D |
| Results and configuration | `--paper` | #FFFFFF | #242428 |
| Conversation and saved outputs | `--chat` | #F7F7F8 | #1D1D20 |
| Input | `--field` | #FFFFFF | #303035 |
| Primary text | `--ink` | #26262A | #F1F1F3 |
| Secondary text | `--muted` | #626269 | #B9B9C1 |
| Divider | `--line` | #D9D9DD | #414147 |
| Strong boundary | `--strong-line` | #8C8C94 | #85858E |
| Hover and segmented track | `--hover` | #EAEAEC | #39393F |
| Selected surface | `--selected` | #DEDEE2 | #4B4B52 |
| Graphite accent | `--accent` | #464650 | #D2D2DD |
| Keyboard focus | `--focus` | #4A4C5A | #E1E1F0 |
| Primary action | `--action` | #333338 | #DFDFE4 |
| On primary | `--on-action` | #FFFFFF | #222226 |
| Text selection | `--selected-text` | #D6D6DF | #555561 |
| Validation error | `--error` | #A42D39 | #FFABB2 |
| Original figure plate | `--plate` | #FFFFFF | #FFFFFF |

Keep each image at its source aspect ratio with full opacity, including axes, labels, legends and margins. Keep the white plate in dark mode. Apply the selected palette to all workspace surfaces in one paint. Any additional brand color requires researcher approval. If access testing reveals a failing pair, record the foreground, background, control state, measured contrast and proposed correction for review.

Dividers are 1 px. Use filled graphite for actions that submit or execute, a neutral outline for result navigation and cancellation, and a muted surface for disabled buttons. Standard buttons and fields have 6–8 px radii, the composer 12 px and dialogs 14 px. Compact control groups use 3–8 px spacing, larger groups 12–24 px. Reserve depth for selection and overlays. Dialog shadows use 0 14px 44px at 16% in light and 0 16px 50px at 34% in dark.

## Typography

The production brief specifies this local system stack. The archived Firefox prototype places `system-ui` after Segoe UI in the same family list. Use the order below for production and compare actual line breaks in each script. Fonts require no network access.

```css
--ui: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI",
      "PingFang SC", "Microsoft YaHei", "Noto Sans CJK SC", sans-serif;
--mono: ui-monospace, Menlo, Consolas, "DejaVu Sans Mono",
        "Noto Sans Mono CJK SC", monospace;
```

| Role | Approved setting |
|---|---|
| Interface and headings | Default 15 px/1.5. Result and Native title weight 625, size `clamp(31px, 2.48vw, 43px)`, line height 1.15. Through 620 px use `clamp(26px, 7.15vw, 31px)`/1.17. Allow the actual title to wrap. |
| Sections and panes | Figure section 18 px/1.4 at 610. Desktop pane heading 14 px/1.4 at 600. Compact navigation labels 12 px. A pane name remains accessible when compact navigation occupies its heading row. |
| Transcript | Speaker 13 px at 625. Question and answer 15 px/1.78, 1.75 on phones. Prose wraps within the available pane width. Preserve meaningful newlines and paragraph boundaries. |
| Metrics | Lining tabular numerals, weight 600, tracking −0.025em, line height 1.16. Desktop `clamp(26px, 2.15vw, 39px)`, phone `clamp(22px, 6.1vw, 27px)`. Labels 12 px, phone 11.5 px. |
| Figure caption | Title 17 px/1.32 at 625, figure number 13 px at 550, qualification 13 px/1.55 below. Keep all three outside the image. |
| Evidence, tables and Native | Revision prefix 12 px mono. Source IDs, filenames, arguments and technical values 13 px mono. Returned function name 18–24 px mono with −0.02em tracking. Argument status 11 px/1.4. Keep scientific labels in system sans and measurements tabular. |

## Layout

| Surface | Desktop | Compact |
|---|---|---|
| Toolbar | One 58 px row. Identity and mode first, saved Session context next, applicable model, Recent, creation and appearance trailing. | Condense controls around 1120 px while retaining accessible names. At 390 px the research toolbar measured about 87 px over two rows. Give the saved task a readable short title and a way to read its exact full title. |
| AI Research | Results opens on the left at 58%, Conversation on the right at 42%. Drag the divider, use Left/Right (Shift for larger increments), or Home/End. Bounds keep at least 420 px for Results and 360 px for Conversation. The browser saves the desktop ratio in `agent.web.workspace-split.v1`. The centered result article has a maximum outer width of 1600 px. The transcript and composer use the available pane width with fluid insets. | At 900 px and below, show one pane with Conversation / Results navigation. Reserve a 50 px navigation row with the active pane action. A new Session opens on Conversation. Phone inset 18 px. At 1024 px both panes still fit. |
| Reading and composition | Each pane has its own scroll region. Keep the composer docked inside Conversation below its scrolling history. The input starts at two lines, grows with rendered content up to 28% of the dynamic viewport height, and then scrolls internally. | Use the same conversation inset for reading and composing. Keep the composer footer visible while its input scrolls. Pane switching retains the draft and each reading position within the existing Session behavior. |
| Native Functions | 46:54, configuration left on paper, saved outputs right on chat. The two regions scroll independently. | Configure call / Saved outputs navigation at the same 900 px boundary. Preserve entered argument values and the call being read across pane changes. |

In the accepted 390 px example, three measurements use 1:1.3:0.9 tracks so a six-digit middle value fits. Adapt the grid to the available facts and label lengths. A different analysis may have a different number of measurements. Keep large tables locally scrollable and long technical identities readable in full.

## Components and interaction states

The following rules apply to every interactive part in the table. Hover uses a neutral hover surface or stronger edge. Press gives enabled controls a 1 px response, with the image plate kept still. Keyboard focus is immediate, 2 px in the focus color at 3 px offset, inset 3 px on scroll regions. Selected segments use weight 650, a field surface and small shadow in light, or a selected surface and 1 px inset strong boundary in dark. Expose the selected state to assistive technology. Disabled controls use native disabling and reduced opacity (0.58 in the reference). Show loading and failure only when their existing owner reports them. Static headings, facts, messages, metrics and empty regions have no pressed, selected, disabled or loading gesture.

| Component | Resting presentation and applicable state behavior |
|---|---|
| Global toolbar | Opaque toolbar with a bottom divider. Keep identity static and apply interaction feedback to its controls. Preserve usable focus order at both widths. |
| Mode selector and compact pane navigation | Segmented track with one pressed destination per group. Hovering another choice leaves the current one legible. Reselecting the active destination preserves focus, nodes and scroll. |
| Recent conversations | Compact trailing control. Open the anchored Recent surface to see saved titles, Open by ID and Clear recent list. Distinguish the current entry, name duplicate titles accessibly and show an empty list honestly. Reflect opening, unavailable actions and invalid IDs through existing feedback. Restore focus on dismiss. |
| Language selector | The desktop trigger shows the selected native language name or localized Automatic. The compact globe retains the accessible name, current mode and tooltip. |
| Model selector | Keep the labeled trigger aligned on one baseline and size it to the selected profile label within the available toolbar space. The anchored menu sizes to its own content, groups offered profiles by provider, and marks the default and current selection. Keep the full label accessible when condensed. Put supported reasoning choices in a fixed section below the scrollable model list. Keep the menu open on selection and restore trigger focus on Escape. |
| New conversation | One creation action, accessible name retained when icon-only. Honor existing busy rules and creation failures. Successful creation focuses the draft. |
| Theme switch | Trailing, named appearance control in both modes. Indicate the appearance or destination in its accessible text. Changing theme retains focus, draft, source image and pane offsets. |
| Scientific Results | Prominent Results heading and a Revision selector above the article. The selector identifies the browsed result and marks the current Revision. Show loading, available facts, qualifications or read failure for the selected Revision. Selected and active Revision retain their distinct meanings. |
| Conversation | Separate surface with a focusable scrolling log above the dock. A result reference navigates to Results. Turn history opens a trailing drawer with the complete chronological Session history and on-demand technical details. The transcript and drawer share cursor paging. |
| Composer | Bordered field and compact footer. Upload opens local selection and an explicit upload action. Files offers Session attachments and typed workspace registrations through their respective existing owners. The message field grows and shrinks with the draft and scrolls at its height limit. Continue from this result opens a reversible selection beside the response. Each selected output has a remove action in the draft. Enter sends and Shift+Enter inserts a newline. IME confirmation stays in the draft. Keep the shortcut accessible on narrow screens and show focus at the active control. Respect existing send eligibility, retry and upload-error states. |
| Researcher and Agent messages | Use a small person or Agent mark with a visible speaker name. Separate turns with space and a rule. Only embedded choices, disclosures and result references receive interactive states. Render saved Agent paragraphs, emphasis, inline code, lists and Markdown table cells through text nodes. Preserve the authored language, literal researcher text and the application’s actual failure or clarification. |
| Figures and Inspect | Group the original plate, figure number, title and qualification. Use a visible, light neutral Inspect tile in both themes. Give the invoking button hover and keyboard feedback. Place it in verified unused margin or outside an unfamiliar image. Update the selected figure and caption together. A failed preview retains the available source download and explanation. |
| Metrics | Align values on a baseline above complete measurement labels. Preserve zero, units, scope, unavailable reasons and provenance supplied by the result. Avoid placeholder counts during loading. |
| Tables | Named table, headers, aligned tabular values and a local horizontal scroll area with visible keyboard focus. Only actual selectable rows or controls get selection styling. Preserve preview bounds and access to the full source. |
| Data, reports and downloads | Named rows with exact filenames, size and identity where supplied. Give real links focus and hover. Inventory-only entries stay descriptive. Use the existing requested/retry feedback and delivery errors. A click alone cannot establish transfer completion. |
| Methods and Evidence | Methods uses native disclosures. Evidence & provenance links directly to a JSON download for the browsed Revision with the full public Revision and accepted evidence for every output, including source IDs, qualifications and omission reasons. |
| Native argument forms | Align the argument name with its editable controls, status underneath. Use a checkbox for supply and the offered binding/type controls. Omitted fields have a canvas fill and disabled editors. A supplied null has its own emphasized label. Preserve explicit values including an empty string where permitted. |
| Validation | Show a readable field-specific error, error boundary and `aria-invalid` where applicable. Reveal an invalid field inside a collapsed group and focus it. Clear its stale error on correction. Keep server errors with the form or request that failed. |
| Status indicators | Use concise status text and the existing live regions. Show active work inline in its conversation turn. Keep recorded Execution Steps collapsed in a separate full-width row below the Assistant’s result buttons. Reveal scientific operations below the stationary trigger. Delivery receipts remain available as technical evidence. Completion retires the activity indicator. Turn history retains the terminal state. Keep cancellation, recovery and validation actions available only under the owner's conditions. |
| Dialogs and figure viewer | Opaque paper, labeled title, visible close action and scrollable body. Contain modal focus. Focus Close on opening the viewer, support Escape and return focus to its invoking figure. Preserve the first pending action if dismissal is repeated. The original image fits inside the viewer. A failed read retains the source link. Downloads list the file action, and the Figures section owns the viewer action. The adjustment dialog initially shows the operation list with each operation collapsed. |
| Empty states | Desktop Results has a centered, quiet 22 px heading and a short explanation. Conversation has a 25 px invitation, existing input controls and the composer. Empty Native outputs identify where saved calls will appear. Failed reads and in-flight loads have their own status. |

## Motion

Use `cubic-bezier(.2,.75,.2,1)` as the common curve. The approved local opacity fades use ease-out on entry and ease-in on close. These are tested starting durations. Record an actual interaction review before changing them.

| Interaction | Timing and continuity |
|---|---|
| Hover / press | 115 ms / 85 ms. Focus and validation appear immediately. |
| Workspace, Session or compact pane change | 175 ms destination fade from 72% opacity. Reselection leaves mounted content at rest. |
| Figure selection | 140 ms. Keep selector focus and swap image, caption and source as a unit. |
| Figure viewer | 200 ms with 4 px travel on open. Close in 145 ms with 3 px travel. Recent opens in 175 ms and closes in 145 ms. |
| Disclosure | Explicit open 155 ms, close 145 ms, chevron rotation 130 ms. Already-open sections mount at rest. |
| Theme | Switch all palette colors together. Resume ordinary hover feedback after the new palette paints. |

Honor `prefers-reduced-motion` in CSS and script. Suppress transitions, keyframes, scripted travel and delayed dismissal. Perform the action and restore focus immediately. Motion never estimates scientific progress.

## Accessibility, language and evidence

- Use semantic sections, headings, forms, labels, native buttons, links, tables, summaries and dialogs. Preserve log, status and alert semantics. Expose relationships with accessible names, descriptions, `aria-controls` and pressed or expanded state as appropriate. The inactive compact pane stays out of the keyboard path.
- Verify Tab and Shift+Tab, visible focus past the composer, keyboard scrolling and disclosure operation. Enter submits outside IME composition. Shift+Enter inserts a newline in the draft. Preserve logical focus after rerender, dismiss and return navigation.
- Use existing Session, Turn and Revision language and existing presentation-label lookups. Keep generated scientific text, filenames, source values and saved quotations in their native language. English and Chinese labels wrap naturally. Preserve the existing fallback for other languages and missing translations. Check mixed scripts, long Session titles and full hashes without page-wide overflow.
- The prototype measured main text on paper at 15.07:1 light and 13.71:1 dark, secondary text on Conversation at 5.65:1 and 8.63:1, field boundaries at 3.34:1 and 3.59:1, and focus against fields at 8.49:1 and 10.14:1. Recheck computed production colors, actual state combinations and keyboard visibility. [Measured pairs](../../../agent-data/acceptance/ui-redesign-exploration/phase-0.3.1-apple-native-polish/research/contrast.json)
- Use the approved Firefox captures for visual comparison. The prototype includes one accepted study, offline interactions and Native qualification examples. Production figures, facts, files, progress and conclusions always come from their actual application owners. [Prototype verification and limits](../../../agent-data/acceptance/ui-redesign-exploration/phase-0.3.1-apple-native-polish/VERIFICATION.md)

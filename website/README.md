# Tabgrad website

Private static-site build package. It is not published to npm and does not
compile a second tensor runtime. It uses the matched published Tabgrad package
for the educational CPU/WebGPU playground.

Read [the website contract](../docs/architecture/static-website.md) for the
content, execution and delivery boundaries. Read [development setup and
commands](../docs/development.md#prepare-and-preview-the-static-website) before
installing dependencies or running checks.

After selecting this directory's Node version and preparing its dependencies:

```console
npm --prefix website run prepare:docs
npm --prefix website run dev
```

Edit maintained documentation in `docs/`, not the generated content tree.
Released archives read their exact catalogue-admitted Git source; tracked
editorial corrections are applied separately without rewriting that baseline.
A candidate preview reads its explicit candidate commit and cannot be published.
Support records supply compatibility details for each release. See the
[versioned documentation contract](../docs/architecture/static-website.md#version-documentation-by-released-behavior)
and [source preparation](../docs/development.md#prepare-and-preview-the-static-website).
For full local search and production serving rules:

```console
npm --prefix website run build
npm --prefix website run verify
npm --prefix website run preview
```

The preview serves `website/dist/` only. Missing paths return the built
`404.html` with HTTP 404, its own document policy and recovery links. The error
page follows the same output-tree boundary as other files; if it is unavailable,
the server retains a plain 404 response. The maintained `src/pages/404.astro`
owns this route; Starlight's default is disabled through `disable404Route`.
Deployment and account configuration
are not part of these commands. Keep local tools, original evidence and private
configuration outside maintained source and generated public output.

Get started renders the HTML/CDN example directly from the selected archive's
browser package guide's first HTML block, and the two complete Python integration files from
the named fences in the Python host guide. Their imports use the exact published version
and raw files; the playground itself keeps its separate same-origin assets.
The Python setup step offers both named downloads together. File tabs select
which source to inspect. The single JavaScript download stays with its source.
Each `IntegrationSource` disclosure retains the full highlighted, copyable code.
`integration-files.mjs` derives the downloads from those same strings, wrapping
only the JavaScript body snippet in a complete HTML document. Source URLs end
in `.txt` and return plain text; the download attribute supplies the actual
filename. They do not introduce executable website/search routes. Output checks
compare every download's bytes and filename link; browser checks exercise the
disclosures and both Python file tabs at the existing responsive widths.

After changing that example, explicitly run `npm --prefix website run test:cdn`
with public network access. It checks the same block in Chrome and Firefox,
including manifest/Wasm delivery, repeated Python runs, partial program errors
and worker startup/native WebAssembly errors. The successful Python case serves the exact two
documented files; the failure controls use explicitly modified workers. Only
the HTML and application worker are local, with runtime/interpreter assets
loaded from the pinned CDN. The standalone HTML, worker and observations stay
in ignored `.generated/`, not the public build.

The playground keeps source and selection in a native textarea. Its syntax
view uses the pinned Prism core and language grammars, with a narrow local
declaration for that untyped dependency. Tokens become text nodes and spans,
never parsed HTML. If coloring fails, the textarea remains visible and usable
with a diagnostic notice. Browser checks cover both language grammars, edited
source, selection, wrapping and the presentation fallback.

Example explanations in `src/playground/examples.json` use single backticks
around literal code references. `InlineText` and the client renderer share the
same text-safe code-span parser and the site's central inline-code style.
These fields support code spans only, not arbitrary Markdown or HTML.
Each example keeps its introduction and editing suggestion in the shared catalogue.
Language-specific explanations can name the corresponding frontend method.
Fixed-value Python assertions belong in the shared test driver rather than the
editable presets; CPU/GPU checks cover both the original results and edited inputs.

## Public URLs and sharing cards

The optional `TABGRAD_SITE_URL` build input is an HTTPS origin, with no path,
credentials, query or fragment. Keep concrete deployment values outside source
and work records. An unset input keeps the build suitable for local authoring;
it does not invent a public origin. To qualify public URL generation locally:

```console
TABGRAD_SITE_URL=https://example.invalid npm --prefix website run build
npm --prefix website run verify
```

`example.invalid` is a reserved test address, not a deployment destination.
Astro/Starlight own canonical URLs, `og:url` and sitemap generation. The recovery
page is `noindex` and excluded from the sitemap. The verifier compares the
generated sitemap/canonical/image URLs against the build input and page inventory.
CI supplies the reserved origin to both build and verification; an explicit
verification origin must match the recorded build input. This exercises public
metadata without deployment configuration. `robots.txt` allows crawling and
announces that origin's sitemap; local builds omit only the sitemap line.
The actual host still needs separately authorized qualification.

Technical documentation summaries come from the first top-level Markdown
paragraph, flattened to plain text without changing its source. A document with
no introductory paragraph uses its own title. The adapter supplies the same
summary to native page metadata and the build inventory; output verification
checks description and Open Graph summary against that inventory.
Each archive derives its descriptions from its own documents. Descriptions from
another version or the current checkout are not substituted.

`scripts/publication.mjs` owns origin validation and shared image metadata.
The Blog template supplies article type, author, date and its image override.
Section cards pair each route with a local illustration. Documentation versions
and aliases share a version-neutral card and identify their release in the title.
With a public origin, the Blog template also emits `BlogPosting` JSON-LD from the validated
article fields and URLs. Calendar dates retain their precision; no publication
time or author identity is invented. Serialized data cannot end its script tag.
The post-build `social-images.mjs` renderer reads native validated article
metadata, the outlined brand logo, local Inter, shared tokens and illustration
paint. Its fixed 1200×630 PNG is a sharing format, not another responsive layout.
No renderer or remote font loads during a visitor's page visit. Changed inputs
invalidate the keyed cache; retired article images are pruned. A title that
cannot fit fails the build rather than being silently cropped. Local PNGs and
metadata can be verified before deployment; social platforms' actual previews
can only be checked after hosting.

## Write a blog article

Articles are authored in `content/blog/*.md`, separately from the normative
technical documentation. The file `introducing-tabgrad.md` becomes
`/blog/introducing-tabgrad/`. Use a unique lowercase filename with letters,
digits and single hyphens. The filename owns the route; frontmatter cannot
override it. Start the body with a paragraph or H2, since the shared article
template supplies its H1 from metadata.

```yaml
---
title: Introducing Tabgrad
description: A short, accurate summary for the article and its listing.
author: Isaac Pérez
date: "2026-11-11"
illustration: browser
---
```

Title, description, author and ISO calendar date are required. Optional
`illustration` names come from `scripts/illustrations.mjs` and supply the listing,
article cover and sharing image. Unknown metadata and
invalid dates fail validation. Posts sort newest first, then by filename.

Add a new article to Git with `git add -- website/content/blog/your-post.md`.
Only tracked Markdown without symlink ancestors is admitted. Edits to an
admitted source need no commit to refresh the dev page; an index change also
refreshes admission. Untracking or renaming retires its old generated copy and
route. Use site-absolute links such as `/start/` and `/docs/`; generated files
have a different location from original Markdown. Output verification rejects
broken local destinations and fragments. Do not edit `.generated/blog/`.

The native Astro collection reads derived copies of the original Markdown.
Listing and article pages share metadata, typography, code presentation and
navigation. Blog cards share the frame of Home’s example cards and the shared
link interaction role. Article visits do not fetch GitHub content or start the playground;
readers choose a normal link to run an example. Existing API references remain
the support authority, and articles state their example version and distinguish
future goals. Unpublished files have no invented GitHub permalink.

The dev command watches article content and membership. Build and preview
produce and serve checked static files, like the rest of this website. Markdown
edits can update the website without publishing another library package;
deployment still has its separate authorization.

## Presentation system

Browser checks derive their page inventory from every built HTML file. Each page
loads its fonts and content images and is checked at mobile and desktop widths
for page overflow, text containment and native table layout. Representative
primary and documentation pages also receive the detailed breakpoint,
navigation and text-spacing checks. These geometry checks complement native
visual inspection; they do not establish complete accessibility conformance.

`src/styles/tokens.css` extends the installed Starlight theme; `site.css` applies
it to the shared components. The build inlines small page styles in cascade
order, including the runner on Home and Playground. The larger shared sheet
stays cacheable across routes. Start, Changelog, the blog and Licenses load
their own page styles. The documentation middleware adds reading styles to documentation
routes and matrix styles only to pages with operation compatibility data.
Inter is self-hosted under the OFL;
its pin, origin and notices are recorded in the dependency documentation.
Use Starlight's type scale for reading and interface text.
Roles are entry title, section title, card title, lead, body, interface/help and
metadata. Home, secondary introductions and the Markdown documentation overview
share one fluid entry-title size, weight, leading and tracking,
whether or not they include artwork. Their layouts retain their own purposes.
Reading pages retain the framework's restrained heading scale. Code
uses the shared body-size token in documentation and editable examples.
Marketing body text follows its allocated column; section-wide explanations
are not constrained by a separate reading-width cap. Deliberate short hero
introductions and long-form documentation/legal reading retain their measures.

Spacing follows a quarter-rem scale. Use the same spacing for the same
relationship, even on pages with different column counts.

| Relationship | Shared role | At the default root size |
| --- | --- | --- |
| Between major sections and on either side of the footer divider | `--tg-section-space` | 32px, then 48px from 48rem |
| Content inside overview cards, file panels, menus and dialogs | `--tg-panel-inset` | 16px, then 24px from 70rem |
| Editor, output and measurements | `--tg-runner-gutter` | 16px across screen sizes |
| Passive separators and panel edges | `--tg-divider` | 1px solid `--line` |
| Outlined buttons and form controls | `--tg-control-edge` | 1px solid `--tg-control-border` |
| Label to field | `--tg-space-2` | 8px |
| Horizontal padding inside ordinary fields and dialog actions | `--tg-space-3` | 12px |
| Minimum height of buttons and ordinary fields | `--tg-control-size` | 44px |

Define colors and border roles in `tokens.css`. Resolve the border roles on
both the page and `.ink-surface` so editors keep their local contrast in
either theme. Use the shared panel, field, dialog and interaction rules in
`site.css`. Page styles own layout and exceptions such as the full-width
artwork inside a card. Pagefind reserves space for its search and clear icons.
The compact theme selector, checkboxes and zoom slider keep their native geometry.

Use the small radius on inline elements, medium on controls and large on
outer cards. Interaction states can change color and inset rings without
changing dimensions. Keep row padding on the clickable summary so that
the whole FAQ row responds. Use the focus outline independently of selection.
Set `--tg-focus-offset` to `--sl-outline-offset-inside` where scrolling or
rounded edges would clip an outer ring. Keep the ring on the visible label
when a radio input is visually hidden.
Measures in `ch` constrain introductions and prose. These are design choices.
Grouped actions share a minimum interaction size. Home pairs the primary
Playground action with Get started. In a single column the pair spans the
editor width. When the actions wrap, each fills the width of the introduction.
The version badge above the headline links to compatibility for the same
runtime as the example.
The brand link owns the home destination in the shared header.
The brand violet is used for large display text and decoration; small accent
text and links use the theme's contrasting text accent. The secondary theme
picker uses Starlight's small-text role, with the same comfortable control
height as the primary controls.
The registered `ThemeAppearance` wraps Starlight's native selector in the header
and documentation menu, including the compact controls.
Starlight still owns selection, persistence, synchronization and system changes.
The shared sun/moon presentation reads the resolved root theme through CSS,
including in automatic mode, without another state owner or client listener.
Borders, grid track counts and the syntax view's measured geometry express
their own layout meaning and are not arbitrary offsets to conceal in tokens.

Let content wrap or cards auto-fit before adding a breakpoint. Home pairs its
introduction and editor at 48rem. The 50rem transition follows Starlight's
sidebar/menu and 70rem allows paired Playground panes. Full navigation
also requires 64rem inside the header at that viewport width, so increasing
text size can bring back the compact menu. Header height and menu clearance derive
from the same controls and framework dimensions. The shared outer frame matches
Starlight's splash-page measure. Avoid manual
pixel corrections and additional device-specific shrinking. Inspect changed
components with their real text and execution states in both themes.
The editor toolbar stretches its tabs to the separator; a tools group owns
Copy's block insets and inline spacing. Its clearance must not depend on the
difference between the button and tab heights or on a per-page offset.
When text or available width requires it, the tools wrap to another row rather
than covering or clipping a control.
Desktop search shows its label and keyboard shortcut in an outlined control.
Opening the dialog loads Pagefind and its themed styles together. The shell
and loading message use the initial site stylesheet. A first match on the
page's own title shares the root excerpt. Distinct section links stay visible.
When the scope names a release, matching titles omit that version. Broader
searches label versioned results so identically named pages remain distinct.
Closing search returns focus to the button or to the shortcut's original
control, preserving a selection in the editor. If a menu has closed, its
trigger takes focus instead of the hidden link. Holding the shortcut does
not toggle search repeatedly. Loading the search field leaves focus on the
scope selector if the visitor moved there.
The compact header keeps the accessible search icon and the same control size.
GitHub and the theme picker use a transparent surface with the shared underline
and keyboard focus tokens. Compact navigation
uses native auto-popovers, as does Starlight's documentation index: the browser
owns keyboard dismissal, outside clicks and focus return. The site menu and
documentation index use distinct labelled controls and cannot stay open over
each other. A stable scrollbar gutter keeps the header in place when the index
locks page scrolling. A menu closes when its trigger becomes hidden or another
page control outside the menu and its trigger receives focus.
The footer groups exploration and project links. The footer and documentation
overview choose their columns from the space left by the sidebar.
Package versions belong to
Changelog, the Home compatibility link and runnable examples. Documentation source and local-preview
information belong to the documentation overview, where their distinct meaning
is explained. Source links pin a published revision; an unpublished local commit
links to its shared published base and is labelled as a preview. The build keeps
its actual input revision separately. The shared illustration size roles distinguish
secondary introductions, supporting cards and compact symbols.
About and Contact are secondary destinations for the project's purpose,
maintainer, contribution and professional-help enquiries. They are reachable
from the footer and compact menu without adding to the primary navigation.
Public repository, package and maintainer-contact URLs live in `scripts/config.mjs`.
Project icons use Starlight's installed icon set, with text or an accessible
link name. Contact offers the maintainer's public LinkedIn and X profiles;
professional and sponsorship enquiries use the same primary LinkedIn destination.
About links to the introductory Blog article and Contact's sponsorship section.
Voluntary contributions use `SupportLink` and
the owner-selected
support URL in the same config; About and the footer share that ordinary link
and the existing button roles. There is no provider script, embedded feed,
contact form or payment-data handling in this site.

`PageIntro` owns secondary-page introductions. Without artwork, the title,
explanation and optional action stay together in one column at every width.
Playground, Changelog, Blog and Licenses use the compact spacing and
prose measure. Compact descriptions use native pretty wrapping to avoid short
last lines while retaining the natural flow of prose, rather than balancing
every line like a heading. Illustrated introductions pair the complete text group with
artwork on wide screens and stack it above the artwork on narrow screens.
The accent in a title wraps with the words around it. Paired buttons fill
their row on small screens. The dotted background behind the illustration
also appears on the Blog cards and documentation overview.
When an introduction also serves as the page summary, its page-local description
is passed to both `PageIntro` and Starlight metadata, as on Blog and Get started.
Get started uses that composition and the wrapping project-actions row for its
language examples. Each ordered list starts flush with its section body.
`SplitSection` owns the shared editorial columns in Home, Get started, About
and Contact: one title/optional introduction and one body, with shared spacing
and anchor clearance. Its typed stacked variant keeps the heading above the
body within the reading measure, without an outer separator. `NextStep` owns the matching heading,
description and actions at the end of Home, Get started and Playground. Pages
provide content and links through typed props/slots, not their own copies of
these structures. Integration shows the working HTML before its optional setup
and architecture diagram. The documentation overview is curated navigation; technical
pages still render the admitted repository Markdown and preserve its anchors.
Sidebar sizing and reading roles use the same theme tokens.
The runner's editor, result, toolbar, metrics and footer share the horizontal
`--tg-runner-gutter` token. When the Home toolbar is narrower than 20rem,
only its language and tool row uses a 12px inset so the controls fit without
reducing the code size.
Documentation routes share a row when two cards and their gap fit in the
reading column. Paired routes align headings, descriptions and links through
subgrid. Unequal text lengths retain common alignment without fixed heights;
the narrow layout keeps each route's natural reading order.

Text-link metrics and interaction states have one shared owner in `site.css`, using
the underline tokens in `tokens.css`. Native underlining is positioned below
descenders and skips glyph ink. The same base rule covers always-underlined
prose/actions, navigation, search text and card actions. Ordinary navigation
and text links underline. Linked cards underline only their final action.
The version badge uses its border and background for feedback so the version
and label remain a single visual target. Keyboard focus also shows a ring.
File tabs use the selected tab indicator and an inset focus ring inside
their horizontal scroll area. Table cells keep padding on the outer edges
of each scrollable frame.
Text navigation keeps the same underline/color treatment for hover and the
current page; it does not also paint a hover or active background.

The `ink-surface` role supplies foregrounds, diagnostics and controls for the
code workspace. The release panel uses the page surface. The shared runner frame separates its toolbar,
editable source, output and supporting information. Example choices remain
ordinary buttons at every width. Before the cards can paint, the Playground
reads the same CSS layout mode used on resize to open the chooser on wide
screens and collapse it on narrow ones. The editor preserves the visitor's
choice and focus on startup when the layout mode hasn't changed.
The native textarea owns the source and selection. Its initial value is
readable and selectable while scripts load. Editing and the toolbar become
available after the chosen example or transferred draft is in place.
It requests no automatic correction or capitalization from mobile keyboards.
The syntax layer follows changes in the textarea's size even when the window
does not resize. Playground uses native content sizing with an eight-line
minimum. Only browsers without that feature measure the source height on edits.
Prism tokenizes the full program so edits to multiline strings and comments
remain correct. The color layer replaces only the changed range between
matching leading and trailing nodes.
The decorative syntax layer numbers logical lines, including blank lines,
without counting soft wraps or adding text to the source. Static Markdown
and integration code use Expressive Code's installed GitHub Dark High Contrast
theme and the shared frame colors and spacing. Its configured frame settings
remove theme shadows and tab indicator lines, keep a plain title and align its
padding with the source.
Static code titles and source share the `codePaddingInline` setting in
`astro.config.mjs`, using the existing one-rem spacing token so short examples
retain their natural line breaks on narrow screens. Explicit `wrap` blocks use
the shared wrapping rule when a longer line still needs it.
Home puts the complete editable catalogue example immediately below the
actions on narrow screens. Its compact toolbar keeps the first lines of
code in view at 320 × 640. The Run controls shortcut above the code centers
and focuses the available action without starting or stopping a program.
It stays available across layout changes and alongside Copy feedback in the
space above the source. Home groups Reset, Copy and the shortcut into a row
of named icon buttons. The feedback line shows their labels on hover and
keyboard focus. Playground keeps visible labels on its editor tools. Both
editors confirm a successful copy with a check mark and a status message.
Run and Stop share one position next to the device selector. When the device
and action groups stack, both rows use the available width.
The two original programs share a hidden measurement area. The taller
wrapped preset determines the height at the current width and text spacing.
Longer drafts scroll
inside the native textarea so switching languages or devices keeps the
controls in place. Playground continues to grow with the edited source.
The example hint sits beside its description on wide screens. The keyboard
hint matches the editor's Control+Enter and Command+Enter shortcuts. Holding
the shortcut down cannot trigger another run. Short and touch layouts offer
a jump back to the Run controls. When those controls scroll above the screen,
the code heading stays in view with a shortcut to them and an action to stop
a run or reach its output or error. Finishing a run leaves focus in the editor.
Copy feedback has dedicated space so it does not shift the code.
The original-example link, a direct visit to `#original-example` and history
navigation to that fragment all open and focus the explanation. Each
execution state selects one decorative icon next to the live status text.
The progress indicator and example illustrations respect reduced motion.
Home draws the decorative mesh at build time, only behind the introduction
and live example. On narrow screens the crest and its halo sit below the
editor's safety note. On success a point travels down the ridge once as the output
appears. This is decoration, independent of the program and its measurements.
While editing, the compact editor accents the numbered line at the caret,
including soft wraps, and clears the accent for a selection or on blur.
Home keeps the source, execution
controls and output together on one high-contrast surface. The console stays
directly below the controls at the same width, including before the first
run, after a failure or stop, and after Reset. The illustrated feature row
always follows the entire example. Opening Details reveals the original
calculation and execution context below the actual output. Run details
groups the measurements and diagnostics in a separate disclosure there.
Warnings and error messages stay visible
when Details is closed. A successful run of the original program changes
Details to Explore slopes. It requires the exact original source in
both the completed run and the editor, plus the expected console text.
Choosing a printed value, point or radio control shows the tangent to that input's
squared term and highlights its source literal and printed gradient.
The graphic never evaluates code or changes console text.
Both editors keep a focusable line for the console even when a program prints
nothing. The empty-state label is presentation only and leaves stdout intact.
On narrow Playground screens the initial hint and Explore action share a
wrapping row. Running, stopping or reporting an error restores the full
output area without moving it away from the editor.
Result and measurement controls stay available when resizing or moving focus.
The device and its state share one reading. Summary rows become columns
only when the summary itself has enough width; the viewport alone cannot
establish that space. Playground shows its full-width measurement summary
from the start of a run until reset. The idle console prompt stands alone
unless a draft or navigation error needs attention.
The Home FAQ uses the stacked section and native disclosures; its short answers
point to the maintained capability, integration and project sources. Content
disclosures put their indicator at the right and use separators only between
questions. The hero
keeps one compatibility link; the footer groups the open-source and license
facts using the secondary text role and retains ordinary source navigation.
Home's three illustrated use cases link to the documentation, integration guide
and a runnable example. The complete four-example catalogue remains in
Playground. Console results
use the shared larger text role so the outcome is distinct from editable source.
Title and frame share the corner radius so the title
background cannot cover the outer curve. The existing CSS color adapter maps the theme to the
same code-panel roles as the runner. Wrapped blocks can shrink below
the highlighter's default line minimum; text wraps without shrinking the font
or changing copied source. Blocks not configured to wrap retain their own
scrolling behavior.

The language toolbar groups Reset and Copy as editor tools. `RunControls` owns
the labelled device selector and separate Run/Stop actions below it. Segmented
device choices select a setting; language tabs and text links keep their own
roles. These groups wrap intrinsically with the shared control size and spacing,
without changing enabled states or execution lifetimes.
On Home the status fits between the two groups or wraps below them.
Run and Stop share a single position, with the current action visible and
the other unavailable. The live announcement includes the output state
even when the visible status can rely on the adjacent console.
One polite, atomic status announces the outcome, distinguishing a completed
run with output from one that printed nothing. It does not read each write
aloud. Run and Stop identify the focusable output region they control.

The bottom rule of Home's features separates them from the illustrated use cases.
The three cards share a row below the heading from 48rem and stack below
that width. On mobile, the language and integration drawings sit beside their
headings. The runnable example keeps the full illustrated panel. The scenes show language files, a browser
integration and a linked example. The layers of each scene shift slightly on
hover and keyboard focus unless the reader prefers reduced motion. Subgrid
aligns the artwork, headings, descriptions and actions within each row while
text keeps its natural height.

Changelog is the shared release destination. Each note has a linkable
`#compatibility` section with native disclosures for supported features,
CPU and GPU setup and limits. These use the note's support record even when
the Playground runs another version. The documentation selector stays in Docs.
The existing `/versions/` address renders the same sections expanded for
the selected runtime so bookmarks to individual headings still work without
JavaScript. Its documentation links identify local previews.
History groups patch releases by major
and minor version. Rows stack on narrow screens.
On wider screens each version, title and release link share a row with
documentation links aligned under the title.
Backend cards share content rows through subgrid, including their nested native
definition lists, so setup labels and reference actions align as text wraps.
Content is a curated summary of those records, not another support policy.

The footer owns the gap after page content. Final marketing sections keep their
internal layout but omit trailing padding so two components do not accumulate
the same separation.

Original vector artwork is maintained under `src/assets/illustrations/`.
The finite build-only catalogue in `scripts/illustrations.mjs` supplies both
Astro and the curated Markdown overview. It accepts no arbitrary file path.
`Illustration` hides these contextual drawings from assistive technology;
the surrounding text and controls supply their meaning. The artwork contains
no script, external resource or IDs that could collide when repeated.
`illustrations.css` owns painting, line and shadow roles through the shared
theme tokens; each SVG owns its geometry. Depth uses the same subtle panel
shadow throughout, without detached ground ellipses. No drawing is a screenshot or a live
execution indicator. The original brand logos remain unmodified.
About relates a sum of squares to its surface. Contact pins two annotations
to one curve. The setup folder uses the two actual file names and has room
for the longer one even on a narrow phone.
The introductory article pairs the loss and gradient with a contour map.
The arrow points outwards from the input, perpendicular to its contour.
A short prediction about changing the input sign precedes the Playground link.

`IntegrationMap` keeps essential labels as native text. `ExampleDiagram` reads
explanatory data from the existing example catalogue, under the original-example
disclosure. Selection exposes the matching diagram; editing code does not turn
that illustration into an observation. Actual program output stays separate.
Layout wraps labels and diagram terms rather than scaling text down on mobile.
The Playground output shortcut opens the disclosure and focuses its summary.
Selecting a result highlights the corresponding input values and displays
the calculation without starting the runtime or changing the console.
Three stages let readers inspect the chosen inputs, intermediate operation
and result. Choosing a different result returns to the last stage.
The first gradient also outlines the matching forward square with a dashed
border. Only the original input contributes to the displayed derivative.
In a matrix product the highlighted row and column meet at the selected result.
When three terms cannot fit across, the two input matrices share a row
above the product from 14rem of available space. Only the noninteractive
input cells become more compact. Result buttons retain the control minimum.
The shortcut and calculation cells become available when their actions are
connected. The native disclosure and the original values remain readable
while scripts load. On narrow screens the selector identifies the current
example and an Edit code link goes directly to its textarea.

The Playground keeps its original explanation in the output column on wide
screens and below the code on smaller ones. A short successful run uses the
same mobile row as the idle prompt, with the live announcement retained.
The original first-gradient program and matching successful output unlock
a three-step descent simulation. Its mesh and samples are derived at build
time from the example inputs. Comparing learning rates 0.25 and 0.75 shows
that halving both coordinates and reversing their signs gives the same loss
as halving them alone. A restart returns to the first point. Stepping does
not run code or modify the console. The simulation starts collapsed on
narrow screens and disappears when the source differs from the executed code.

For a matching run of Matrix product, the matrix view groups actual output
values using the original operand and product shapes. Choose a product cell
to open its dot product calculation. Raw output keeps each language's original
format, including JavaScript's flat arrays. Editing disables the cell links
on the previous result. Running edited code, warnings and failures all use
the plain console.

References: [Starlight styling](https://starlight.astro.build/guides/css-and-tailwind/),
W3C [reflow](https://www.w3.org/WAI/WCAG22/Understanding/reflow.html),
[target sizes](https://www.w3.org/WAI/WCAG22/Understanding/target-size-minimum.html)
and [text-spacing overrides](https://www.w3.org/WAI/WCAG22/Understanding/text-spacing.html).
Text colors also follow the [contrast guidance](https://www.w3.org/WAI/WCAG22/Understanding/contrast-minimum.html).
The browser checks exercise bounded layout/accessibility conditions; they do
not establish complete WCAG conformance or physical-device qualification.

## Readable documentation diagrams and disclosures

The browser tab and chapter header identify the release without changing
the original heading or its anchor. Relevant references link to the original
example in Playground only for the release that Playground runs.
In all-version search, additional matching editions of a loaded document
share a disclosure with their own section links. Single-version searches
keep their own results and ranking.

Diagram source stays in a standalone disclosure. The adapter escapes source
newlines as HTML character references so a valid Mermaid blank line cannot end
the raw HTML block during Markdown rendering and hide later chapter content.
The Markdown pipeline test preserves exact decoded source; output verification
and all-page browser checks reject chapter content inside a source disclosure.
The shared disclosure role also resets framework marker masks and chrome, so
technical pages and the playground use the same interface labels and markers.

Markdown tables keep their native headers and cells inside a named, focusable
scroll area generated by the shared rehype table plugin. Its derived column
count sets a compact reading width for short values. On narrow screens, simple
two-column tables with short keys can wrap both columns side by side. Simple
multi-column prose and settings tables repeat the original column labels
beside stacked fields. Comparison tables retain their wider measure.
Each column fits within the actual scroll area, so its paragraphs
can be read after panning to that column. The surrounding page stays within the
viewport; horizontal navigation uses the shared keyboard focus treatment.
Table text and code still come from the original Markdown, without mobile copies.
The first column stays visible when two readable columns fit. A fading edge
indicates more content to the right. Overflowing documentation examples
offer reversible line wrapping above the sample using Expressive Code’s
presentation class. The copy control retains the original code. On pages
with an operation inventory, shortcuts near the title and in each module
focus the same search field without clearing the current filters.

Technical diagrams retain the coordinate dimensions of the rendered SVG instead
of shrinking their labels to fit a phone. The build reads each viewBox and writes
image dimensions into only the diagram HTML it owns. A named, focusable viewport
contains horizontal scrolling; captions, full-size links and original Mermaid
source stay outside that viewport. The build gives technical identifiers
room in both flowcharts and state diagrams. The renderer lays out
left-to-right flows vertically unless a lane declares its own direction.
Sequence diagrams wrap messages between participants at their original
type size and preserve the order of the lifelines.
The source disclosure always preserves the original Mermaid text. Layout
and renderer settings participate in the asset key. Dark mode adapts the
same SVG.
The native Fit to width checkbox offers a reversible overview without a
client-side renderer. With scripting, the generated width and viewport
size determine whether the control is useful. Diagrams taller than the screen
also offer a height-limited overview even when their width fits. In narrow columns, wide
diagrams have a bounded, keyboard-scrollable viewport. Switching back
from the overview restores both scroll axes. Fitting a wide diagram removes
the pan hint and keyboard stop. Diagrams wider than twice the reading area
use the label Overview. Other tall diagrams use Fit to screen.
Toggle it again to return to the previous reading
position, or select a point on the fitted image to magnify it. The entire
image and its vertical padding form one touch target. Keyboard
activation zooms to the center and returns focus to the scrollable image.
Enlarge opens the same SVG in a native dialog. Its zoom control keeps the
center in view while the original figure retains its size and pan position.
Close or Escape returns to the article.
The version picker identifies the Playground runtime independently of the
order of the published documentation versions.
The adapter retains its parsed AST until the diagram dimensions are available,
sizes only its owned diagram nodes, then serializes once. Code samples and
unrelated HTML are not searched or rewritten.

Run details, original-example explanations and Mermaid source share the
`disclosure` presentation role, with interface-sized labels and the same
plus/minus and focus treatment. Labels do not inherit different sizes from
their content: metadata, explanation and source code keep their own type roles.
They remain native details/summary controls with no new client script or state.

Idle measurement guidance has one owner in `run-summary.ts`, used by both the
static markup and the live renderer. Preparing runs and runs with no available
observations receive distinct messages; neither is told to start an idle run.

## GPU execution and resource feedback

Visitor controls and ordinary messages use CPU/GPU. WebGPU remains the browser
technology name in setup explanations, technical references, asset paths and
the unchanged `webgpu` device identifier in code. The concise Finished message
still requires acknowledged ordinary closure through the private control port;
the details explain that guarantee. Unavailable measurements, encoded-work
counts, software adapters and interrupted/unknown completion remain explicit.
Peak buffer memory describes tracked memory for the selected device, never
total browser RAM or GPU VRAM. Fixed dtype information belongs in code and the
compatibility reference rather than an editor control that offers no choice.

The shared Runner owns the device choice, independent drafts and execution
lifetime. Playground shows output beside the source on wide screens and before
the source in the single-column layout. Home places the editor above the run
controls. In both layouts the output follows the controls in keyboard order.
Home keeps real resource observations in Details below the output.
Playground places them after the workspace.
Execution does not scroll the page. If Run or Stop has focus when it becomes
disabled, focus stays on the action group. Tab reaches the available action
without a held key activating it. Otherwise focus stays where the visitor left
it, including the editor selection when using Ctrl+Enter or Command+Enter.
`presets.ts` adds visible device declarations only to curated programs;
`gpu-lease.ts` owns the page's managed Python GPU service. `RunSummary` renders
validated public observations through the same ink, spacing and type roles on
Home and Playground. There are no utilisation estimates or private API reads.
The summary uses aligned label/value rows in a narrow panel and three columns
when its own content width reaches 50rem, independent of the controls' viewport
breakpoint. Values wrap within their
cells, including loading and unavailable states. Browser checks measure the
actual text fragments, not only container rectangles, so clipping cannot be
hidden by the workspace's rounded border.
Python GPU data comes from the page-owned controller's public `diagnostics()`
at acquisition, existing resource messages and closure. Observations replace the
previous snapshot; no polling, sample history, per-operation work or private
connection fields are introduced. The local Python binding supplies CPU facts through its public `diagnostics()`;
the page supplies GPU facts from its own retained controller. The executor shares
CPU projection with JavaScript, captures the reader before edited code and keeps
one pre-close CPU snapshot so normal cleanup does not erase the peak or
WebAssembly capacity. Cumulative counts use the latest observation, including
work completed during cleanup. Reader failures do not prevent the independent cleanup
attempt or replace the original script failure. If the pre-close reading fails,
memory remains unavailable even when post-close counters can be read; reset
memory values are not presented as a measured zero. CPU details include kernel calls
and byte/copy counts in both directions; these are local transfers, not network
uploads. No interpreter heap or whole-device usage is inferred.
The explanation distinguishes the retained peak from the latest current GPU
buffers and pending work, which may include cleanup observations.
Run details omit unobserved metrics, keep measured zero visible and reset
their rows when the language, device or example actually changes. Re-selecting
the active choice preserves output, measurements and the details disclosure,
including keyboard navigation. Each draft retains its caret, selection direction
and editor scroll position. Reset restores the original code and clears results.
Undo or Control/Command+Z can recover the last reset draft for that example,
language and device, without running it. This recovery stays in page memory
until the visitor uses it, edits that selection again or leaves the page.
Before a run, feedback says Not started/No run yet; missing
peak memory after execution is labelled Unavailable. A failed bootstrap without a supported observation remains
unavailable; a CPU-only Python program in GPU mode can report real GPU zeros.

After building, run `npm --prefix website run test:gpu` for the explicit physical
qualification (installed Chrome by default, or `TABGRAD_BROWSER`). It uses the
built UI, unmodified packaged assets and actual response policies: eight GPU
programs, explicit placement, resource scope, partial failure, cancellation and
recovery. A missing, software or undisclosed adapter fails qualification. Normal
`test:browser` remains the Chrome/Firefox CPU and responsive-layout check.
GPU availability for visitors still depends on their browser/device and secure
isolated hosting; selecting WebGPU does not promise acceleration.

The preview applies COEP to Pagefind’s dedicated search
worker, as well as the execution workers, so search can use it from isolated
execution pages and ordinary documentation. It does not isolate all documentation
or grant Pagefind JavaScript eval. Browser checks query the real index from Home,
Playground and Docs and observe worker replies and absence of fallback warnings.
`scripts/delivery.mjs` is the response-policy reference, not a generated hosting
configuration. An authorized hosting implementation must apply and qualify those
document/worker distinctions at its destination. The preview redirects repeated
path separators to one canonical path, preserving queries and isolation.
The output verifier also checks the executor's bytes against its hash-named URL;
an existing filename alone cannot establish immutable content.

The release catalogue lists published releases, including the selected
runtime. The build rejects a runtime pin absent from that list, so updating the
package also requires reviewing its history entry. Only published entries appear
in the release history. Support documents alone do not establish publication.

The static Changelog includes completed documentation editions from v0.3.0.
Each build takes the dated section of `CHANGELOG.md` from the exact source
revision selected by the release catalogue and completion record. Its links
resolve to the same documentation edition or source revision. The standard
release build generates the index and individual pages automatically. Preview
candidates stay out of the archive and earlier releases link to GitHub.

The optional Playground examples use reviewed presets in
`src/playground/release-examples.ts` or the existing first gradient example.
Only published editions supported by the selected runtime offer a runnable
link. The link identifies a preset, language and device. It never contains
source code or starts execution. Adding a preset is independent of publishing
the notes.

## Result identity, console and example links

The shared Runner retains only the currently executed source string alongside
its displayed observations. Editing keeps that output and its real measurements,
with a previous-run label in place of the completion status when the text
differs. Returning to the exact executed text restores the original status. A new run replaces this snapshot; Reset and
selection changes clear it. No program history or per-operation tracking is added.

Python stdout and stderr use Pyodide's public byte-write handlers with one
streaming UTF-8 decoder per channel. The managed wrapper flushes both streams
before Python converts a raised exception
to its host diagnostic. After closure, the host flushes again for cleanup output
through the public interpreter API and completes each decoder. Text retains its
actual newline boundaries, including final partial lines, before normal
completion or a cooperative failure. Flush errors
remain run failures. Forced Stop still cannot promise final output or cleanup.
The shared character and logical-line budgets apply to the emitted text, not to
the number of writes. Rendering uses text nodes and does not append newlines.
JavaScript console formatting preserves non-finite numbers and negative zero in
scalars and containers; ordinary data keeps its compact JSON-style presentation.
This is readable console text, not a JSON export or a DevTools object inspector.

The focusable console limits plain text and raw output to half the small
viewport height. Native scrolling and selection retain every admitted line.
The matrix view fits its seven rows and controls without inner scrolling.
The worker payload limits apply independently. Errors show a headline and
available Python user line before the scrollable log. An expandable section
keeps the complete diagnostic available. Headline extraction is presentation-only;
unknown formats fall back to their first line and keep full details.

Playground reflects example, language and device in its address with replaceState,
without adding history entries on each selection. Unrelated query fields, the
fragment and history state are preserved. Back and Forward restore the selection
and its local draft. During execution, the address changes immediately and
the editor follows it when the run finishes or is stopped. Reloading the clean
address restores the preset.
Copy original example link builds a clean Playground address from only the
selected example, language and device. Clipboard failure leaves that same
address available for manual selection. Only the most recent copy action
can show feedback. Home leaves its own address unchanged. Continue in Playground
uses a temporary fragment to identify the requested edit. It never contains
program text and is consumed before in-page links can change the fragment,
even while the editor module is loading. A same-tab visit uses session storage.
For a modified or middle click, Home offers that snapshot through a separate
same-origin BroadcastChannel until claimed or 30 seconds have elapsed. This
works without sharing storage between tabs. The destination checks the example,
language and device before enabling editing. If the draft cannot be recovered,
the page identifies the original example. No visit runs code automatically.
Contributor qualification procedures remain repository links rather than
entries in the published usage reference.

## Native hosting preparation

`hosting/` owns the separately locked native emulator, checked payload exporter
and protected publisher. Its inventory reader has no HTML/build dependency; the
producer derives native policies from `scripts/delivery.mjs`. See the indexed
[publication procedure](../docs/website-publication.md) for local qualification,
source/credential separation, update retention and recovery. Merging this source
does not create a host, configure credentials or deploy the website.

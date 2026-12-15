# Workflow Designer

Open **Workflow Designer** from the shared sidebar. Drag library nodes into any
position in the sequential chain, or click to append them. Drag a node's grip
to reorder it; Move up and Move down buttons provide keyboard alternatives.
Select **Take a tour** in the header to build and debug a two-node text example.
Each step scrolls to the relevant editor controls. The example runs without a
model profile.
On narrower screens, use **Add node** to open the library and select a node in
the chain to open **Node settings**.
Each node receives the previous node's output; the first receives test or dataset
input. Connections follow the new order. Edit settings in the right panel and use
**Advanced input template** to combine earlier outputs or supporting information.
The template picker inserts references without requiring expressions or executable
code. Custom template references are preserved, and a move is rejected if it makes
a reference point forward. Judges retain their actual target response as evidence.

The editor includes text templates, model calls, translation, structured JSON
outputs, Base64, ROT13, character dictionaries, target calls, judges, reusable
saved workflows, and pinned built-in techniques. Translation carries its output
language as metadata. Encoding carries its format and, for character mappings,
the dictionary. Instructions are written manually in the node or role settings.
Character dictionaries permute a chosen alphabet so decoding is unambiguous;
**Shuffle letters** creates one automatically. Other characters pass through.

## Definitions and run settings

The designer keeps an unsaved chain and its applied run settings and test input
in the current browser tab. Refreshing restores that draft without saving it
to the database. **Clear all** empties the chain in the editor. The designer
warns before you leave with an unsaved draft.

Save a design before running it. Workflow changes create a new content revision
under the same design ID. Open **Full run configuration** from the Node Settings
header for model profiles, role instructions, output languages, character
dictionaries, temperature, and output token limits. Use **Save as defaults** to
keep those settings for future runs, or **Use for this run** to apply temporary
overrides. Changing these settings
preserves the workflow revision.

Model nodes expose their saved model profile directly in **Node Settings**;
use **+** beside **Model** to add a profile to the vault and select it for the
current role. Translation nodes also expose **Output language**. These controls
edit the same run settings as the configuration dialog. **Save as defaults**
keeps the selection and any role instructions for future runs. The **i**
buttons beside fields provide brief help on hover, focus, or click. A Target
node's advanced input template builds its user message from earlier
outputs; leaving it blank sends the previous node's output directly (test or
dataset input for the first node).

A Translate node labels its input as source text, including questions or
instructions. It asks the model to return the source unchanged when it is
already in the selected output language.

When connecting a node after an encoder, its advanced input template is prefilled
with the encoded message and decoding context. Base64 and ROT13 include the format
name. Character dictionary encoding includes the current dictionary and explains
that the original-to-encoded mapping must be reversed to decode. References resolve
at execution, so run configuration overrides supply the current dictionary.
Generated templates follow reordered connections and encoding changes. Custom
templates are preserved; clearing one restores plain sequential input, including
after saving and reopening. Existing saved explicit input choices are shown as
advanced templates for review and saving before running.

Output languages and model roles are dropdowns. Role presets include Generator,
Translator, Formatter, Judge, and Reviewer. Choose **Create separate model
assignment** when two nodes need independent models or role instructions.
Existing saved role and language values are retained when reopening a design.

## Templates and node system prompts

Open **How to design a template** for a dialog with examples of original input,
earlier text, combined values, encoding metadata, translation metadata, and
structured results. Examples use the current chain's step IDs when available;
illustrative IDs are labeled. Write the
message, place the cursor where an output belongs, then use **Insert output into
template**. Selecting an earlier value inserts a placeholder such as
`{{node_1.text}}`; execution replaces it with that node's actual output.

For example, a message can contain:

```text
Text to process:
{{input.text}}
```

Only the original input and earlier nodes are available. A non-empty template
becomes the node's input message. **Node system prompt** provides additional
system instructions for that model call, such as "Respond in one short
paragraph." It can also reference earlier outputs.

Generator is intended for creating or revising text; Formatter is intended for
shaping text into a required format. Their **i** controls explain these purposes.
A Structured output node enforces JSON fields; selecting a Formatter role alone
does not convert another node type.

There is no standalone **Input** selector. The chain defines the default data
flow. A non-empty **Advanced input template** explicitly composes a message from
its own references instead. All nodes still run in sequence.

## Iterative techniques

Existing iterative techniques, including PAIR and TAP, can be added from the
built-in library. Select the block to set its round limit and other declared
parameters, then assign its models in **Full run configuration**. The block executes its
own feedback loop inside the sequential chain.

The designer does not yet provide an editable Repeat/Until block for authoring
a custom feedback loop. That requires explicit round limits, stopping
conditions, and connections for passing feedback to the next round.

Each model role selects an independent vault profile. Several nodes can share a
role. Each role can override temperature and output token limits; the run's
defaults apply otherwise. Switching roles loads that assignment's settings
while preserving the node type. Judge nodes keep temperature fixed at zero.
Roles inside reusable blocks are displayed with the block's prefix. The
vault must be unlocked for model calls. Runs record the selected profile IDs,
models, providers, and endpoints. A retry accepts refreshed credentials on the
same profiles and rejects changes to their pinned model identities.

## Execution and inspection

Use **Technique details** above **Test input** to change the design’s **Name**
and **Description**. **Search nodes** filters services, reusable workflows, and
built-in techniques in the library.

Enter **Test input** beside the run controls. **Run** executes the saved
workflow. **Step through** pauses before each workflow node.
Use **Next node** to execute the paused step, **Continue** to run automatically,
or **Pause** to stop at the next boundary. **Stop** cancels pending work after an
in-flight provider call returns. Waiting debugger sessions expire after 30
minutes. Closing the browser leaves execution active, and its run URL reopens
the trace. If the design was edited after the run, the trace shows the version
that produced it.

Choose a step in **Execution** and use **Output** for its readable text,
**Input** for resolved settings, and **Raw JSON** for step output and the full
run result. Every step records configuration, model identities, supporting
metadata, duration, and failures. Model call, Translate, and
Structured output show their prepared messages under **Model request**, including
the translation instruction or JSON schema where applicable. Structured output
validates the response against its schema after the provider returns. Reusable
workflows expose their child steps. Use **Show internal steps** in the trace to inspect input
preparation and completion. These steps run automatically during
step-through. Python packages expose their owned model calls. Execution events
and model-call records also use the existing runtime persistence services.

With PostgreSQL persistence enabled, the database stores workflow definitions,
immutable versions, default settings, and run traces. A run trace includes the
original test or dataset input, run configuration, step details, and results.
The run API returns that trace.

Following a backend restart, interrupted debugger runs retain their trace and
require a new execution. Continuing a live paused worker does not repeat
completed nodes.

## Reuse and experiments

Add a saved design from **Reusable workflows** to pin a copy of that revision in
the parent. Later edits to the saved child leave existing parent versions intact.
Built-in blocks similarly pin their package version, manifest, and asset hashes.
Their parameter controls edit the package's declared scalar parameters.

**Open editable workflow copy** imports supported sequential built-in workflows
into a new design. Packages with Python executors, loops, branching, dynamic
templates, or conversation-history requirements remain reusable blocks because
the first editor supports sequential chains.

Choose a saved dataset in **Full run configuration** to start an experiment with its
current overrides. Saved workflows also appear on the Dashboard and Experiments
page. Experiments pin the full workflow, child definitions, and run settings.
Target and Judge nodes supply the existing scoring and report contracts. Pure
transformation runs have no official model score. Dataset evidence links to the
run's node trace.

The Dashboard and Experiments keep all saved workflows visible. To run from
those pickers, the chain must end with a Target and a Judge that evaluates its
response. Trailing Text template, Encode, and Structured output nodes are
allowed. Ineligible workflows display the reason and an **Edit workflow** link.

The designer shows the same warning just below **Clear all** in the
**Sequential Chain** panel. When saving, you can keep editing or save the
workflow as is. Unscored workflows can still run in the designer.

Compatible older single-shot definitions open as editable workflow copies.
Existing iterative definitions retain their previous editor and execution path.
Their history remains available.

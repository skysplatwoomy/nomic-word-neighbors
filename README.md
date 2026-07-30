# Local word neighbors

Find words with similar meanings using an Ollama embedding model that runs
completely locally. Nomic remains the zero-configuration default, but every
index records its own model, model digest, dimensions, and prompt convention.
This project:

- supports arbitrary Ollama embedding models, including custom models;
- builds a reusable index of up to 1,000,000 English words;
- searches focused 50k, default 100k, broad 300k, `ultra` 500k, or
  `ultraultra` 1M vocabulary slices;
- supports word-only, definition-only, and hybrid semantic ranking;
- resolves inflections and ambiguous forms across lemma families, with
  optional sense-balanced results;
- keeps separate, switchable indexes for different models and settings;
- saves `/config` preferences between sessions;
- performs no network requests while querying a completed index.

The default search returns the 30 closest words from the 100k vocabulary.

## Requirements

- Linux, macOS, or Windows
- About 4 GB of free disk space for the standard 300k build, or at least
  10 GB while building the complete 1M word and definition indexes
- [Git](https://git-scm.com/downloads)
- [Ollama](https://ollama.com/download)
- [`uv`](https://docs.astral.sh/uv/getting-started/installation/)

Python does not need to be installed separately. `uv` can download a compatible
Python version for this project.

## 1. Install Ollama and uv

### Linux

```bash
curl -fsSL https://ollama.com/install.sh | sh
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Restart the terminal if `uv` is not immediately found. Start Ollama if the
installer did not start its service:

```bash
sudo systemctl start ollama
```

On Linux systems without systemd, run `ollama serve` in a separate terminal
and leave it running.

### macOS

Install and launch [Ollama for macOS](https://ollama.com/download/mac), then
install `uv`:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Alternatively, both tools can be installed with Homebrew:

```bash
brew install ollama uv
```

Start the Ollama application before continuing.

### Windows

Install and launch [Ollama for Windows](https://ollama.com/download/windows).
Install `uv` from PowerShell:

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Open a new PowerShell window after installation.

## 2. Clone and install the project

```bash
git clone https://github.com/skysplatwoomy/nomic-word-neighbors.git
cd nomic-word-neighbors
uv sync --frozen
```

`uv sync --frozen` creates an isolated `.venv`, installs the locked
dependencies, and downloads a suitable Python version if necessary.

## 3. Download an embedding model

Make sure Ollama is running, then download the default model:

```bash
ollama pull nomic-embed-text:v1.5
```

The model download is approximately 274 MB.

You can use another Ollama embedding model instead. For example:

```bash
ollama pull mxbai-embed-large
```

## 4. Build the word index

```bash
uv run build-word-index
```

This builds the standard 300,000-word index and its definition index. Runtime
depends heavily on the model and whether Ollama uses a CPU or GPU. The builder
always creates everything needed for word, definition, and hybrid ranking:

1. embeds each vocabulary word;
2. downloads and parses the Kaikki English Wiktionary extract;
3. embeds dictionary senses without injecting their headword spelling;
4. creates a local approximate-search graph for definition candidates.

The original Nomic index keeps using the legacy `data/` layout rather than
being migrated or duplicated. New model profiles are stored under
`data/indexes/<model>-<fingerprint>/`. Vocabulary sources and definition
catalogs are shared so they are not downloaded or parsed separately for every
model.

Progress is saved throughout the word-vector, definition-vector, and search
graph stages. If the build is stopped, rerun the same command to resume:

```bash
uv run build-word-index
```

Keep Ollama running until the build finishes.

### Build with another model

Pass any embedding model already installed in Ollama:

```bash
uv run build-word-index --model mxbai-embed-large
```

The default `auto` prompt preset recognizes model names containing `nomic`,
`e5`, or `bge`. Unknown model names use the plain `{text}` format. You can
choose a preset explicitly:

```bash
uv run build-word-index \
  --model multilingual-e5-large \
  --prompt-preset e5
```

Available presets:

- `nomic`: `clustering: {text}` for both indexed text and queries
- `e5`: `query: {text}` for both, making similarity symmetric
- `bge`: plain `{text}` for both
- `plain`: plain `{text}` for both
- `custom`: user-supplied index and query templates

For a model with its own asymmetric document/query instructions:

```bash
uv run build-word-index \
  --model my-embedding-model \
  --prompt-preset custom \
  --index-template 'document: {text}' \
  --query-template 'query: {text}'
```

Each custom template must contain exactly one literal `{text}` placeholder.
Consult the model's documentation: a wrong prompt convention can produce a
valid index with poor relevance.

If the model supports Matryoshka or otherwise reduced embeddings, request a
smaller dimension:

```bash
uv run build-word-index \
  --model nomic-embed-text:v1.5 \
  --dimensions 256
```

Native and reduced dimensions are separate profiles and can coexist. The
builder probes the model, reads the actual returned dimension, and records it
in metadata; storage code does not assume 768 dimensions.

### Optional ultra indexes

Build the 500,000-word `ultra` index:

```bash
uv run build-word-index --words 500000
```

Or build the complete 1,000,000-word `ultraultra` index:

```bash
uv run build-word-index --words 1000000
```

Larger builds extend an existing smaller index and reuse compatible vectors
already calculated. They do not start over. Every build uses an approximately
475 MB compressed English Wiktionary extract from Kaikki; the download and
parsed cache are reused.

Approximate final vector-matrix sizes for the default 768-dimensional Nomic
profile:

- 300k: 900 MB
- `ultra` 500k: 1.4 GiB
- `ultraultra` 1M: 2.9 GiB

For the current 1M vocabulary, the generated definition index contains
615,185 senses. Its contiguous vectors use approximately 902 MB, its USearch
graph uses approximately 989 MB, and the complete `data/` directory uses
approximately 5.6 GB.

The smaller search modes remain slices of the same matrix, so their vectors
are never duplicated.

Definition vectors use the dimension returned by the configured embedding
model. The default Nomic configuration currently returns 768 dimensions, but
the index format does not assume that value.

### Build speed and tuning

The expensive part is model inference: a complete build embeds every word and
every eligible dictionary sense. The builder now keeps Ollama requests
streaming in deterministic order, writes vectors directly into memory-mapped
matrices, checkpoints vectors every 10,000 entries, checkpoints the USearch
graph every 250,000 entries, and prints a timing breakdown at the end.

Safe defaults are `--batch-size 256` and `--workers 1`. On a GPU with spare
memory, benchmark larger requests or two concurrent Ollama requests:

```bash
uv run build-word-index --batch-size 512 --workers 2
```

More workers are not automatically faster because Ollama may serialize work
on one GPU, and a large model may run out of memory. Increase one setting at a
time. Reduced dimensions greatly shrink vector matrices and usually speed up
USearch graph construction, but may trade away some ranking quality and do
not necessarily make model inference much faster.

The checkpoint intervals can also be tuned:

```bash
uv run build-word-index \
  --checkpoint-every 25000 \
  --graph-checkpoint-every 500000
```

Larger intervals reduce disk synchronization overhead but increase how much
work may need to be repeated after a hard crash. Keyboard interruption saves
the most recently completed batch before exiting.

## Usage

Start the interactive prompt:

```bash
uv run similar-words
```

Enter any word containing the letters `a-z`:

```text
Word neighbors using nomic-embed-text:v1.5 (100k vocabulary, top 30,
hybrid ranking, sense balance on).
Commands: /config, /quit, /exit
word> apple
```

Interactive commands:

- `/config` switches the active embedding index and changes the vocabulary
  mode, number of displayed words, ranking mode, definition-detail
  preference, and sense-balancing preference.
- `/quit` exits.
- `/exit` is an alias for `/quit`.

Choices made through `/config` are saved alongside the selected index and
reused in later sessions. The selected index also becomes the default for
future sessions.

Run a single query without entering interactive mode:

```bash
uv run similar-words apple
```

List all completed indexes, including their exact profile identifiers:

```bash
uv run similar-words --list-indexes
```

Temporarily query a particular profile without changing the active one:

```bash
uv run similar-words apple --index mxbai-embed-large:latest
uv run similar-words apple --index <profile-id>
```

A model name works when exactly one completed profile uses that name. Use the
profile id when multiple dimensions, prompt configurations, or model digests
exist for the same name.

Temporarily override the saved settings for one run:

```bash
uv run similar-words apple --vocab 50k --top 15
uv run similar-words banana --vocab 300k --top 50
uv run similar-words bank --ranking definition --details
uv run similar-words bank --ranking definition --short-details
uv run similar-words run --ranking word --no-details
uv run similar-words bank --balance-senses
uv run similar-words bank --no-balance-senses
```

Ranking modes:

- `word`: the original isolated-word embedding search
- `definition`: dictionary-sense similarity only
- `hybrid`: default; 80% definition similarity and 20% word similarity

The persistent definition-detail setting accepts `off`, `on`, or `short`.
`on` identifies the full query sense inline and prints the matched candidate
definition below the result. `short` first prints a numbered list of all query
definitions, then uses compact references such as
`[query sense: definition 2]` inline while retaining the candidate definition
beneath each result. `off` hides both. The corresponding temporary flags are
`--no-details`, `--details`, and `--short-details`.

Sense balancing is enabled by default. It selects one result at a time from
each query sense in dictionary order, while preserving exact-score order
within each sense and returning each lemma family at most once. This prevents
one obscure or generic meaning from consuming the entire result list. Turn it
off in `/config`, or temporarily with `--no-balance-senses`, to restore a
single global score order.

Available vocabulary modes:

- `50k`: focused and faster, containing the most common words
- `100k`: default balance of coverage and relevance
- `300k`: broad mode containing rare and specialized words
- `ultra`: experimental 500k mode containing additional dictionary headwords
- `ultraultra`: experimental 1M mode containing very rare headwords and forms

The ultra modes appear in `/config` immediately, but selecting one requires an
index built to at least that size.

The query does not need to appear in the vocabulary. In `definition` mode, a
query without an indexed dictionary sense prompts for:

- required definition text;
- optional part of speech;
- optional comma-separated semantic labels.

The supplied values are embedded with exactly the same definition prompt
format as indexed senses and apply only to that query. Leave the definition
blank to cancel and return to `word>` without searching. In non-interactive
single-query mode, blank input exits successfully.

Hybrid queries without a dictionary sense retain the explicit raw-word-vector
fallback because hybrid mode already incorporates word embeddings. Sense
balancing does not affect that fallback. An exact copy of every query is
removed from its own results.

## Index and settings management

To deliberately discard and rebuild one exact model profile, repeat its build
arguments with `--force`:

```bash
uv run build-word-index --force
uv run build-word-index \
  --model mxbai-embed-large \
  --prompt-preset plain \
  --force
```

`--force` does not delete other model profiles or shared source downloads.
Saved `/config` preferences are kept when an index is rebuilt. Building a
larger vocabulary with the same exact profile extends its matrices and reuses
the existing prefix.

The resolved Ollama model digest is part of a profile. If a tag is updated,
the next build creates a new profile instead of silently mixing vectors from
two model revisions. Querying an old profile fails clearly if the installed
tag no longer has its recorded digest; reinstall that revision or build the
new one.

To store the index and settings in a different location, pass the same
directory to both commands:

```bash
uv run build-word-index --data-dir /path/to/word-data
uv run similar-words --data-dir /path/to/word-data
```

The most recently completed build becomes active. A failed or interrupted new
profile is not offered by `--list-indexes` and does not replace the current
active profile.

## Troubleshooting

### Cannot connect to Ollama

Start Ollama and retry:

```bash
ollama serve
```

On a Linux systemd installation:

```bash
sudo systemctl start ollama
sudo systemctl status ollama
```

### The model is missing

```bash
ollama pull nomic-embed-text:v1.5
```

For a custom index, pull the exact model shown by `--list-indexes` instead.

### A model tag changed

Indexes validate the installed model digest before querying. If an Ollama tag
now points to different weights, rebuild with the same `--model` and prompt
arguments. The old files remain available and the new digest gets its own
profile directory.

### An interrupted index will not resume

The builder validates the model digest, prompts, dimensions, vocabulary, and
partial matrix before resuming. Run the exact same model/profile arguments as
the interrupted build. If those files are incompatible and restarting that
profile is acceptable:

```bash
uv run build-word-index --force
```

### The definition index is missing

Rerun the builder with the same model/profile arguments and word count as the
completed word index:

```bash
uv run build-word-index --words 1000000
uv run build-word-index \
  --model mxbai-embed-large \
  --prompt-preset plain \
  --words 1000000
```

Until a new model profile is complete, the previously active profile remains
selected.

### Change temporary query settings

Use `--vocab`, `--top`, `--ranking`, `--details`, `--short-details`,
`--no-details`, `--balance-senses`, and `--no-balance-senses`. These flags do
not overwrite the values saved by `/config`:

```bash
uv run similar-words example --vocab 100k --top 30
```

## Development

Run the tests:

```bash
uv run pytest
```

The vocabulary preserves a fixed source order so larger indexes can extend
smaller ones:

1. `wordfreq`'s frequency-ranked English large wordlist
2. the MIT-licensed `english-words` Web2 dictionary
3. the MIT-licensed `english-words` GCIDE dictionary
4. English Wiktionary headwords and forms from
   [Kaikki](https://kaikki.org/dictionary/English/), derived from Wiktionary
   under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)

Only unique lowercase entries matching `[a-z]+` are indexed. Kaikki headwords
are ordered before derived forms, keeping the 500k mode cleaner while allowing
the 1M mode to reach maximum breadth. The downloaded source and generated
index remain local and are excluded from Git.

For definition ranking, Kaikki senses are stored separately from grammatical
`form-of` and `alt-of` relationships. A spelling can belong to multiple lemma
families, and definition/hybrid output returns at most one representative from
each matched family. The canonical family headword is preferred as the
displayed representative when it is present in the active vocabulary. Sense
prompts contain only part of speech, selected semantic labels, and definition
text; the headword is not inserted.

USearch retrieves likely definition senses from a float16 cosine HNSW graph.
Final scores are recalculated from a separate contiguous, memory-mapped
float16 vector matrix, using float32 arithmetic after quantization. The project
manifest allows compatible USearch 2.x releases, while `uv.lock` pins the
exact tested release.

# Nomic word neighbors

Find words with similar meanings using a completely local embedding model.
This project:

- runs `nomic-embed-text:v1.5` through [Ollama](https://ollama.com/);
- builds a reusable index of 300,000 English words;
- searches focused 50k, default 100k, or broad 300k vocabulary slices;
- saves `/config` preferences between sessions;
- performs no network requests after setup.

The default search returns the 30 closest words from the 100k vocabulary.

## Requirements

- Linux, macOS, or Windows
- About 2 GB of free disk space for the model, environment, and word index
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

## 3. Download the embedding model

Make sure Ollama is running, then download the pinned model:

```bash
ollama pull nomic-embed-text:v1.5
```

The model download is approximately 274 MB.

## 4. Build the word index

```bash
uv run build-word-index
```

This is a one-time operation that embeds 300,000 words. Runtime depends on the
CPU or GPU; expect it to take several minutes or longer. The completed
float32 index is approximately 900 MB and is stored in `data/`.

Progress is saved after every batch. If the build is stopped, rerun the same
command to resume from the latest completed batch:

```bash
uv run build-word-index
```

Keep Ollama running until the build finishes.

## Usage

Start the interactive prompt:

```bash
uv run similar-words
```

Enter any word containing the letters `a-z`:

```text
Nomic word neighbors (100k vocabulary, top 30). Commands: /config, /quit, /exit
word> apple
```

Interactive commands:

- `/config` changes the vocabulary size and number of displayed words.
- `/quit` exits.
- `/exit` is an alias for `/quit`.

Choices made through `/config` are saved in `data/settings.json` and reused in
later sessions.

Run a single query without entering interactive mode:

```bash
uv run similar-words apple
```

Temporarily override the saved settings for one run:

```bash
uv run similar-words apple --vocab 50k --top 15
uv run similar-words banana --vocab 300k --top 50
```

Available vocabulary modes:

- `50k`: focused and faster, containing the most common words
- `100k`: default balance of coverage and relevance
- `300k`: broad mode containing rare and specialized words

The query does not need to appear in the vocabulary. An exact copy of the
query is removed from its own results.

## Index and settings management

To deliberately discard and rebuild the index:

```bash
uv run build-word-index --force
```

Saved `/config` preferences are kept when the index is rebuilt.

To store the index and settings in a different location, pass the same
directory to both commands:

```bash
uv run build-word-index --data-dir /path/to/word-data
uv run similar-words --data-dir /path/to/word-data
```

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

### An interrupted index will not resume

The builder validates the model, vocabulary, and partial matrix before
resuming. If those files are incompatible and restarting is acceptable:

```bash
uv run build-word-index --force
```

### Change temporary query settings

Use `--vocab` and `--top`. These flags do not overwrite the values saved by
`/config`:

```bash
uv run similar-words example --vocab 100k --top 30
```

## Development

Run the tests:

```bash
uv run pytest
```

The vocabulary starts with `wordfreq`'s frequency-ranked English large
wordlist. Because that source contains fewer than 300,000 eligible lowercase
ASCII entries, the broad tail is filled deterministically from the
MIT-licensed `english-words` Web2 dictionary. Only unique entries matching
`[a-z]+` are indexed.

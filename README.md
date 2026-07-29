# Nomic word neighbors

This project builds a local, reusable embedding index of 300,000 English words
and searches it with `nomic-embed-text:v1.5` through Ollama. The default search
uses the most frequent 100,000 words; focused 50,000-word and broad
300,000-word modes use slices of the same index.

## Setup

Ollama, Python 3.12, and `uv` are already installed on this machine.

```bash
uv sync
ollama pull nomic-embed-text:v1.5
uv run build-word-index
```

The last command is a long, one-time CPU job. It writes progress after every
batch and can be stopped with Ctrl-C and resumed by running the same command.
The completed float32 matrix uses about 900 MB in `data/`.

If Ollama is not running, start the installed service:

```bash
sudo systemctl start ollama
```

For a manually managed Ollama process, run `ollama serve` in another terminal.

## Use

Start an interactive prompt:

```bash
uv run similar-words
```

Inside the prompt, use `/config` to change the 50k/100k/300k vocabulary
mode and the number of results. These choices are saved in
`data/settings.json` and reused in later sessions. Use `/quit` to exit.
`/exit` is an equivalent exit command. Explicit `--vocab` and `--top` options
override the saved settings for one run without changing them.

Run one query:

```bash
uv run similar-words apple
```

Choose a vocabulary mode or result count:

```bash
uv run similar-words apple --vocab 50k
uv run similar-words apple --vocab 300k --top 20
```

The query may be any nonempty word containing the letters `a-z`, including a
word that was not present in the downloaded vocabulary. An exact copy of the
query is removed from its own results.

## Index maintenance

The vocabulary begins with `wordfreq`'s frequency-ranked English large
wordlist. Because it contains fewer than 300,000 eligible ASCII entries, the
broad tail is filled deterministically from the MIT-licensed `english-words`
Web2 dictionary. Only unique, already-lowercase entries matching `[a-z]+` are
retained. The 50k and 100k modes stay entirely within the frequency-ranked
portion.

To deliberately discard and rebuild an existing index:

```bash
uv run build-word-index --force
```

To store the index elsewhere, pass the same `--data-dir PATH` to both
`build-word-index` and `similar-words`.

Run tests with:

```bash
uv run pytest
```

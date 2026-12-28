# Contributing

Bug reports and pull requests are welcome.

```bash
pip install -e ".[train,bench,dev]"
ruff check .
ruff format --check .
mypy src
pytest
```

- Add a test for every change in behaviour.
- Do not commit datasets, trained models or transcripts. Tests use made-up sentences.
- For a change to the labels, the scores or the default model, open an issue first.
- When you report a wrong result, include the input text, the output and the model name.

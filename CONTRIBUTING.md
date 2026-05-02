# Contributing

Contributions are welcome after the repository is made public.

## Development Setup

Install Python dependencies:

```bash
pip install -r requirements.txt
pip install -r backend/requirements.txt
```

Install frontend dependencies:

```bash
cd frontend
npm install
```

## Local Checks

Before opening a pull request, run the relevant checks for the files you changed:

```bash
python evaluate.py
```

```bash
cd frontend
npm run build
```

If you cannot run a check because it requires a private dataset or checkpoint, mention that in the pull request.

## Pull Request Guidelines

- Keep changes focused.
- Do not commit datasets, model weights, uploads, generated outputs, logs, or `.env` files.
- Include screenshots for frontend changes.
- Include evaluation notes for model or preprocessing changes.
- Document any new environment variables.

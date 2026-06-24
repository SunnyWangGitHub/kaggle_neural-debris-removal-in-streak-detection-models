# Credentials

Do not commit real credentials to this repository.

## Recommended Local Setup

Classic Kaggle API:

```bash
mkdir -p ~/.kaggle
chmod 700 ~/.kaggle
# Place kaggle.json here manually.
chmod 600 ~/.kaggle/kaggle.json
```

Bearer token setup:

```bash
mkdir -p ~/.kaggle
chmod 700 ~/.kaggle
# Place the private token in this file manually.
chmod 600 ~/.kaggle/access_token
```

Environment variable setup:

```bash
cp .env.example .env
# Edit .env locally. Do not commit it.
```

Then:

```bash
export KAGGLE_API_TOKEN="$(cat ~/.kaggle/access_token)"
```

or:

```bash
export KAGGLE_USERNAME="your_username"
export KAGGLE_KEY="your_api_key"
```

## Why the Token Is Not in Git

Kaggle tokens grant account access. If a token is committed, even to a private repository, it can be leaked through forks, logs, screenshots, cached diffs, or automated scanners. Treat it like a password.

This repo includes scripts that read credentials from private local files or environment variables instead.


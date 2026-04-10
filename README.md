# ScenarioLab

ScenarioLab runs a multi-agent simulation powered by Groq LLMs.

## FastAPI + Frontend (new)

### 1) Activate compatible environment

Use `deepenv` (Python 3.11):

```bash
source deepenv/bin/activate
```

### 2) Install dependencies

```bash
pip install -r requirements.txt
```

### 3) Run the API server

```bash
python -m uvicorn api:app --app-dir backend --host 127.0.0.1 --port 8001
```

### 4) Open frontend

- App: http://127.0.0.1:8001
- API docs: http://127.0.0.1:8001/docs

## API

### Health check

```bash
curl http://127.0.0.1:8001/health
```

### Run simulation

```bash
curl -X POST http://127.0.0.1:8001/simulate \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "simulate 30 wolves and 100 rabbits for 5 years in a dense forest",
    "ticks": 3
  }'
```

## Existing CLI (still available)

```bash
python backend/main.py --prompt "simulate 30 wolves and 100 rabbits" --ticks 3
```

## Environment

Set at least one Groq key in `.env`:

- `GROQ_API_KEY`
- or `GROQ_API_KEY_1`, `GROQ_API_KEY_2`, `GROQ_API_KEY_3`
- or `GROQ_API_KEYS` as comma-separated values

Optional:

- `GROQ_MODEL` (defaults to `llama-3.3-70b-versatile`)

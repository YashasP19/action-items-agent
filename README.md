# action-items-agent

An [AgentSystems](https://github.com/agentsystems/agentsystems) agent that turns messy meeting notes into a list of action items (`task`, `owner`, `deadline`).

A rule-based pass finds obvious items; a small model (`gemma3:1b`) adds ones the rules missed. If the model is unavailable, the rule-based result is returned.

```bash
pip install -r requirements.txt -r requirements-dev.txt
pytest -q
uvicorn main:app --port 8000
curl -s localhost:8000/invoke -H 'content-type: application/json' \
  -d '{"notes":"Alice will send the budget by Friday."}'
```

Listed in the [agent-index](https://github.com/agentsystems/agent-index). Inclusion there is not an endorsement.

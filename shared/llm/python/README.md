# lfd-llm

OpenAI calls with usage and cost per call, for the Learn from Data backends. See [../SPEC.md](../SPEC.md).

```
lfd-llm @ https://github.com/dezwier/learnfromdata/archive/<commit>.tar.gz#subdirectory=shared/llm/python
```

```python
from lfd_llm import LLM, UsageStore
from lfd_llm.router import usage_router

llm = LLM.from_env("mesozoica", store=UsageStore(engine))
facts = llm.json("Return {\"name\": …} for …", feature="dinosaur_enrichment").value
app.include_router(usage_router(llm.store, app="mesozoica"), prefix="/api/v1")
```

```bash
pip install -e '.[fastapi]' pytest httpx && pytest -q
```

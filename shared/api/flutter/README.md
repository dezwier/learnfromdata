# lfd_api

The HTTP client of the Learn from Data apps: the user's token, one refresh on a 401, retries of reads, timeouts, and typed errors (`ApiException`, with the API's `code` and `retryAfter` on a 429). See [../SPEC.md](../SPEC.md).

```yaml
lfd_api:
  git:
    url: https://github.com/dezwier/learnfromdata.git
    path: shared/api/flutter
```

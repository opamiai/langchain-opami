# LangChain docs listing: `langchain-opami` (Python)

Rules read on 2026-12-12 from `langchain-ai/docs`: `src/oss/contributing/integrations-langchain.mdx` and `.github/ISSUE_TEMPLATE/06-integration-submission.yml`.

Packages under 50,000 monthly downloads are listed through the "Integration listing" issue form. After a maintainer applies the `integration-run` label, automation opens the docs PR. Manual listing PRs are closed by automation, so do not open one.

## Form fields

| Field id | Value |
|---|---|
| title (issue title) | `[integration]: langchain-opami (Python)` |
| display_name | `OpamiProtectMiddleware` |
| language | `Python` |
| component | `middleware` |
| pypi_package | `langchain-opami` |
| npm_package | (empty) |
| docs_url | `https://github.com/opamiai/langchain-opami#readme` |
| github_repo | `opamiai/langchain-opami` |
| provider_description | Opami Protect replaces private data in prompts with placeholders before the model call and puts the real details back in the answer. (132 characters; limit 160) |
| capability_notes | (empty; optional, only for chat and vectorstores) |
| confirmations | Tick "The package is already published on PyPI and/or npm." (required; a URL cannot tick it) |

## Prefilled URL

```
https://github.com/langchain-ai/docs/issues/new?template=06-integration-submission.yml&title=%5Bintegration%5D%3A%20langchain-opami%20%28Python%29&display_name=OpamiProtectMiddleware&language=Python&component=middleware&pypi_package=langchain-opami&docs_url=https%3A%2F%2Fgithub.com%2Fopamiai%2Flangchain-opami%23readme&github_repo=opamiai%2Flangchain-opami&provider_description=Opami%20Protect%20replaces%20private%20data%20in%20prompts%20with%20placeholders%20before%20the%20model%20call%20and%20puts%20the%20real%20details%20back%20in%20the%20answer.
```

`npm_package` is left out because it is empty.

## Who files it, and after

- The Orch session submits the prefilled form in the browser as the Opami GitHub account, signed in as `opami-ai`. No `gh` or API filing (decision 9222).
- Submit only after `langchain-opami` 0.1.0 is on PyPI (`https://pypi.org/pypi/langchain-opami/0.1.0/json` answers 200).
- An agent answers maintainer questions the same day.
- Anything about price, licence terms or support goes to Greg.

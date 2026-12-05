# Security policy

Do not open a public issue for vulnerabilities. Use GitHub Security Advisories
for this repository, or contact the maintainer via the profile.

This bridge runs a self-hosted runner with repository write credentials. Treat
the runner, PAT and `DEEPSEEK_API_KEY` as production secrets. Never paste secrets
into issues, prompts, project contexts, or test fixtures.

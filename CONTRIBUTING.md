# Contributing

Open an issue for substantial changes. Fork the repository, create a focused branch and submit a pull request against master. Keep commits small and descriptive.

Use Python 3.11–3.14. Install test dependencies with `python -m pip install ".[test]"` and run `python -m pytest -m "not live"`, `python -m build` and `python -m coverage run -m pytest -m "not live"`. Preserve existing coverage requirements and public contracts. Add regression tests for bug fixes. Live provider calls must be opt-in; never include credentials or real user data.

Do not modify release versions or publishing credentials without maintainer coordination. All contributions must be yours to submit and are provided under the repository's MIT license. Disclose third-party code and its license.

Security issues must follow SECURITY.md. The maintainer decides whether to merge contributions.

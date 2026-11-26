# NeuroForge — Engineering Standards

## 1. Code Quality

- Use readable, explicit Python.
- Prefer simple functions and cohesive modules.
- Avoid premature abstractions.
- Use type annotations for public interfaces and important domain objects.
- Avoid broad `except Exception` unless at a boundary with deliberate logging/recovery.
- Do not swallow errors.
- Avoid mutable global state.
- Configuration should be explicit.
- Keep functions focused.
- Explain non-obvious algorithms and policies.
- Do not add comments that merely restate code.

## 2. Formatting/Linting

Proposed tooling:
- Ruff for lint and formatting;
- Pytest;
- type checker introduced as project maturity requires.

Tool versions and configuration must be recorded in `pyproject.toml` when approved.

## 3. Testing Pyramid

### Unit
Pure domain policies:
- metrics;
- constraint evaluator;
- state transitions;
- configuration validation;
- fingerprinting;
- selection policy.

### Integration
- loader/profile/validation;
- split/preprocess/train/evaluate;
- persistence;
- artifact store;
- tracking adapters.

### System
Complete user workflow with a small deterministic fixture dataset.

### Agent
Mock provider outputs; validate tools, proposals, budgets, and failure paths. Do not rely on nondeterministic live LLM calls in normal CI.

## 4. Test Data

Use small, checked-in, non-sensitive fixtures. Clearly label synthetic fixtures. Do not accidentally commit user/private datasets.

## 5. ML Test Practices

- Tests should use known seeds where applicable.
- Avoid asserting exact floating-point values across unsupported environments unless tolerance is specified.
- Test metric calculation independently from training.
- Test split isolation.
- Test that preprocessing is fitted only on training data.
- Test constraint boundary cases.
- Test undefined metric behavior.
- Test no-feasible-candidate behavior.
- Test resource-budget enforcement.
- Test artifact integrity.

## 6. Experiment Records

Experiment config is immutable after creation. Changed config means a new experiment.

Every record should contain enough provenance for analysis and reasonable reproduction. Failed runs must be retained.

## 7. Data Integrity

- Do not overwrite input data.
- Do not silently drop rows/columns.
- Record data transformations.
- Validate target and feature schema.
- Treat data profiling as potentially sensitive; avoid dumping raw rows.
- Minimize raw data sent to external LLM providers.

## 8. Evaluation Policy

- Split before fit.
- Fit preprocessing only on train.
- Tune on validation.
- Keep test protected.
- Record positive class and threshold.
- Record split method, seed, and partition sizes.
- Use group/time-aware splitting when required.
- Do not assume random splitting is always valid.

## 9. Benchmarking

- Document measurement protocol.
- Include warm-up.
- Repeated measurements.
- Record batch size, thread count, hardware, software, and measurement statistic.
- Use p50/p95/p99 where relevant.
- Do not compare incomparable protocols.
- Benchmark artifact in the intended inference path, not an unrelated approximation.

## 10. Artifact Security

- Hash artifacts.
- Validate paths.
- Do not load untrusted serialized model artifacts without explicit security consideration.
- Never store credentials in artifacts/manifests.
- Use safe formats where practical.
- Document risks of pickle/joblib.

## 11. Dependencies

Every new dependency needs a rationale:
- feature necessity;
- alternatives;
- maintenance;
- compatibility;
- license;
- package size;
- security;
- hardware impact.

Avoid dependency duplication. Introduce dependencies in the phase where needed.

## 12. Resource Standards

- Initial concurrency: 1.
- Define timeouts.
- Define trial budgets.
- Avoid unbounded memory use.
- Check GPU runtime rather than assuming it.
- CPU fallback must be supported for initial core.
- Use conservative thread settings on the user's 16 GB system.
- Resource-heavy test suites should be opt-in.

## 13. Documentation

Update docs when behavior, interface, architecture, configuration, or acceptance criteria change.

Documentation must reflect actual implementation, not planned future features. Label planned features as planned.

## 14. Git/Change Discipline

- Inspect `git status` before work.
- Do not discard user changes.
- Avoid broad reformatting.
- Keep changes scoped.
- Do not commit/push unless explicitly authorized.
- Review diff.
- Mention files changed and commands run.

## 15. Definition of Done

A task is done only if:
- acceptance criteria are met;
- implementation is scoped;
- tests are added/updated;
- relevant tests were run;
- results are reported accurately;
- docs/status are updated;
- limitations are recorded;
- diff was inspected.

“Code written” alone is not Done.

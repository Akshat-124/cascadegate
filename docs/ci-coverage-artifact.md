# CI coverage artifact — one manual step

Coverage already runs in CI: `pytest` is configured (pyproject.toml) to
measure `app` + `evals`, print the report in the CI log, and write
`coverage.xml`, failing the build below 80%.

Publishing `coverage.xml` as a downloadable CI artifact needs one step
in `.github/workflows/ci.yml`, which only the repo owner can add (the
automation app has no Workflows permission). Add this step to the
`lint-and-test` job, after "Run tests":

```yaml
      - name: Upload coverage report
        if: always()
        uses: actions/upload-artifact@v4
        with:
          name: coverage-report
          path: coverage.xml
```

Until that step lands, the coverage report is visible in the CI log of
every run; only the downloadable artifact is pending.

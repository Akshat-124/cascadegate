"""Deploy assets (#17): Helm chart structure and k6 script.

`helm lint`/`helm template` and a real k6 run are verified manually
(results recorded in deploy/k6/); these tests keep the chart honest in
CI where helm/k6 binaries are not installed.
"""

import pathlib

import yaml

ROOT = pathlib.Path(__file__).resolve().parent.parent
CHART = ROOT / "deploy/helm/cascadegate"


def test_chart_files_exist() -> None:
    for rel in (
        "Chart.yaml",
        "values.yaml",
        "templates/deployment.yaml",
        "templates/service.yaml",
        "templates/configmap.yaml",
        "templates/hpa.yaml",
        "templates/redis.yaml",
        "templates/_helpers.tpl",
        "templates/NOTES.txt",
        "files/policy.yaml",
    ):
        assert (CHART / rel).exists(), rel


def test_values_have_resources_probes_and_no_plaintext_secrets() -> None:
    values = yaml.safe_load((CHART / "values.yaml").read_text())
    assert values["resources"]["limits"]["cpu"]
    assert values["resources"]["requests"]["memory"]
    assert values["autoscaling"]["enabled"] is True
    assert values["autoscaling"]["targetCPUUtilizationPercentage"] == 70
    # Keys only via an existing Secret reference, never values.
    assert values["existingSecret"] == ""
    text = (CHART / "values.yaml").read_text().lower()
    for forbidden in ("api_key:", "apikey:", "password:", "sk-"):
        assert forbidden not in text
    deployment = (CHART / "templates/deployment.yaml").read_text()
    assert "livenessProbe" in deployment
    assert "readinessProbe" in deployment
    assert "secretRef" in deployment
    assert "existingSecret" in deployment


def test_hpa_uses_autoscaling_v2_with_cpu_and_memory() -> None:
    hpa = (CHART / "templates/hpa.yaml").read_text()
    assert "autoscaling/v2" in hpa
    assert "HorizontalPodAutoscaler" in hpa
    assert "name: cpu" in hpa
    assert "name: memory" in hpa
    # Request-rate metric is opt-in (needs a custom-metrics adapter).
    assert "requestRate.enabled" in hpa


def test_chart_policy_matches_app_policy() -> None:
    chart_policy = (CHART / "files/policy.yaml").read_text()
    app_policy = (ROOT / "app/policy.yaml").read_text()
    assert chart_policy == app_policy


def test_k6_script_and_recorded_results() -> None:
    script = (ROOT / "deploy/k6/load-test.js").read_text()
    assert "constant-arrival-rate" in script
    assert "http_req_duration" in script
    assert "p(95)" in script
    results = (ROOT / "deploy/k6/results-2026-12-26-local-mock.md").read_text()
    assert "mock" in results.lower()
    assert "20 RPS" in results
    assert "p95" in results
    assert "production capacity" in results
    assert "do not quote" in results

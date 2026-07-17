from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import mlflow
import mlflow.pyfunc
from databricks import agents

from deployment.deploy import (
    PIP_REQUIREMENTS,
    ROOT,
    patch_mlflow_model_code_path_for_windows,
    require_env,
)


def _deployment_value(deployment: Any, name: str):
    if isinstance(deployment, dict):
        return deployment.get(name)
    return getattr(deployment, name, None)


def _patch_pyfunc_model_code_path_for_windows() -> None:
    def validate_and_get_model_code_path(
        model_code_path: str, temp_dir: str | None = None
    ) -> str:
        path = Path(model_code_path)
        full_path = (ROOT / path).resolve() if not path.is_absolute() else path.resolve()
        if not full_path.exists():
            raise OSError(f"Model code path does not exist: {full_path}")
        return full_path.relative_to(ROOT).as_posix()

    mlflow.pyfunc._validate_and_get_model_code_path = validate_and_get_model_code_path


def _endpoint_environment() -> dict[str, str]:
    secret_scope = os.environ.get("DATABRICKS_SECRET_SCOPE", "cs4603-deploy")

    return {
        "DATABRICKS_HOST": f"{{{{secrets/{secret_scope}/DATABRICKS_HOST}}}}",
        "DATABRICKS_TOKEN": f"{{{{secrets/{secret_scope}/DATABRICKS_TOKEN}}}}",
        "DATABRICKS_MODEL": f"{{{{secrets/{secret_scope}/DATABRICKS_MODEL}}}}",
        "VECTOR_SEARCH_ENDPOINT": require_env("VECTOR_SEARCH_ENDPOINT"),
        "VECTOR_SEARCH_INDEX": require_env("VECTOR_SEARCH_INDEX"),
        "EMBEDDINGS_ENDPOINT": require_env("EMBEDDINGS_ENDPOINT"),
    }


def log_and_register_agent() -> tuple[str, int]:
    os.chdir(ROOT)
    patch_mlflow_model_code_path_for_windows()
    _patch_pyfunc_model_code_path_for_windows()

    catalog = require_env("UC_CATALOG")
    schema = require_env("UC_SCHEMA")
    model_name = os.environ.get("UC_MODEL_NAME", "wajdan_rasool_document_analyst")
    experiment_name = os.environ.get(
        "MLFLOW_EXPERIMENT_NAME",
        "/Users/rasoolwajdan@gmail.com/pa4-document-analyst",
    )

    mlflow.set_tracking_uri("databricks")
    mlflow.set_registry_uri("databricks-uc")
    mlflow.set_experiment(experiment_name)

    with mlflow.start_run():
        model_info = mlflow.pyfunc.log_model(
            python_model="deployment/agent_model_agents.py",
            name="agent",
            code_paths=[
                "agent",
                "rag",
                "tools",
                "config.py",
            ],
            pip_requirements=PIP_REQUIREMENTS,
            input_example={
                "messages": [
                    {
                        "role": "user",
                        "content": "What was Meridian's net income in 2023?",
                    }
                ]
            },
        )

    uc_model_name = f"{catalog}.{schema}.{model_name}"
    registered = mlflow.register_model(model_info.model_uri, uc_model_name)

    print(f"Registered model: {uc_model_name}")
    print(f"Registered version: {registered.version}")

    return uc_model_name, int(registered.version)


def deploy_with_agents(uc_model_name: str, model_version: int):
    endpoint_name = os.environ.get(
        "AGENTS_SERVING_ENDPOINT_NAME",
        "wajdan-rasool-document-analyst-agents",
    )

    deployment = agents.deploy(
        model_name=uc_model_name,
        model_version=model_version,
        scale_to_zero=True,
        endpoint_name=endpoint_name,
        workload_size="Small",
        environment_vars=_endpoint_environment(),
    )

    endpoint = (
        _deployment_value(deployment, "endpoint_name")
        or _deployment_value(deployment, "serving_endpoint_name")
        or endpoint_name
    )

    review_app_url = _deployment_value(deployment, "review_app_url")
    review_app = _deployment_value(deployment, "review_app")
    if review_app_url is None and review_app is not None:
        review_app_url = _deployment_value(review_app, "url")

    print(f"Agents endpoint: {endpoint}")
    print(f"Review App URL: {review_app_url}")
    print(f"Deployment: {deployment}")

    return deployment


def main() -> None:
    uc_model_name, model_version = log_and_register_agent()
    deploy_with_agents(uc_model_name, model_version)


if __name__ == "__main__":
    main()

from __future__ import annotations

import os
from pathlib import Path

import mlflow
import mlflow.langchain
from databricks.sdk import WorkspaceClient
from databricks.sdk.errors import ResourceDoesNotExist
from databricks.sdk.service.serving import (
    EndpointCoreConfigInput,
    Route,
    ServedEntityInput,
    TrafficConfig,
)
from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parents[1]

PIP_REQUIREMENTS = [
    "mlflow>=2.16.0",
    "langgraph>=0.2.0",
    "langchain>=0.3.0",
    "langchain-core>=0.3.0",
    "langchain-openai>=0.2.0",
    "databricks-langchain>=0.1.0",
    "databricks-vectorsearch>=0.40",
    "databricks-sdk>=0.23.0",
    "mcp>=1.0.0",
    "langchain-mcp-adapters>=0.0.5",
    "python-dotenv>=1.0.0",
    "openai>=1.40.0",
]


def require_env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise OSError(f"Missing required environment variable: {name}")
    return value


def patch_mlflow_model_code_path_for_windows() -> None:
    import mlflow.langchain.model as mlflow_langchain_model

    def validate_and_get_model_code_path(model_code_path: str, temp_dir: str | None = None) -> str:
        path = Path(model_code_path)
        full_path = (ROOT / path).resolve() if not path.is_absolute() else path.resolve()
        if not full_path.exists():
            raise OSError(f"Model code path does not exist: {full_path}")
        return full_path.relative_to(ROOT).as_posix()

    mlflow_langchain_model._validate_and_get_model_code_path = validate_and_get_model_code_path
    mlflow_langchain_model._validate_and_prepare_lc_model_or_path.__globals__[
        "_validate_and_get_model_code_path"
    ] = validate_and_get_model_code_path


def log_and_register():
    os.chdir(ROOT)
    patch_mlflow_model_code_path_for_windows()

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
        model_info = mlflow.langchain.log_model(
            lc_model="deployment/agent_model.py",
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

    uc_name = f"{catalog}.{schema}.{model_name}"
    registered = mlflow.register_model(model_info.model_uri, uc_name)

    print(f"Registered model: {uc_name}")
    print(f"Registered version: {registered.version}")

    return uc_name, str(registered.version)


def create_or_update_endpoint(uc_name: str, version: str) -> str:
    host = require_env("DATABRICKS_HOST").rstrip("/")
    token = require_env("DATABRICKS_TOKEN")
    endpoint_name = os.environ.get(
        "SERVING_ENDPOINT_NAME",
        "wajdan-rasool-document-analyst",
    )
    secret_scope = os.environ.get("DATABRICKS_SECRET_SCOPE", "cs4603-deploy")
    served_entity_name = f"{endpoint_name}-v{version}".replace(".", "-")

    workspace = WorkspaceClient(host=host, token=token)

    environment_vars = {
        "DATABRICKS_HOST": f"{{{{secrets/{secret_scope}/DATABRICKS_HOST}}}}",
        "DATABRICKS_TOKEN": f"{{{{secrets/{secret_scope}/DATABRICKS_TOKEN}}}}",
        "DATABRICKS_MODEL": f"{{{{secrets/{secret_scope}/DATABRICKS_MODEL}}}}",
        "VECTOR_SEARCH_ENDPOINT": require_env("VECTOR_SEARCH_ENDPOINT"),
        "VECTOR_SEARCH_INDEX": require_env("VECTOR_SEARCH_INDEX"),
        "EMBEDDINGS_ENDPOINT": require_env("EMBEDDINGS_ENDPOINT"),
    }

    served_entity = ServedEntityInput(
        name=served_entity_name,
        entity_name=uc_name,
        entity_version=version,
        workload_size="Small",
        scale_to_zero_enabled=True,
        environment_vars=environment_vars,
    )

    traffic_config = TrafficConfig(
        routes=[
            Route(
                served_entity_name=served_entity_name,
                traffic_percentage=100,
            )
        ]
    )

    try:
        workspace.serving_endpoints.get(endpoint_name)
        waiter = workspace.serving_endpoints.update_config(
            name=endpoint_name,
            served_entities=[served_entity],
            traffic_config=traffic_config,
        )
        print(f"Updating endpoint: {endpoint_name}")
    except ResourceDoesNotExist:
        config = EndpointCoreConfigInput(
            name=endpoint_name,
            served_entities=[served_entity],
            traffic_config=traffic_config,
        )
        waiter = workspace.serving_endpoints.create(
            name=endpoint_name,
            config=config,
        )
        print(f"Creating endpoint: {endpoint_name}")

    endpoint = waiter.result()
    endpoint_url = endpoint.endpoint_url or f"{host}/serving-endpoints/{endpoint_name}"

    print(f"Endpoint ready: {endpoint_name}")
    print(f"Endpoint URL: {endpoint_url}")

    return endpoint_url


if __name__ == "__main__":
    name, ver = log_and_register()
    create_or_update_endpoint(name, ver)

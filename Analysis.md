# CS4603 PA4 — Document Analyst

> This `README.md` is a **graded deliverable**:
>
> - Document how to set up, run, and deploy your Document Analyst so a TA can reproduce your results.
> - **Answer every ANALYSIS QUESTION** from the assignment in the sections below.
> - Code that runs but is not explained will not receive full marks.
> - Replace every `TODO` before submitting.
> - Keep it self-contained: a reader should be able to follow this file top-to-bottom —
>   setup → ingest → run → deploy → results — without opening the assignment PDF.

## Setup

```bash
uv sync
cp .env.example .env   # then fill in your values
```

## Running locally

1. I first completed the Databricks setup for the corpus. I created the schema `workspace.pa4_wajdan`, created the volume `workspace.pa4_wajdan.pa4_corpus`, and uploaded `annual_report.pdf` to `/Volumes/workspace/pa4_wajdan/pa4_corpus/annual_report.pdf`.

2. I parsed and chunked the PDF in Databricks using `ai_parse_document` and `ai_prep_search`. The chunks were saved to the Delta table `workspace.pa4_wajdan.wajdan_rasool_analyst_chunks`. The table contains `chunk_id`, `chunk_to_retrieve`, `chunk_to_embed`, `source`, and `page`.

3. I enabled Change Data Feed on the chunk table. Then I created the Vector Search endpoint `wajdan-rasool-vs-endpoint` and the Delta Sync index `workspace.pa4_wajdan.wajdan_rasool_analyst_index`.

4. The Vector Search index uses `chunk_to_embed` as the embedding source column. The graph retrieves `chunk_to_retrieve` as returned context for answer generation. This matches the instructor clarification and keeps embedding text separate from answer text.

5. Locally, I ran the graph from `pa4.ipynb` using the project virtual environment. The local LangGraph app connects to Databricks using `DATABRICKS_HOST`, `DATABRICKS_TOKEN`, and `VECTOR_SEARCH_INDEX` from `.env`.

6. I tested three required query types in `pa4.ipynb`:
   - Retrieval-only: "What was Meridian's net income in 2023?"
   - Computation-only: "What is 15% of 2.4 billion?"
   - Combined retrieval and computation: "What was Meridian's net revenue in 2023, and what would it be after a 10% increase?"

7. The retrieval-only query returned Meridian's 2023 net income from the annual report. The computation-only query returned 360 million. The combined query retrieved 2023 net revenue as ¥16,910 billion and calculated the 10% increased value as ¥18,601 billion.

8. I also visualized the compiled graph in `pa4.ipynb`. The graph shows `_start_ -> planner -> supervisor`, then conditional routing to `rag_agent`, `mcp_tools`, or `synthesizer`, with specialist nodes returning to the supervisor.

> **Example of the level of detail expected** (replace with your own steps/values):
>
> 1. **Ingest the corpus** (run once, from a Databricks notebook):
>    ```python
>    from rag.ingest import ingest
>    ingest(spark, volume_path="/Volumes/main/default/pa4/annual_report.pdf")
>    ```
>    This parses the PDF, chunks it into `main.default.ali_analyst_chunks`, and syncs the
>    Vector Search index `main.default.ali_analyst_index`. Wait until the index is `READY`.
>
> 2. **Build and run the graph** in `pa4.ipynb`:
>    ```python
>    from agent.graph import build_graph
>    graph = build_graph()          # uses config.py + rag/store.py + the MCP server
>    result = graph.invoke({"messages": [{"role": "user",
>              "content": "What was the net revenue in 2023?"}]})
>    print(result["messages"][-1].content)
>    ```
>
> 3. **Test queries I ran** (retrieval-only, computation-only, combined):
>    | Query | Answer produced |
>    |-------|-----------------|
>    | "What was the net income in 2023?" | ¥1.11 trillion [source: annual_report.pdf, p.4] |
>    | "What is 15% of 2.4 billion?" | 360 million |
>    | "What was 2023 revenue, and its value after 10% growth?" | ¥16.91T → ¥18.60T (16.91 × 1.10) |

## Deployment



I logged the LangGraph agent with `mlflow.langchain.log_model()` using `deployment/agent_model.py` as the models-from-code entry point. The deployment script included `agent`, `rag`, `tools`, and `config.py` in `code_paths`, so the serving container could import all project modules. I registered the model in Unity Catalog as `workspace.pa4_wajdan.wajdan_rasool_document_analyst`, and the deployed model version is version `5`.

I served the model on the Databricks Model Serving endpoint `wajdan-rasool-document-analyst`. The endpoint URL is `https://dbc-08371640-08cb.cloud.databricks.com/serving-endpoints/wajdan-rasool-document-analyst`. The endpoint uses secret references for `DATABRICKS_HOST`, `DATABRICKS_TOKEN`, and `DATABRICKS_MODEL`, and it uses plaintext environment variables for `VECTOR_SEARCH_ENDPOINT`, `VECTOR_SEARCH_INDEX`, and `EMBEDDINGS_ENDPOINT`. These variables allow the deployed retriever to query the same Databricks Vector Search index used during local testing.

I verified the deployment with `databricks serving-endpoints get wajdan-rasool-document-analyst`. The endpoint showed `DEPLOYMENT_READY` and `READY`. I also tested the endpoint in `pa4.ipynb` using both curl and the OpenAI Python SDK.

## Design decisions

The agent uses a plan-and-execute LangGraph architecture. The planner decomposes the user question into small steps. This makes mixed financial questions easier to handle because retrieval and calculation can be separated.

The supervisor routes one step at a time. It sends document lookup steps to `rag_agent` and numerical steps to `mcp_tools`. When all steps are complete, it routes to the synthesizer.

The RAG agent uses the Databricks Vector Search index created in Task 0.3. I used the managed Databricks index instead of a local vector database. This keeps local testing and deployed execution on the same retrieval backend.

The index embeds `chunk_to_embed`, but the RAG context uses `chunk_to_retrieve`. This follows the instructor clarification. It also lets the embedding text be optimized for search while the retrieved text remains useful for the final answer.

The MCP tools are used for deterministic calculations. This avoids relying on the LLM for arithmetic. In my computation-only test, the tool computed `0.15 * 2.4e9 = 3.6e+08`, and the final answer correctly reported 360 million.

The graph loops back to the supervisor after each specialist node. Each node appends its output to `step_results`. This lets later steps use earlier results, as shown in the combined query where the revenue was retrieved first and then increased by 10%.

The synthesizer runs at the end. It combines the retrieved facts and calculation results into a final cited answer. It writes the answer to both `final_answer` and the `messages` channel, which is required for the later OpenAI-compatible serving interface.

---

## Analysis Questions

### Task 1.2 — Planner
1. My graph executes the plan sequentially using current_step_index. Each completed node appends its result to step_results, so later steps can see earlier outputs. This is why the combined query worked: the RAG step first found Meridian’s 2023 net revenue, then the MCP step used that value to calculate the 10% increase.
If the planner puts dependent steps in the wrong order, the later step may not have the number or fact it needs. A stronger version could validate dependencies before execution or trigger replanning when a step result is missing.

2. For this assignment, replanning after every step would usually hurt performance. The questions are short financial-analysis tasks, so a fixed 2 to 5 step plan is enough and avoids extra LLM calls.
Replanning could help only when retrieval fails or returns an unexpected result. For example, if the RAG agent returns “not found in documents,” the planner could rewrite the query with better keywords such as “FY2023 net revenue” or “Meridian annual report revenue.” 


### Task 1.3 — Supervisor
1. If the supervisor sends a document lookup to mcp_tools, the math tools cannot retrieve the annual report fact. If it sends a calculation to rag_agent, the answer may rely on retrieved text instead of deterministic arithmetic.
I would detect this by checking the result type. Retrieval steps should return cited facts, while calculation steps should return tool-computed numeric outputs. If the output is missing a citation, says “not found,” or has no tool result for a math step, the graph could retry the same step with the other route.

2. A single ReAct agent is more flexible because it can decide tools dynamically. The downside is that it is harder to audit, and it may mix retrieval and calculation in an uncontrolled way.
The supervisor pattern is better here because the workflow is predictable. My output shows separate retrieval, MCP calculation, and synthesis steps. That makes the graph easier to debug, easier to test, and safer for financial questions.

### Task 1.4 — RAG Agent
1. Retrieving for a single step usually improves retrieval quality. The search query is focused on one fact, such as “Meridian’s net revenue in 2023,” instead of mixing retrieval with a later calculation.
This matched my output. In the combined query, the graph first retrieved the 2023 net revenue, then separately calculated the 10% increase. The retrieval step was not distracted by the calculation part of the user question.

2. I would rewrite the retrieval query using the original user question and the current plan step. The rewritten query should include the company, metric, year, and unit when possible.
For example, instead of “find relevant financial data,” the query should become “Meridian Motor Corporation FY2023 net revenue annual report.” This gives Vector Search clearer semantic signals and makes the retrieved chunks more likely to contain the needed fact.

### Task 2.1 — Model Definition
1. `models-from-code` requires a self-contained file because Databricks serving loads the model inside a separate serving container. That container does not automatically have my laptop files, notebook variables, or local processes. If the model depends on external state that only exists on my laptop, the endpoint can fail after deployment even if it worked locally. For example, a local database or local MCP process would not be reachable from the Databricks serving container unless it is packaged with the model or exposed as a real service.

2. My model queries a managed Databricks Vector Search index at inference time instead of baking the corpus into the model artifact. This keeps the artifact smaller and allows the index to be updated without rebuilding the model image. The tradeoff is that inference now depends on an external Databricks service. If Vector Search is slow, unavailable, or misconfigured, retrieval can fail even if the model container itself is healthy. In this PA, that tradeoff is acceptable because both local and deployed runs use the same managed Vector Search index, so the retrieval behavior stays consistent across environments.

### Task 2.3 — Serving Endpoint
1. The serving endpoint is authenticated to load and serve the registered model, but my application code still needs credentials to call other Databricks services during inference. The RAG retriever uses `DATABRICKS_HOST` and `DATABRICKS_TOKEN` to query the managed Vector Search index. Without those environment variables, the model container could start, but the agent would fail when it tries to retrieve document chunks.
2. When a new model version is deployed to the same endpoint, Databricks updates the served entity configuration and moves traffic to the new version after it becomes ready. In my deployment, traffic was set to 100% for `wajdan-rasool-document-analyst-v5`. In-flight requests continue using the currently active served version while the update is happening. Once the new version is ready, Databricks routes new requests to the updated served entity, which avoids sending users to a half-loaded model version.

### Task 3.2 — Client
1.  Exponential backoff is better than fixed-interval retries because model serving endpoints can be temporarily overloaded, rate limited, or scaling from zero. Backoff gives the endpoint time to recover and reduces pressure on the service. A fixed retry interval can cause many clients to retry at the same time, which can make the overload worse.

2. Setting `max_retries` too high can make failures last much longer for users and can create retry storms when many clients are active. Each failed request may keep retrying while new requests are also arriving, which increases latency, load, and cost. In production, retries should have a small limit, clear timeouts, and monitoring.

3. I would choose `ask_streaming()` when the user experience benefits from seeing output as soon as it is available. For example, a financial analyst dashboard could start showing a long explanation or cited answer while the model is still finishing the response. I would use `ask()` for short answers or backend workflows where the application only needs the final complete string.


### Bonus A / B / C (if attempted)

### Bonus A
1. The deploy step should only run on `main` because `main` represents reviewed and accepted code. Feature branches are still experimental and may contain incomplete changes, failing tests, or debugging code. Deploying from feature branches could overwrite the live serving endpoint with unreviewed work. Restricting deployment to `main` makes the merge into `main` the explicit signal that the model is ready for production.

2. I would add an evaluation gate between the test job and the deploy job. The pipeline would run the new model against a held-out set of financial questions and compare its answer accuracy, citation quality, and calculation correctness against the currently deployed model. If the new model performs worse than the current version or falls below a required threshold, the workflow should fail before deployment. This prevents a technically valid model from replacing the live endpoint when its answer quality is worse.

### Bonus B
1. The agents.deploy() approach reduces deployment code by provisioning the serving endpoint and Review App through one SDK call. It also integrates the deployed agent with tracing and human-feedback workflows. The manual MLflow and serving-endpoint approach provides more direct control over endpoint configuration, served entities, traffic routing, and update behavior. However, it requires more deployment code and more manual troubleshooting.

2. I would connect Review App feedback to the corresponding MLflow traces and group negative ratings by failure type. The trace would show whether the problem came from planning, routing, retrieval, calculation, or synthesis. I would add failed examples to an evaluation dataset, improve the relevant prompt or component, and compare the new version against the deployed baseline. I would deploy only when answer accuracy, citation quality, and calculation correctness improve, then continue collecting feedback.


### Bonus B Evidence

## The Review App successfully answered retrieval, calculation, and combined retrieval-calculation queries using model version 15. The deployed agent displayed document sources and accepted feedback for its responses.

![Bonus B Review App queries](Screenshots/Bonus_B_Querying_1.png)
![Bonus B Review App queries](Screenshots/Bonus_B_Querying_2.png)
![Bonus B Review App queries](Screenshots/Bonus_B_Querying_3.png)
![Bonus B Review App queries](Screenshots/Bonus_B_Querying_4.png)
![Bonus B Review App queries](Screenshots/Bonus_B_Querying_5.png)




## MLflow recorded the deployed agent's traces. The traces show successful requests, retrieval and calculation operations, response latency, and saved user feedback.

![Bonus B MLflow traces](Screenshots/Bonus_B_Ml_flow_trace1.png)
![Bonus B MLflow traces](Screenshots/Bonus_B_Ml_flow_trace2.png)
![Bonus B MLflow traces](Screenshots/Bonus_B_Ml_flow_trace3.png)
![Bonus B MLflow traces](Screenshots/Bonus_B_ML_flow_trace4.png)

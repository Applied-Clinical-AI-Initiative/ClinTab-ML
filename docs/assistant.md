# The assistant and the MCP server

ClinTAB-ML has an optional AI assistant. You describe what you want to predict, and it proposes an analysis plan. You approve the plan on screen, and then the assistant runs it with ClinTAB-ML's own tools. The same tools are also available to outside assistants, such as Claude Code or Claude Desktop, through an MCP server.

The assistant can't do anything the rest of the app can't. Its job is to fill in a plan and press the buttons in the right order.

## How a session goes

1. Upload a dataset on the Data Upload tab, or load the demo data. You don't need to confirm it, because the plan sets the cohort, the split and the missing-data handling.
2. Open the Assistant tab and say what you want to predict and when the prediction would be made. For example: "Predict 30-day readmission after total hip or knee replacement, for use before surgery."
3. The assistant looks at a summary of the data, then screens the columns for any that give the outcome away. Then it proposes a plan.
4. The plan appears as a card. It shows:
   - the outcome
   - the cohort
   - each predictor, with when its value becomes known
   - the missing-data handling
   - the split and the models
   - a sample-size check

   Open questions appear as choices, with the assistant's recommendation already ticked.
5. Pick your answers and click **Approve and lock**. ClinTAB-ML applies your picks in code, checks the plan again and locks it with a fingerprint (a SHA-256 hash).
6. The assistant then runs the locked plan:
   - it trains the models and reports validation results
   - it checks how stable the results are across 10 to 20 random splits of the training and validation patients
   - it scores the models once on the held-out test patients
7. Every step is in the analysis log, marked with who did it (you or the assistant), so the Reports tab's methods paragraph covers it.

## The rules it can't get around

- **Summaries only.** The assistant sees column names, types, missing rates, summary statistics and model results. It never sees patient rows.
  - Category values seen in fewer than 5 patients aren't named.
  - Columns that look like free text or identifiers have no values listed.
  - Continuous columns are described by percentiles, not their minimum and maximum.
- **Fixed checks.** A plan is refused if:
  - a predictor is only known after the prediction time (for example, length of stay for a prediction made before surgery)
  - the outcome would be imputed
  - a column or model doesn't exist
  - there are too few outcome events

  It is flagged, but not refused, if the sample size is under the Riley minimum.

  Some checks also add a question of their own to the plan card, which you answer before approving. Each recommends the safe answer, so a plan approved without changing anything doesn't keep the problem:
  - The plan's title or question, or what you typed to the assistant, names a value of a column, such as 27130 in `cpt_code`, but the cohort still keeps patients with other values of that column. The recommended answer adds a cohort filter that keeps only the named values. Very short or common values (such as 1, 30, yes or no) and the outcome column are skipped, and so is a value you named to leave out ("excluding 27125", "other than 27446").
  - One predictor predicts the outcome almost perfectly on its own (an AUROC of 0.80 or more). Such a column is usually recorded after, or because of, the outcome. The recommended answer leaves it out.
  - The assistant's reason for a predictor sounds unsure of what the column means or when it is recorded, with words such as "assumed", "please confirm", "not sure" or "unclear". ClinTAB-ML can't check a timing it is told, so you decide. The recommended answer leaves the column out.
  - A predictor's name sounds like after-surgery or follow-up information (revision, follow-up, post-op, discharge, readmission, death, survival, length of stay) and that is later than the prediction time. The recommended answer leaves it out. Names that say they are about the past (prior, previous, history, baseline, pre-op) are skipped.

  Each predictor gets at most one of these questions. If the assistant already asks about the same thing, its question replaces the check's only when the assistant recommends the same safe answer.
- **Only a person approves.** Only the Approve button on the page can lock a plan. The run tools refuse any plan that isn't locked.
- **No changes after locking.** Your choices are applied by fixed code, not reinterpreted by the AI.
- **The test set opens once.** After first use it stays locked to those models, as everywhere else in the app.
- **Numbers come from the tools.** The assistant is told to report only numbers a tool returned. Every number on the result cards comes straight from ClinTAB-ML.

## The data dictionary

A data dictionary says, for each column, when its value is recorded, what kind of column it is, and which group it belongs to. With one, ClinTAB-ML knows each listed column's timing itself instead of taking the assistant's word for it.

```
column,phase,kind,group
age,baseline,predictor,Demographics
creatinine,pre_procedure,predictor,Pre-op labs
length_of_stay,discharge,predictor,Hospital stay
readmission_30d,follow_up,outcome,Outcomes
```

- **phase** is one of baseline, pre_procedure, intra_procedure, post_procedure, discharge and follow_up.
- **kind** is predictor (the default), cohort, outcome, identifier, admin, date or free_text. The last five can never be predictors.
- **group** is any name. A row with no group goes in Other.

The demo data comes with its own dictionary, attached when `demo_hip_knee_synthetic.csv` (the demo download) is uploaded. For other data, post the CSV (form field `file`) to `/api/dictionary` from the same browser session as the upload. There is no button for it on the page yet. A dictionary row for a column the data doesn't have is dropped with a warning.

What changes with a dictionary:

| | Without | With |
|---|---|---|
| Timing of a predictor | what the assistant says | the dictionary's phase, which overrides what the assistant says |
| Picking predictors | one by one | also by group, in `predictor_groups`; each group's predictors known by the prediction time are added, and later ones are left out with a warning |
| Outcome, identifier or date picked as a predictor | refused if it is the outcome or a date column | also refused when the dictionary marks it as outcome, identifier, admin, date or free text |
| A column not in the dictionary | timed by the assistant | a question on the plan card that recommends leaving it out |
| Unsure-reason and name checks | run | skipped for listed columns, since their timing is known |

The data overview shows the assistant the groups, when each one is recorded, and the columns that aren't in the dictionary. The check runs again with the dictionary when you approve.

## Turning it on

The assistant uses Claude, so it needs the `anthropic` package and an API key:

```bash
pip install -r requirements-agent.txt
export ANTHROPIC_API_KEY=sk-ant-...      # PowerShell: $env:ANTHROPIC_API_KEY = "sk-ant-..."
python app.py
```

Without a key the Assistant tab says so, and the rest of the app works as before.

Using the assistant sends your messages and the data summaries described above to Anthropic's API. Check that your data agreement allows sharing summary statistics with an outside service before you turn it on for real data.

| Setting | Default | Meaning |
|---|---|---|
| `CLINTAB_AGENT_MODEL` | `claude-haiku-5-5` | The model at start: a Claude model, `ollama:<model>`, or `scripted:ollama:<model>`. A model picked on the Assistant tab replaces it |
| `CLINTAB_AGENT_EFFORT` | `medium` | How much the model thinks: `low`, `medium`, `high`, `xhigh` or `max` |
| `CLINTAB_AGENT` | on | `off` hides the assistant |

### Picking the model

The **Model** menu at the top of the Assistant tab switches the assistant to another model without restarting the app. It lists:

- **Claude Haiku, Sonnet and Opus 5.5.** They send summaries to Anthropic and need the API key. Without a key they show as not available.
- **Every model Ollama has downloaded on this computer.** Each is listed in scripted mode, where the app runs fixed steps and the model only writes the plan and the replies (see `paper/agent_study/README.md`). A model Ollama says can call tools is also listed in tool mode, where it decides which tools to call.

The conversation carries on with the new model. Each tool call and plan records which model made it, and in which mode, so the analysis log shows who proposed what. The pick is saved in `runtime/agent_model.json` and used again at the next start. You can't switch while the assistant is working.

In scripted mode, before a plan runs, each message starts the steps from the data overview. Once a locked plan has run, follow-up questions about study quality, TRIPOD+AI gaps, or subgroups answer from local read-only checks instead of starting a new plan.

On Sonnet and Opus, if Claude declines a request, the API retries it on its recommended fallback model (`fallbacks: "default"`). Haiku has no fallback, so a declined request shows an error on the page.

### Running the assistant on this computer

Pick a local model in the Model menu, or set `CLINTAB_AGENT_MODEL=ollama:<model>`, to use a model running in [Ollama](https://ollama.com) instead of Claude, for example `ollama:qwen3:8b` or `ollama:gemma4:e4b`. Nothing leaves the computer and no API key is needed. In tool mode the model has to support tool calls; in scripted mode (`scripted:ollama:<model>`) any model works. Small models make more mistakes: the plan checks and your approval still apply, so a weak model shows up as rejected plans and refused calls, not as a quietly wrong analysis. `paper/agent_study/` compares models on the same tasks.

| Setting | Default | Meaning |
|---|---|---|
| `CLINTAB_OLLAMA_URL` | `http://127.0.0.1:11434` | Where Ollama listens |
| `CLINTAB_LOCAL_CTX` | `16384` | Context window in tokens; more needs more graphics memory |
| `CLINTAB_LOCAL_THINK` | `on` | Ask the model to think before answering, if it can |

## The MCP server (use your Claude, Gemini, or ChatGPT/Cursor subscription)

`clintab_mcp.py` offers the same summary-only tools over standard **MCP (stdio)** — so you can use **Claude Desktop**, **Gemini CLI / Antigravity**, **Cursor**, **VS Code**, or **Claude Code** on your existing subscription with no Anthropic API key:

- `list_datasets`
- `get_data_overview`
- `screen_columns`
- `propose_plan`
- `get_plan`
- `run_plan`
- `check_stability`
- `evaluate_on_test`
- `get_methods_text`
- `get_tripod_report`
- `audit_study_quality`
- `check_subgroups`

### Setup (one-click Connect on the Assistant tab)

1. Launch ClinTAB-ML (`./run.sh`, which installs `mcp>=2.3` automatically on Python 3.11+, or the Desktop App, which bundles `mcp`). If starting manually with `python app.py`, install it once with `pip install -r requirements-agent.txt`.
2. Open the **Assistant** tab and choose **Connect your AI app**. ClinTAB-ML detects installed apps (**Claude Desktop**, **Antigravity**, **Claude Code**, **Codex**, **Gemini CLI**, **Cursor**) and puts the rest under **+ Other AI apps**.
3. Click **Connect** next to your app. ClinTAB-ML saves a `.bak` backup of any existing config file (JSON or Codex's `config.toml`) and merges only the `"clintab"` entry (or click **Disconnect** to remove it cleanly). Raw JSON/TOML snippets and paths stay tucked under **Advanced / manual setup**.
4. Restart your AI app. Once connected, live activity appears on the **Assistant connection** bar, and the page adapts to an MCP workflow with copyable starter and follow-up prompts.

*(You can also run `python clintab_desktop.py --mcp` — or `ClinTAB-ML --mcp` in a packaged build — as the stdio MCP entrypoint.)*

### Keeping patient data private with MCP

- **Best choice for sensitive cohorts: Claude Desktop**, which has no local filesystem or terminal tools by default and can only call ClinTAB-ML's summary-only MCP tools.
- **If using an editor/CLI client (Gemini CLI, Antigravity, Cursor, VS Code, Claude Code):** open it in an empty folder separate from your raw CSVs and `CLINTAB_HOME` data folder so the AI only reads ClinTAB-ML's summary tools.

The web app must be running against the same `CLINTAB_HOME` folder: plans proposed over MCP appear automatically on the Assistant tab (using the live URL stored in `runtime/app_url.txt`, whether port `5000`, `8765`, or a custom `PORT`), where you review and click **Approve and lock**. This works even when the in-app assistant is off. After you approve, the external AI calls `get_plan` to confirm the lock, then `run_plan`.

## Where the code lives

| File | What it does |
|---|---|
| `clintab/workflow.py` | Confirm, train and test, shared by the web app, the assistant and the MCP server |
| `clintab/plan.py` | The plan format, the checks, decisions and locking |
| `clintab/dictionary.py` | Reading a data dictionary, and turning predictor groups into columns |
| `clintab/agent_tools.py` | The tools, which return summaries for the assistant and plots and tables for the page |
| `clintab/agent.py` | The tool-use loop, the model menu's choices, and the conversation saved in the session folder |
| `clintab/scripted.py` | Scripted mode: fixed steps, the model only writes |
| `agent_routes.py` | The Assistant tab's endpoints, including the model menu |
| `clintab_mcp.py` | The MCP server |

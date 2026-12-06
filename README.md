# Job Post Matcher Agent

A small AI agent, built from scratch in Python, that compares a CV with a folder of job posts and saves a ranked shortlist. The agent loop (think → act → observe) is written by hand. No LangChain, CrewAI, or other agent framework is used.

Built for the *Build Your Own AI Agent* assignment.

## What it does

Given a CV and a set of job posts, the agent:

1. Lists the available job posts
2. Reads the CV and every job post
3. Scores each job against the CV and ranks them
4. Shows the ranked shortlist and **asks a human for approval** before saving it to `shortlist.md`

## How the loop works

```mermaid
flowchart TD
    A[Task] --> B[LLM decides the next step]
    B -->|asks for a tool| C[My code runs the Python function]
    C -->|tool is save_shortlist| H{Human approves?}
    H -->|y| D[Result goes back to the LLM]
    H -->|n| D
    C -->|any other tool| D
    D --> B
    B -->|final answer| E[Done]
    B -.->|MAX_STEPS reached| F[Stop]
```

The LLM never runs code. It only chooses a tool and its arguments. My code executes the function and sends the result back, and this repeats until the task is finished or the step limit is hit.

## Tools

| Tool | Purpose | Changes anything? |
|------|---------|-------------------|
| `list_job_posts()` | Lists the `.txt` files in `job_posts/` | No |
| `read_job_post(filename)` | Returns the text of one job post | No |
| `read_cv()` | Returns the text of `cv.txt` | No |
| `save_shortlist(content)` | Writes the ranking to `shortlist.md` | **Yes, needs human approval** |

## Safety and control

- **Human approval:** `save_shortlist` is the only tool that writes a file. It prints the proposed shortlist and waits for `y`. Any other answer saves nothing and the agent is told it was rejected.
- **Step limit:** `MAX_STEPS = 15`, so the agent can never loop forever.
- **Step log:** every step prints the model's thought, the tool it chose, and a preview of the result.
- **Safe file access:** `read_job_post` only reads from the `job_posts/` folder, even if the model passes a path.
- **Error handling:** tool errors are returned to the model as data instead of crashing the loop. Rate-limit errors (429) are retried.
- **Privacy:** phone number and email are removed from the CV text before it is sent to the LLM.
- **No secrets in code:** the API key is read from `.env` (git-ignored) or Colab Secrets.

## Example run

```
--- STEP 1/15 ---
ACTION : read_cv({})
ACTION : list_job_posts({})
--- STEP 2/15 ---
ACTION : read_job_post({'filename': 'job1_ai_ml_engineer_blue_area.txt'})
ACTION : read_job_post({'filename': 'job2_ai_developer_mgc.txt'})
...
--- STEP 3/15 ---
ACTION : save_shortlist({'content': '# Ranked Shortlist ...'})
PROPOSED SHORTLIST (waiting for your approval):
Save this to shortlist.md? (y/n): y
RESULT : {'status': 'saved', 'path': 'shortlist.md'}
--- STEP 4/15 ---
AGENT FINISHED.
```

## Getting started

### Requirements
- Python 3.10+
- A free Gemini API key from [Google AI Studio](https://aistudio.google.com)

### Setup
```bash
git clone https://github.com/ghuzi/job-post-matcher-agent.git
cd job-post-matcher-agent
pip install -r requirements.txt
cp .env.example .env        # then put your key inside .env
```

### Add your data
```
cv.txt              your CV as plain text
job_posts/          one .txt file per job post (5-10 posts works well)
```

### Run
```bash
python agent.py
```

### Run in Google Colab
Open `Job_Matcher_Agent.ipynb`, add your key under **Secrets** as `GEMINI_API_KEY`, and run the cells in order.

## Project structure

```
.
├── agent.py                  # agent loop, tools, approval step
├── Job_Matcher_Agent.ipynb   # step-by-step Colab version
├── requirements.txt
├── .env.example              # template, never put a real key here
└── .gitignore
```

## Configuration

| Setting | Where | Default |
|---------|-------|---------|
| `MODEL` | `agent.py` | `gemini-3.5-flash-lite` |
| `MAX_STEPS` | `agent.py` | `15` |
| `GEMINI_API_KEY` | `.env` / Colab Secrets | none |

## Demo

Video: ADD_YOUR_VIDEO_LINK_HERE

## Lessons learned

- **Model deprecation:** the first model I used returned a `404` because it was no longer available to new keys. I read the error message, listed the models available to my key, and switched.
- **State overwritten:** re-running the CV upload cell silently replaced my redacted `cv.txt` with the original. I now re-run the redaction cell after every upload and verify it with a check.

## Limitations

- Fit scores are an LLM's judgment, not ground truth. Use the ranking as a guide, not a decision.
- The agent reads plain `.txt` files only.
- It uses one model and has no memory between runs.
- Scanned (image-only) PDFs need to be converted to text first.

## License

MIT

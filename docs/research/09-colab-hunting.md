# 09 — Hunting a TPU v6e-1 on Colab

What Google does with a request for a machine, measured from 1,822 logged requests of one paid account in
Europe (December 6 to 25, 2026), and how `scripts/hunt_apex.py` uses it.

`python scripts/colab_log_stats.py` counts the same things in your own log.

## The rules

| What | Evidence | Certainty |
| :--- | :--- | :--- |
| Google works on **6 TPU requests per half hour**, v5e-1 and v6e-1 together, and refuses the others within a second (HTTP 503). The first request starts the half hour; the next one follows directly. After more than ten quiet minutes the next request starts a new one. Refused requests do not count. | fits all 713 requests: 461 answers, and 252 that were not refused before the client gave up | high |
| A TPU request that is worked on takes up to **240 s** and then ends with HTTP 502. | 114 of 114 | high |
| Machines arrived **193, 217 and about 220 s** after the request. | 3 arrivals of a v6e-1 | few cases |
| A machine can arrive although the client has given up. Only the account's list of machines shows it. | a v6e-1 on December 24, a v5e-1 on December 20 | seen twice |
| While the account holds a TPU, every request for another one ends with HTTP 412. A GPU or a CPU machine does not block a TPU; three machines did. | 45 answers on 3 occasions | high for the TPU |
| A machine that nobody uses is gone after about **21 minutes**. | one v6e-1 | one case |
| The list of machines is sometimes empty although there is one. | twice | certain |
| GPU requests do not count against the TPU limit. They are turned down after 30 s, or at once when there were many. The limit for them changed between days: 114 in an hour passed on December 20, 15 to 37 per half hour on December 24. | 1,059 requests | rule unknown |

Units per hour, as billed: v6e-1 **7.1**, v5e-1 3.43, A100 9.59 (13.1 with 80 GB), L4 2.73.

## What to expect

2 of 116 requests that were held to their end brought a v6e-1. That is 1.7 %, and with so few arrivals the
true value can be anywhere between 0.2 and 6 %. At 12 requests an hour:

| Hunt of | Chance at 1.7 % |
| :--- | ---: |
| 2 hours | 34 % |
| 5 hours | 65 % |
| 10 hours | 88 % |
| 24 hours | 99 % |

No hour of the day stood out. Others report the same shortage: Colab users since October, and one project got
0 of 80 v6e machines in 20 zones of Google Cloud on October 8, 2026
([llm-d #2747](https://github.com/llm-d/llm-d/pull/2747)).

**Asking more often does not help.** 12 requests an hour are all that Google works on. What helps is to hold
every request to its end, to miss no arrival and to hunt for a long time.

## What the hunter does

- One TPU request every 301 s, held for at least 285 s, whatever the caller asked for. It remembers the last
  one in `colab_requests.json`, so a restart or a second hunter does not waste requests.
- A look at the account's machines every 15 s, also while a request is open. Whatever has arrived is attached
  at once.
- No request while another TPU is running. It says which one is in the way.
- GPU targets take turns, a minute apart, next to the TPU requests. When a GPU arrives first, the open TPU
  request may still finish; then the better machine stays. Only machines that this hunt was granted itself are
  given back, never one that may belong to an open notebook.
- A check of the chip that runs in a process of its own, because JAX keeps a TPU for as long as its process
  lives. If the check cannot run, the machine stays.
- A single failed login in the middle of a hunt is tried again; three in a row end it. A request that never left
  the computer does not use up a turn.
- It stops for good when Colab reports the account as blocked, which
  [happened to someone](https://github.com/googlecolab/colabtools/issues/6523) after a loop with 20 s pauses.

Everything runs in one thread, step by step. The requests go through `scripts/colab_bridge.py`, which runs
inside the official `colab` tool and uses its login. Where that does not work, the hunter falls back to the
`colab` commands.

## Use

```bash
# until a v6e-1 arrives, then start a job on it at once
trill hunt --targets v6e1 --on-lock-hook "cmd:python my_job.py {session}" -- --max-cycles 0 --hook-timeout 0

# offline, against a Colab that follows the rules above
python scripts/hunt_apex.py --targets v6e1,a100 --simulate --sim-scenario measured --max-cycles 0
```

Prepare the job before the hunt. An unused machine disappears, and until then it costs 7.1 units an hour.

Put a v5e-1 on the list only if it will do: it takes one of six TPU requests, and once it runs, no v6e-1 comes.

## Other ways to a v6e

| Way | Price | What it takes |
| :--- | :--- | :--- |
| Colab | 7.1 units an hour | this hunter |
| Google Cloud, flex-start request | $1.35 or $1.62 an hour; Google's own pages disagree | a Cloud project with billing. The request waits in a queue by itself and the machine ends by itself. Google's page names the v6e zones, but not whether a single chip is accepted. |
| [TPU Research Cloud](https://sites.research.google/trc/about/) | free, storage extra | an application and a public result. Answers take days to weeks. |
| Kaggle | free, 20 hours a week | v5e-8, not v6e |

## Mistakes this replaced

- The desktop app and `hunt_tpu_v6e1.py` gave up after 180 s. Every arrival took longer.
- Retries after 10, 20 and 40 s used up the half hour within minutes. 331 of 741 requests were refused unseen.
- The v6e-1 of December 24 was in the account for 21 minutes while the hunter kept asking and got HTTP 412.
- A GPU win cancelled the open TPU request, and the clean-up then stopped any new machine it did not know.
- From this project's own `.venv`, `trill hunt` could not work at all: `PYTHONHOME` crashed the `colab` tool.
- With Python 3.14, which the desktop app starts, `hunt_apex.py` crashed at once because of a `%` in a help text.
  So every race and every GPU hunt from the app failed after two seconds.

## Open questions

- What the limit for GPU requests is.
- Whether a request can bring a machine after its HTTP 502. None of 114 did.
- Whether Colab's new public API waits longer than 240 s. It needs a Google Cloud project for its quota.

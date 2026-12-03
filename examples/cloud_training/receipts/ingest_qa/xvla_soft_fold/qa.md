# W-SHARD Data Hygiene QA Report

- **Schema:** `wshard.qa.v1`
- **Total Episodes:** 500
- **Passed:** 0 | **Warned:** 95 | **Failed (Quarantined):** 405
- **Elapsed:** 222.631 s

## Per-Check Breakdown

| Check | PASS | WARN | FAIL |
|---|---:|---:|---:|
| `integrity` | 500 | 0 | 0 |
| `nan_inf` | 500 | 0 | 0 |
| `frozen_frames` | 500 | 0 | 0 |
| `velocity_spikes` | 27 | 105 | 368 |
| `timestamps` | 1 | 370 | 129 |
| `duplicates` | 500 | 0 | 0 |

## Anomalies & Quarantined Episodes

| Status | Episode ID | Path | Triggered Checks |
|---|---|---|---|
| **FAIL** | `xvla_soft_fold_ep_000000` | `/home/omen/wshard-cloud/work/xvla_soft_fold/xvla_soft_fold.wpack::xvla_soft_fold_ep_000000` | `velocity_spikes`, `timestamps` |
| **FAIL** | `xvla_soft_fold_ep_000003` | `/home/omen/wshard-cloud/work/xvla_soft_fold/xvla_soft_fold.wpack::xvla_soft_fold_ep_000003` | `velocity_spikes`, `timestamps` |
| **FAIL** | `xvla_soft_fold_ep_000004` | `/home/omen/wshard-cloud/work/xvla_soft_fold/xvla_soft_fold.wpack::xvla_soft_fold_ep_000004` | `velocity_spikes`, `timestamps` |
| **FAIL** | `xvla_soft_fold_ep_000005` | `/home/omen/wshard-cloud/work/xvla_soft_fold/xvla_soft_fold.wpack::xvla_soft_fold_ep_000005` | `velocity_spikes`, `timestamps` |
| **FAIL** | `xvla_soft_fold_ep_000007` | `/home/omen/wshard-cloud/work/xvla_soft_fold/xvla_soft_fold.wpack::xvla_soft_fold_ep_000007` | `velocity_spikes`, `timestamps` |
| **FAIL** | `xvla_soft_fold_ep_000009` | `/home/omen/wshard-cloud/work/xvla_soft_fold/xvla_soft_fold.wpack::xvla_soft_fold_ep_000009` | `velocity_spikes`, `timestamps` |
| **FAIL** | `xvla_soft_fold_ep_000011` | `/home/omen/wshard-cloud/work/xvla_soft_fold/xvla_soft_fold.wpack::xvla_soft_fold_ep_000011` | `velocity_spikes`, `timestamps` |
| **FAIL** | `xvla_soft_fold_ep_000012` | `/home/omen/wshard-cloud/work/xvla_soft_fold/xvla_soft_fold.wpack::xvla_soft_fold_ep_000012` | `velocity_spikes`, `timestamps` |
| **FAIL** | `xvla_soft_fold_ep_000013` | `/home/omen/wshard-cloud/work/xvla_soft_fold/xvla_soft_fold.wpack::xvla_soft_fold_ep_000013` | `velocity_spikes`, `timestamps` |
| **FAIL** | `xvla_soft_fold_ep_000014` | `/home/omen/wshard-cloud/work/xvla_soft_fold/xvla_soft_fold.wpack::xvla_soft_fold_ep_000014` | `velocity_spikes`, `timestamps` |
| **FAIL** | `xvla_soft_fold_ep_000015` | `/home/omen/wshard-cloud/work/xvla_soft_fold/xvla_soft_fold.wpack::xvla_soft_fold_ep_000015` | `velocity_spikes`, `timestamps` |
| **FAIL** | `xvla_soft_fold_ep_000018` | `/home/omen/wshard-cloud/work/xvla_soft_fold/xvla_soft_fold.wpack::xvla_soft_fold_ep_000018` | `velocity_spikes`, `timestamps` |
| **FAIL** | `xvla_soft_fold_ep_000019` | `/home/omen/wshard-cloud/work/xvla_soft_fold/xvla_soft_fold.wpack::xvla_soft_fold_ep_000019` | `velocity_spikes`, `timestamps` |
| **FAIL** | `xvla_soft_fold_ep_000020` | `/home/omen/wshard-cloud/work/xvla_soft_fold/xvla_soft_fold.wpack::xvla_soft_fold_ep_000020` | `velocity_spikes`, `timestamps` |
| **FAIL** | `xvla_soft_fold_ep_000021` | `/home/omen/wshard-cloud/work/xvla_soft_fold/xvla_soft_fold.wpack::xvla_soft_fold_ep_000021` | `velocity_spikes`, `timestamps` |
| **FAIL** | `xvla_soft_fold_ep_000022` | `/home/omen/wshard-cloud/work/xvla_soft_fold/xvla_soft_fold.wpack::xvla_soft_fold_ep_000022` | `velocity_spikes`, `timestamps` |
| **FAIL** | `xvla_soft_fold_ep_000023` | `/home/omen/wshard-cloud/work/xvla_soft_fold/xvla_soft_fold.wpack::xvla_soft_fold_ep_000023` | `velocity_spikes`, `timestamps` |
| **FAIL** | `xvla_soft_fold_ep_000024` | `/home/omen/wshard-cloud/work/xvla_soft_fold/xvla_soft_fold.wpack::xvla_soft_fold_ep_000024` | `velocity_spikes`, `timestamps` |
| **FAIL** | `xvla_soft_fold_ep_000025` | `/home/omen/wshard-cloud/work/xvla_soft_fold/xvla_soft_fold.wpack::xvla_soft_fold_ep_000025` | `velocity_spikes`, `timestamps` |
| **FAIL** | `xvla_soft_fold_ep_000027` | `/home/omen/wshard-cloud/work/xvla_soft_fold/xvla_soft_fold.wpack::xvla_soft_fold_ep_000027` | `timestamps`, `velocity_spikes` |
| **FAIL** | `xvla_soft_fold_ep_000028` | `/home/omen/wshard-cloud/work/xvla_soft_fold/xvla_soft_fold.wpack::xvla_soft_fold_ep_000028` | `velocity_spikes`, `timestamps` |
| **FAIL** | `xvla_soft_fold_ep_000029` | `/home/omen/wshard-cloud/work/xvla_soft_fold/xvla_soft_fold.wpack::xvla_soft_fold_ep_000029` | `velocity_spikes`, `timestamps` |
| **FAIL** | `xvla_soft_fold_ep_000030` | `/home/omen/wshard-cloud/work/xvla_soft_fold/xvla_soft_fold.wpack::xvla_soft_fold_ep_000030` | `velocity_spikes`, `timestamps` |
| **FAIL** | `xvla_soft_fold_ep_000031` | `/home/omen/wshard-cloud/work/xvla_soft_fold/xvla_soft_fold.wpack::xvla_soft_fold_ep_000031` | `velocity_spikes`, `timestamps` |
| **FAIL** | `xvla_soft_fold_ep_000032` | `/home/omen/wshard-cloud/work/xvla_soft_fold/xvla_soft_fold.wpack::xvla_soft_fold_ep_000032` | `timestamps`, `velocity_spikes` |
| **FAIL** | `xvla_soft_fold_ep_000033` | `/home/omen/wshard-cloud/work/xvla_soft_fold/xvla_soft_fold.wpack::xvla_soft_fold_ep_000033` | `velocity_spikes`, `timestamps` |
| **FAIL** | `xvla_soft_fold_ep_000035` | `/home/omen/wshard-cloud/work/xvla_soft_fold/xvla_soft_fold.wpack::xvla_soft_fold_ep_000035` | `velocity_spikes`, `timestamps` |
| **FAIL** | `xvla_soft_fold_ep_000036` | `/home/omen/wshard-cloud/work/xvla_soft_fold/xvla_soft_fold.wpack::xvla_soft_fold_ep_000036` | `timestamps` |
| **FAIL** | `xvla_soft_fold_ep_000037` | `/home/omen/wshard-cloud/work/xvla_soft_fold/xvla_soft_fold.wpack::xvla_soft_fold_ep_000037` | `velocity_spikes`, `timestamps` |
| **FAIL** | `xvla_soft_fold_ep_000038` | `/home/omen/wshard-cloud/work/xvla_soft_fold/xvla_soft_fold.wpack::xvla_soft_fold_ep_000038` | `velocity_spikes`, `timestamps` |
| **FAIL** | `xvla_soft_fold_ep_000039` | `/home/omen/wshard-cloud/work/xvla_soft_fold/xvla_soft_fold.wpack::xvla_soft_fold_ep_000039` | `velocity_spikes`, `timestamps` |
| **FAIL** | `xvla_soft_fold_ep_000041` | `/home/omen/wshard-cloud/work/xvla_soft_fold/xvla_soft_fold.wpack::xvla_soft_fold_ep_000041` | `velocity_spikes`, `timestamps` |
| **FAIL** | `xvla_soft_fold_ep_000042` | `/home/omen/wshard-cloud/work/xvla_soft_fold/xvla_soft_fold.wpack::xvla_soft_fold_ep_000042` | `velocity_spikes`, `timestamps` |
| **FAIL** | `xvla_soft_fold_ep_000043` | `/home/omen/wshard-cloud/work/xvla_soft_fold/xvla_soft_fold.wpack::xvla_soft_fold_ep_000043` | `velocity_spikes`, `timestamps` |
| **FAIL** | `xvla_soft_fold_ep_000044` | `/home/omen/wshard-cloud/work/xvla_soft_fold/xvla_soft_fold.wpack::xvla_soft_fold_ep_000044` | `velocity_spikes`, `timestamps` |
| **FAIL** | `xvla_soft_fold_ep_000046` | `/home/omen/wshard-cloud/work/xvla_soft_fold/xvla_soft_fold.wpack::xvla_soft_fold_ep_000046` | `velocity_spikes`, `timestamps` |
| **FAIL** | `xvla_soft_fold_ep_000047` | `/home/omen/wshard-cloud/work/xvla_soft_fold/xvla_soft_fold.wpack::xvla_soft_fold_ep_000047` | `velocity_spikes`, `timestamps` |
| **FAIL** | `xvla_soft_fold_ep_000048` | `/home/omen/wshard-cloud/work/xvla_soft_fold/xvla_soft_fold.wpack::xvla_soft_fold_ep_000048` | `velocity_spikes`, `timestamps` |
| **FAIL** | `xvla_soft_fold_ep_000049` | `/home/omen/wshard-cloud/work/xvla_soft_fold/xvla_soft_fold.wpack::xvla_soft_fold_ep_000049` | `velocity_spikes`, `timestamps` |
| **FAIL** | `xvla_soft_fold_ep_000051` | `/home/omen/wshard-cloud/work/xvla_soft_fold/xvla_soft_fold.wpack::xvla_soft_fold_ep_000051` | `velocity_spikes`, `timestamps` |
| **FAIL** | `xvla_soft_fold_ep_000052` | `/home/omen/wshard-cloud/work/xvla_soft_fold/xvla_soft_fold.wpack::xvla_soft_fold_ep_000052` | `velocity_spikes`, `timestamps` |
| **FAIL** | `xvla_soft_fold_ep_000053` | `/home/omen/wshard-cloud/work/xvla_soft_fold/xvla_soft_fold.wpack::xvla_soft_fold_ep_000053` | `velocity_spikes`, `timestamps` |
| **FAIL** | `xvla_soft_fold_ep_000054` | `/home/omen/wshard-cloud/work/xvla_soft_fold/xvla_soft_fold.wpack::xvla_soft_fold_ep_000054` | `velocity_spikes`, `timestamps` |
| **FAIL** | `xvla_soft_fold_ep_000056` | `/home/omen/wshard-cloud/work/xvla_soft_fold/xvla_soft_fold.wpack::xvla_soft_fold_ep_000056` | `velocity_spikes`, `timestamps` |
| **FAIL** | `xvla_soft_fold_ep_000057` | `/home/omen/wshard-cloud/work/xvla_soft_fold/xvla_soft_fold.wpack::xvla_soft_fold_ep_000057` | `velocity_spikes`, `timestamps` |
| **FAIL** | `xvla_soft_fold_ep_000058` | `/home/omen/wshard-cloud/work/xvla_soft_fold/xvla_soft_fold.wpack::xvla_soft_fold_ep_000058` | `velocity_spikes`, `timestamps` |
| **FAIL** | `xvla_soft_fold_ep_000059` | `/home/omen/wshard-cloud/work/xvla_soft_fold/xvla_soft_fold.wpack::xvla_soft_fold_ep_000059` | `velocity_spikes`, `timestamps` |
| **FAIL** | `xvla_soft_fold_ep_000061` | `/home/omen/wshard-cloud/work/xvla_soft_fold/xvla_soft_fold.wpack::xvla_soft_fold_ep_000061` | `velocity_spikes`, `timestamps` |
| **FAIL** | `xvla_soft_fold_ep_000062` | `/home/omen/wshard-cloud/work/xvla_soft_fold/xvla_soft_fold.wpack::xvla_soft_fold_ep_000062` | `velocity_spikes`, `timestamps` |
| **FAIL** | `xvla_soft_fold_ep_000063` | `/home/omen/wshard-cloud/work/xvla_soft_fold/xvla_soft_fold.wpack::xvla_soft_fold_ep_000063` | `velocity_spikes`, `timestamps` |
| ... | ... | *(450 additional episodes omitted)* | ... |

## SUMMARY

- **Verdict:** **FAIL** — scanned **500** episode(s) in **222.631 s**: **0** PASS, **95** WARN, **405** FAIL (**405** quarantined).
- **Duplicates:** **0** exact identity group(s), **0** near-duplicate pair(s).

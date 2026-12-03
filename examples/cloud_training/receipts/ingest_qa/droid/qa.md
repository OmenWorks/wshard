# W-SHARD Data Hygiene QA Report

- **Schema:** `wshard.qa.v1`
- **Total Episodes:** 3000
- **Passed:** 2168 | **Warned:** 153 | **Failed (Quarantined):** 679
- **Elapsed:** 176.750 s

## Per-Check Breakdown

| Check | PASS | WARN | FAIL |
|---|---:|---:|---:|
| `integrity` | 3000 | 0 | 0 |
| `nan_inf` | 3000 | 0 | 0 |
| `frozen_frames` | 2993 | 6 | 1 |
| `velocity_spikes` | 2170 | 151 | 679 |
| `timestamps` | 3000 | 0 | 0 |
| `duplicates` | 3000 | 0 | 0 |

## Anomalies & Quarantined Episodes

| Status | Episode ID | Path | Triggered Checks |
|---|---|---|---|
| **FAIL** | `droid_ep_000001` | `/home/omen/wshard-cloud/work/droid/droid.wpack::droid_ep_000001` | `velocity_spikes` |
| **FAIL** | `droid_ep_000003` | `/home/omen/wshard-cloud/work/droid/droid.wpack::droid_ep_000003` | `velocity_spikes` |
| **FAIL** | `droid_ep_000007` | `/home/omen/wshard-cloud/work/droid/droid.wpack::droid_ep_000007` | `velocity_spikes` |
| **FAIL** | `droid_ep_000013` | `/home/omen/wshard-cloud/work/droid/droid.wpack::droid_ep_000013` | `velocity_spikes` |
| **FAIL** | `droid_ep_000020` | `/home/omen/wshard-cloud/work/droid/droid.wpack::droid_ep_000020` | `velocity_spikes` |
| **FAIL** | `droid_ep_000021` | `/home/omen/wshard-cloud/work/droid/droid.wpack::droid_ep_000021` | `velocity_spikes` |
| **FAIL** | `droid_ep_000023` | `/home/omen/wshard-cloud/work/droid/droid.wpack::droid_ep_000023` | `velocity_spikes` |
| **FAIL** | `droid_ep_000026` | `/home/omen/wshard-cloud/work/droid/droid.wpack::droid_ep_000026` | `velocity_spikes` |
| **FAIL** | `droid_ep_000029` | `/home/omen/wshard-cloud/work/droid/droid.wpack::droid_ep_000029` | `velocity_spikes` |
| **FAIL** | `droid_ep_000031` | `/home/omen/wshard-cloud/work/droid/droid.wpack::droid_ep_000031` | `velocity_spikes` |
| **FAIL** | `droid_ep_000033` | `/home/omen/wshard-cloud/work/droid/droid.wpack::droid_ep_000033` | `velocity_spikes` |
| **FAIL** | `droid_ep_000046` | `/home/omen/wshard-cloud/work/droid/droid.wpack::droid_ep_000046` | `velocity_spikes` |
| **FAIL** | `droid_ep_000047` | `/home/omen/wshard-cloud/work/droid/droid.wpack::droid_ep_000047` | `velocity_spikes` |
| **FAIL** | `droid_ep_000049` | `/home/omen/wshard-cloud/work/droid/droid.wpack::droid_ep_000049` | `velocity_spikes` |
| **FAIL** | `droid_ep_000050` | `/home/omen/wshard-cloud/work/droid/droid.wpack::droid_ep_000050` | `velocity_spikes` |
| **FAIL** | `droid_ep_000052` | `/home/omen/wshard-cloud/work/droid/droid.wpack::droid_ep_000052` | `velocity_spikes` |
| **FAIL** | `droid_ep_000062` | `/home/omen/wshard-cloud/work/droid/droid.wpack::droid_ep_000062` | `velocity_spikes` |
| **FAIL** | `droid_ep_000065` | `/home/omen/wshard-cloud/work/droid/droid.wpack::droid_ep_000065` | `velocity_spikes` |
| **FAIL** | `droid_ep_000074` | `/home/omen/wshard-cloud/work/droid/droid.wpack::droid_ep_000074` | `velocity_spikes` |
| **FAIL** | `droid_ep_000080` | `/home/omen/wshard-cloud/work/droid/droid.wpack::droid_ep_000080` | `velocity_spikes` |
| **FAIL** | `droid_ep_000084` | `/home/omen/wshard-cloud/work/droid/droid.wpack::droid_ep_000084` | `velocity_spikes` |
| **FAIL** | `droid_ep_000085` | `/home/omen/wshard-cloud/work/droid/droid.wpack::droid_ep_000085` | `velocity_spikes` |
| **FAIL** | `droid_ep_000086` | `/home/omen/wshard-cloud/work/droid/droid.wpack::droid_ep_000086` | `velocity_spikes` |
| **FAIL** | `droid_ep_000092` | `/home/omen/wshard-cloud/work/droid/droid.wpack::droid_ep_000092` | `velocity_spikes` |
| **FAIL** | `droid_ep_000093` | `/home/omen/wshard-cloud/work/droid/droid.wpack::droid_ep_000093` | `velocity_spikes` |
| **FAIL** | `droid_ep_000094` | `/home/omen/wshard-cloud/work/droid/droid.wpack::droid_ep_000094` | `velocity_spikes` |
| **FAIL** | `droid_ep_000100` | `/home/omen/wshard-cloud/work/droid/droid.wpack::droid_ep_000100` | `velocity_spikes` |
| **FAIL** | `droid_ep_000103` | `/home/omen/wshard-cloud/work/droid/droid.wpack::droid_ep_000103` | `velocity_spikes` |
| **FAIL** | `droid_ep_000105` | `/home/omen/wshard-cloud/work/droid/droid.wpack::droid_ep_000105` | `velocity_spikes` |
| **FAIL** | `droid_ep_000106` | `/home/omen/wshard-cloud/work/droid/droid.wpack::droid_ep_000106` | `velocity_spikes` |
| **FAIL** | `droid_ep_000111` | `/home/omen/wshard-cloud/work/droid/droid.wpack::droid_ep_000111` | `velocity_spikes` |
| **FAIL** | `droid_ep_000116` | `/home/omen/wshard-cloud/work/droid/droid.wpack::droid_ep_000116` | `velocity_spikes` |
| **FAIL** | `droid_ep_000119` | `/home/omen/wshard-cloud/work/droid/droid.wpack::droid_ep_000119` | `velocity_spikes` |
| **FAIL** | `droid_ep_000122` | `/home/omen/wshard-cloud/work/droid/droid.wpack::droid_ep_000122` | `velocity_spikes` |
| **FAIL** | `droid_ep_000129` | `/home/omen/wshard-cloud/work/droid/droid.wpack::droid_ep_000129` | `velocity_spikes` |
| **FAIL** | `droid_ep_000131` | `/home/omen/wshard-cloud/work/droid/droid.wpack::droid_ep_000131` | `velocity_spikes` |
| **FAIL** | `droid_ep_000139` | `/home/omen/wshard-cloud/work/droid/droid.wpack::droid_ep_000139` | `velocity_spikes` |
| **FAIL** | `droid_ep_000154` | `/home/omen/wshard-cloud/work/droid/droid.wpack::droid_ep_000154` | `velocity_spikes`, `frozen_frames` |
| **FAIL** | `droid_ep_000156` | `/home/omen/wshard-cloud/work/droid/droid.wpack::droid_ep_000156` | `velocity_spikes` |
| **FAIL** | `droid_ep_000158` | `/home/omen/wshard-cloud/work/droid/droid.wpack::droid_ep_000158` | `velocity_spikes` |
| **FAIL** | `droid_ep_000160` | `/home/omen/wshard-cloud/work/droid/droid.wpack::droid_ep_000160` | `velocity_spikes` |
| **FAIL** | `droid_ep_000161` | `/home/omen/wshard-cloud/work/droid/droid.wpack::droid_ep_000161` | `velocity_spikes` |
| **FAIL** | `droid_ep_000162` | `/home/omen/wshard-cloud/work/droid/droid.wpack::droid_ep_000162` | `velocity_spikes` |
| **FAIL** | `droid_ep_000166` | `/home/omen/wshard-cloud/work/droid/droid.wpack::droid_ep_000166` | `velocity_spikes` |
| **FAIL** | `droid_ep_000171` | `/home/omen/wshard-cloud/work/droid/droid.wpack::droid_ep_000171` | `velocity_spikes` |
| **FAIL** | `droid_ep_000176` | `/home/omen/wshard-cloud/work/droid/droid.wpack::droid_ep_000176` | `velocity_spikes` |
| **FAIL** | `droid_ep_000179` | `/home/omen/wshard-cloud/work/droid/droid.wpack::droid_ep_000179` | `velocity_spikes` |
| **FAIL** | `droid_ep_000180` | `/home/omen/wshard-cloud/work/droid/droid.wpack::droid_ep_000180` | `velocity_spikes` |
| **FAIL** | `droid_ep_000196` | `/home/omen/wshard-cloud/work/droid/droid.wpack::droid_ep_000196` | `velocity_spikes` |
| **FAIL** | `droid_ep_000201` | `/home/omen/wshard-cloud/work/droid/droid.wpack::droid_ep_000201` | `velocity_spikes` |
| ... | ... | *(782 additional episodes omitted)* | ... |

## SUMMARY

- **Verdict:** **FAIL** — scanned **3000** episode(s) in **176.750 s**: **2168** PASS, **153** WARN, **679** FAIL (**679** quarantined).
- **Duplicates:** **0** exact identity group(s), **0** near-duplicate pair(s).

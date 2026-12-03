# W-SHARD Data Hygiene QA Report

- **Schema:** `wshard.qa.v1`
- **Total Episodes:** 2251
- **Passed:** 2089 | **Warned:** 68 | **Failed (Quarantined):** 94
- **Elapsed:** 34.277 s

## Per-Check Breakdown

| Check | PASS | WARN | FAIL |
|---|---:|---:|---:|
| `integrity` | 2251 | 0 | 0 |
| `nan_inf` | 2251 | 0 | 0 |
| `frozen_frames` | 2091 | 68 | 92 |
| `velocity_spikes` | 2251 | 0 | 0 |
| `timestamps` | 2249 | 0 | 2 |
| `duplicates` | 2251 | 0 | 0 |

## Anomalies & Quarantined Episodes

| Status | Episode ID | Path | Triggered Checks |
|---|---|---|---|
| **FAIL** | `tiktok_6762196845969034501` | `/home/omen/wshard-cloud/work/tiktok/tiktok.wpack::tiktok_6762196845969034501` | `frozen_frames` |
| **FAIL** | `tiktok_6814155846973476101` | `/home/omen/wshard-cloud/work/tiktok/tiktok.wpack::tiktok_6814155846973476101` | `frozen_frames` |
| **FAIL** | `tiktok_6826009997885885701` | `/home/omen/wshard-cloud/work/tiktok/tiktok.wpack::tiktok_6826009997885885701` | `frozen_frames` |
| **FAIL** | `tiktok_6830179620470410502` | `/home/omen/wshard-cloud/work/tiktok/tiktok.wpack::tiktok_6830179620470410502` | `frozen_frames` |
| **FAIL** | `tiktok_6858425932617764101` | `/home/omen/wshard-cloud/work/tiktok/tiktok.wpack::tiktok_6858425932617764101` | `frozen_frames` |
| **FAIL** | `tiktok_6897311612475018501` | `/home/omen/wshard-cloud/work/tiktok/tiktok.wpack::tiktok_6897311612475018501` | `frozen_frames` |
| **FAIL** | `tiktok_6899459329674579202` | `/home/omen/wshard-cloud/work/tiktok/tiktok.wpack::tiktok_6899459329674579202` | `frozen_frames` |
| **FAIL** | `tiktok_6903219293220080901` | `/home/omen/wshard-cloud/work/tiktok/tiktok.wpack::tiktok_6903219293220080901` | `frozen_frames` |
| **FAIL** | `tiktok_6908802876638858501` | `/home/omen/wshard-cloud/work/tiktok/tiktok.wpack::tiktok_6908802876638858501` | `frozen_frames` |
| **FAIL** | `tiktok_6913639634186685701` | `/home/omen/wshard-cloud/work/tiktok/tiktok.wpack::tiktok_6913639634186685701` | `frozen_frames` |
| **FAIL** | `tiktok_6916243518214180101` | `/home/omen/wshard-cloud/work/tiktok/tiktok.wpack::tiktok_6916243518214180101` | `frozen_frames` |
| **FAIL** | `tiktok_6925878978251197701` | `/home/omen/wshard-cloud/work/tiktok/tiktok.wpack::tiktok_6925878978251197701` | `frozen_frames` |
| **FAIL** | `tiktok_6927302085151165701` | `/home/omen/wshard-cloud/work/tiktok/tiktok.wpack::tiktok_6927302085151165701` | `frozen_frames` |
| **FAIL** | `tiktok_6954137025842826502` | `/home/omen/wshard-cloud/work/tiktok/tiktok.wpack::tiktok_6954137025842826502` | `frozen_frames` |
| **FAIL** | `tiktok_6959128371804605701` | `/home/omen/wshard-cloud/work/tiktok/tiktok.wpack::tiktok_6959128371804605701` | `frozen_frames` |
| **FAIL** | `tiktok_6967410075090570502` | `/home/omen/wshard-cloud/work/tiktok/tiktok.wpack::tiktok_6967410075090570502` | `frozen_frames` |
| **FAIL** | `tiktok_6967431428657188101` | `/home/omen/wshard-cloud/work/tiktok/tiktok.wpack::tiktok_6967431428657188101` | `frozen_frames` |
| **FAIL** | `tiktok_6970557787520650502` | `/home/omen/wshard-cloud/work/tiktok/tiktok.wpack::tiktok_6970557787520650502` | `frozen_frames` |
| **FAIL** | `tiktok_6971810709415972102` | `/home/omen/wshard-cloud/work/tiktok/tiktok.wpack::tiktok_6971810709415972102` | `frozen_frames` |
| **FAIL** | `tiktok_6972183861610532101` | `/home/omen/wshard-cloud/work/tiktok/tiktok.wpack::tiktok_6972183861610532101` | `frozen_frames` |
| **FAIL** | `tiktok_6979633046039383301` | `/home/omen/wshard-cloud/work/tiktok/tiktok.wpack::tiktok_6979633046039383301` | `frozen_frames` |
| **FAIL** | `tiktok_6979931043893693701` | `/home/omen/wshard-cloud/work/tiktok/tiktok.wpack::tiktok_6979931043893693701` | `frozen_frames` |
| **FAIL** | `tiktok_6980256948444810501` | `/home/omen/wshard-cloud/work/tiktok/tiktok.wpack::tiktok_6980256948444810501` | `frozen_frames` |
| **FAIL** | `tiktok_6994110171958103302` | `/home/omen/wshard-cloud/work/tiktok/tiktok.wpack::tiktok_6994110171958103302` | `frozen_frames` |
| **FAIL** | `tiktok_6998871295345593602` | `/home/omen/wshard-cloud/work/tiktok/tiktok.wpack::tiktok_6998871295345593602` | `frozen_frames` |
| **FAIL** | `tiktok_6999737548142628102` | `/home/omen/wshard-cloud/work/tiktok/tiktok.wpack::tiktok_6999737548142628102` | `frozen_frames` |
| **FAIL** | `tiktok_7004769914573655302` | `/home/omen/wshard-cloud/work/tiktok/tiktok.wpack::tiktok_7004769914573655302` | `frozen_frames` |
| **FAIL** | `tiktok_7008598816228183302` | `/home/omen/wshard-cloud/work/tiktok/tiktok.wpack::tiktok_7008598816228183302` | `frozen_frames` |
| **FAIL** | `tiktok_7015655827256151301` | `/home/omen/wshard-cloud/work/tiktok/tiktok.wpack::tiktok_7015655827256151301` | `frozen_frames` |
| **FAIL** | `tiktok_7018730366643031302` | `/home/omen/wshard-cloud/work/tiktok/tiktok.wpack::tiktok_7018730366643031302` | `frozen_frames` |
| **FAIL** | `tiktok_7022695823351844102` | `/home/omen/wshard-cloud/work/tiktok/tiktok.wpack::tiktok_7022695823351844102` | `frozen_frames` |
| **FAIL** | `tiktok_7031452729436294402` | `/home/omen/wshard-cloud/work/tiktok/tiktok.wpack::tiktok_7031452729436294402` | `frozen_frames` |
| **FAIL** | `tiktok_7049842630049516801` | `/home/omen/wshard-cloud/work/tiktok/tiktok.wpack::tiktok_7049842630049516801` | `frozen_frames` |
| **FAIL** | `tiktok_7050346716415053103` | `/home/omen/wshard-cloud/work/tiktok/tiktok.wpack::tiktok_7050346716415053103` | `frozen_frames` |
| **FAIL** | `tiktok_7052420233684045102` | `/home/omen/wshard-cloud/work/tiktok/tiktok.wpack::tiktok_7052420233684045102` | `frozen_frames` |
| **FAIL** | `tiktok_7057514422566374703` | `/home/omen/wshard-cloud/work/tiktok/tiktok.wpack::tiktok_7057514422566374703` | `frozen_frames` |
| **FAIL** | `tiktok_7059927224614538502` | `/home/omen/wshard-cloud/work/tiktok/tiktok.wpack::tiktok_7059927224614538502` | `frozen_frames` |
| **FAIL** | `tiktok_7059962947816279301` | `/home/omen/wshard-cloud/work/tiktok/tiktok.wpack::tiktok_7059962947816279301` | `frozen_frames` |
| **FAIL** | `tiktok_7081341872974613802` | `/home/omen/wshard-cloud/work/tiktok/tiktok.wpack::tiktok_7081341872974613802` | `frozen_frames` |
| **FAIL** | `tiktok_7096778049454214401` | `/home/omen/wshard-cloud/work/tiktok/tiktok.wpack::tiktok_7096778049454214401` | `frozen_frames` |
| **FAIL** | `tiktok_7096955565594660101` | `/home/omen/wshard-cloud/work/tiktok/tiktok.wpack::tiktok_7096955565594660101` | `frozen_frames` |
| **FAIL** | `tiktok_7106698243978890502` | `/home/omen/wshard-cloud/work/tiktok/tiktok.wpack::tiktok_7106698243978890502` | `frozen_frames` |
| **FAIL** | `tiktok_7106900127289314603` | `/home/omen/wshard-cloud/work/tiktok/tiktok.wpack::tiktok_7106900127289314603` | `frozen_frames` |
| **FAIL** | `tiktok_7107245118704471301` | `/home/omen/wshard-cloud/work/tiktok/tiktok.wpack::tiktok_7107245118704471301` | `frozen_frames` |
| **FAIL** | `tiktok_7109940975413284102` | `/home/omen/wshard-cloud/work/tiktok/tiktok.wpack::tiktok_7109940975413284102` | `frozen_frames` |
| **FAIL** | `tiktok_7119949310543908101` | `/home/omen/wshard-cloud/work/tiktok/tiktok.wpack::tiktok_7119949310543908101` | `frozen_frames` |
| **FAIL** | `tiktok_7126009506810711302` | `/home/omen/wshard-cloud/work/tiktok/tiktok.wpack::tiktok_7126009506810711302` | `frozen_frames` |
| **FAIL** | `tiktok_7129181126333107502` | `/home/omen/wshard-cloud/work/tiktok/tiktok.wpack::tiktok_7129181126333107502` | `frozen_frames` |
| **FAIL** | `tiktok_7133082174147824901` | `/home/omen/wshard-cloud/work/tiktok/tiktok.wpack::tiktok_7133082174147824901` | `frozen_frames` |
| **FAIL** | `tiktok_7133755840489753902` | `/home/omen/wshard-cloud/work/tiktok/tiktok.wpack::tiktok_7133755840489753902` | `frozen_frames` |
| ... | ... | *(112 additional episodes omitted)* | ... |

## SUMMARY

- **Verdict:** **FAIL** — scanned **2251** episode(s) in **34.277 s**: **2089** PASS, **68** WARN, **94** FAIL (**94** quarantined).
- **Duplicates:** **0** exact identity group(s), **0** near-duplicate pair(s).

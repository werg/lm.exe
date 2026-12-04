# Settled tool exchanges

## Interaction classes

| Name | Train Calls | Train Rows | Train Repos | Eval Calls | Eval Rows | Eval Repos |
|---|---:|---:|---:|---:|---:|---:|
| browser_inverted_execution | 3267 | 330 | 99 | 2040 | 293 | 41 |
| closed_loop_ui_and_physical | 1393 | 263 | 19 | 328 | 58 | 9 |
| concurrent_external_mutations | 17 | 12 | 7 | 14 | 6 | 2 |
| interactive_streams_and_pipes | 481 | 109 | 8 | 704 | 102 | 2 |
| outbound_v2_effects | 525 | 161 | 12 | 304 | 116 | 6 |
| reactive_push_and_signals | 2473 | 335 | 103 | 1873 | 293 | 41 |
| static_pull | 88 | 86 | 5 | 100 | 100 | 1 |

## Browser surfaces

| Name | Train Calls | Train Rows | Train Repos | Eval Calls | Eval Rows | Eval Repos |
|---|---:|---:|---:|---:|---:|---:|
| aria_focus | 1803 | 330 | 99 | 1503 | 293 | 41 |
| broadcast_channel | 3 | 3 | 1 | 3 | 1 | 1 |
| cache_api | 14 | 1 | 1 | 28 | 2 | 1 |
| clipboard | 12 | 6 | 2 | 4 | 2 | 1 |
| console_errors | 327 | 60 | 16 | 216 | 39 | 7 |
| cookies | 21 | 7 | 2 | 15 | 1 | 1 |
| dialogs | 10 | 6 | 2 | 0 | 0 | 0 |
| dom_mutations | 1803 | 330 | 99 | 1503 | 293 | 41 |
| downloads_blob | 1 | 1 | 1 | 2 | 2 | 1 |
| fetch_xhr | 14 | 5 | 2 | 39 | 10 | 3 |
| history_nav | 15 | 3 | 1 | 10 | 5 | 2 |
| indexeddb | 16 | 3 | 2 | 16 | 2 | 1 |
| local_storage | 282 | 115 | 47 | 67 | 45 | 13 |
| opfs | 12 | 2 | 1 | 9 | 1 | 1 |
| post_message | 244 | 38 | 9 | 24 | 9 | 4 |
| send_beacon | 1 | 1 | 1 | 6 | 3 | 1 |
| service_worker | 8 | 1 | 1 | 20 | 4 | 1 |
| session_storage | 25 | 3 | 1 | 1 | 1 | 1 |
| shadow_dom | 15 | 3 | 1 | 10 | 2 | 1 |
| shared_worker | 5 | 5 | 2 | 2 | 2 | 1 |
| sse | 14 | 10 | 3 | 4 | 2 | 1 |
| timers_raf | 406 | 84 | 15 | 55 | 16 | 6 |
| web_worker | 37 | 11 | 3 | 12 | 4 | 1 |
| websocket | 2 | 1 | 1 | 6 | 2 | 1 |

## Settled operations

| Name | Train Calls | Train Rows | Train Repos | Eval Calls | Eval Rows | Eval Repos |
|---|---:|---:|---:|---:|---:|---:|
| browser.clipboardRead | 0 | 0 | 0 | 2 | 2 | 1 |
| browser.clipboardWrite | 12 | 6 | 2 | 2 | 2 | 1 |
| browser.console | 327 | 60 | 16 | 216 | 39 | 7 |
| browser.dialog | 10 | 6 | 2 | 0 | 0 | 0 |
| browser.download | 1 | 1 | 1 | 2 | 2 | 1 |
| browser.timerCancel | 6 | 3 | 1 | 8 | 5 | 2 |
| browser.timerSchedule | 400 | 84 | 15 | 47 | 16 | 6 |
| channel.broadcast | 3 | 3 | 1 | 3 | 1 | 1 |
| channel.portPost | 244 | 38 | 9 | 24 | 9 | 4 |
| db.exec | 287 | 63 | 1 | 48 | 14 | 1 |
| db.query | 4 | 4 | 1 | 2 | 2 | 1 |
| dom.commit | 1803 | 330 | 99 | 1503 | 293 | 41 |
| epics.get | 129 | 43 | 3 | 51 | 17 | 2 |
| epics.put | 86 | 43 | 3 | 34 | 17 | 2 |
| event.recv | 2463 | 335 | 103 | 1873 | 293 | 41 |
| event.reply | 10 | 4 | 3 | 0 | 0 | 0 |
| fs.chmod | 4 | 4 | 3 | 0 | 0 | 0 |
| fs.lock | 3 | 1 | 1 | 18 | 4 | 1 |
| fs.readBytes | 83 | 82 | 2 | 84 | 84 | 1 |
| fs.readText | 7 | 5 | 3 | 0 | 0 | 0 |
| fs.rename | 4 | 4 | 3 | 0 | 0 | 0 |
| fs.symlink | 2 | 2 | 2 | 0 | 0 | 0 |
| fs.unlock | 2 | 1 | 1 | 12 | 4 | 1 |
| fs.writeBytes | 81 | 81 | 1 | 84 | 84 | 1 |
| fs.writeText | 81 | 81 | 2 | 100 | 100 | 1 |
| http.request | 17 | 6 | 3 | 39 | 10 | 3 |
| io.readLine | 146 | 92 | 3 | 303 | 102 | 2 |
| io.write | 219 | 94 | 5 | 401 | 102 | 2 |
| mujoco.observe | 78 | 78 | 1 | 10 | 10 | 1 |
| mujoco.step | 312 | 78 | 1 | 40 | 10 | 1 |
| nav.pushState | 12 | 3 | 1 | 8 | 5 | 2 |
| nav.replaceState | 3 | 3 | 1 | 2 | 2 | 1 |
| net.close | 2 | 2 | 1 | 4 | 4 | 1 |
| net.connect | 2 | 2 | 1 | 4 | 4 | 1 |
| net.read | 4 | 2 | 1 | 10 | 4 | 1 |
| net.sendBeacon | 1 | 1 | 1 | 6 | 3 | 1 |
| net.write | 4 | 2 | 1 | 10 | 4 | 1 |
| peer.db.lock | 4 | 4 | 1 | 2 | 2 | 1 |
| peer.db.unlock | 4 | 4 | 1 | 2 | 2 | 1 |
| peer.fs.lock | 1 | 1 | 1 | 5 | 4 | 1 |
| peer.fs.unlock | 1 | 1 | 1 | 5 | 4 | 1 |
| peer.fs.writeText | 7 | 7 | 5 | 0 | 0 | 0 |
| proc.exec | 5 | 2 | 1 | 6 | 6 | 1 |
| proc.read | 43 | 15 | 3 | 0 | 0 | 0 |
| proc.spawn | 15 | 15 | 3 | 0 | 0 | 0 |
| proc.wait | 15 | 15 | 3 | 0 | 0 | 0 |
| proc.write | 43 | 15 | 3 | 0 | 0 | 0 |
| rand.bytes | 1 | 1 | 1 | 0 | 0 | 0 |
| scpi.query | 243 | 81 | 1 | 0 | 0 | 0 |
| scpi.write | 162 | 81 | 1 | 0 | 0 | 0 |
| sse.close | 4 | 4 | 1 | 2 | 2 | 1 |
| sse.connect | 10 | 10 | 3 | 2 | 2 | 1 |
| storage.cacheMatch | 5 | 1 | 1 | 8 | 2 | 1 |
| storage.cachePut | 9 | 1 | 1 | 20 | 2 | 1 |
| storage.cookieSet | 21 | 7 | 2 | 15 | 1 | 1 |
| storage.idbOpen | 3 | 3 | 2 | 2 | 2 | 1 |
| storage.idbTx | 10 | 2 | 1 | 12 | 2 | 1 |
| storage.idbUpgrade | 3 | 3 | 2 | 2 | 2 | 1 |
| storage.localClear | 7 | 3 | 1 | 0 | 0 | 0 |
| storage.localRemove | 6 | 3 | 2 | 0 | 0 | 0 |
| storage.localSet | 269 | 115 | 47 | 67 | 45 | 13 |
| storage.opfsDelete | 4 | 2 | 1 | 1 | 1 | 1 |
| storage.opfsWrite | 8 | 2 | 1 | 8 | 1 | 1 |
| storage.sessionClear | 7 | 3 | 1 | 0 | 0 | 0 |
| storage.sessionRemove | 4 | 1 | 1 | 0 | 0 | 0 |
| storage.sessionSet | 14 | 3 | 1 | 1 | 1 | 1 |
| sw.clientsClaim | 0 | 0 | 0 | 2 | 2 | 1 |
| sw.register | 3 | 1 | 1 | 6 | 4 | 1 |
| sw.respondWith | 5 | 1 | 1 | 10 | 4 | 1 |
| sw.skipWaiting | 0 | 0 | 0 | 2 | 2 | 1 |
| time.now | 13 | 7 | 2 | 8 | 4 | 1 |
| time.sleep | 21 | 7 | 2 | 14 | 4 | 1 |
| ui.click | 93 | 39 | 8 | 22 | 15 | 2 |
| ui.key | 45 | 20 | 3 | 35 | 15 | 2 |
| ui.press | 12 | 10 | 2 | 40 | 16 | 4 |
| ui.relaunch | 9 | 9 | 3 | 7 | 7 | 2 |
| ui.reload | 18 | 18 | 8 | 8 | 8 | 4 |
| ui.type | 206 | 57 | 13 | 81 | 31 | 6 |
| worker.postMessage | 26 | 11 | 3 | 8 | 4 | 1 |
| worker.spawn | 11 | 11 | 3 | 4 | 4 | 1 |
| ws.connect | 1 | 1 | 1 | 2 | 2 | 1 |
| ws.send | 1 | 1 | 1 | 4 | 2 | 1 |

## Recorded interaction modes

| Name | Count |
|---|---:|
| live_bridge_pull | 486 |
| live_closed_loop_env | 321 |
| live_reactive_push | 628 |

## Coverage below threshold

- browser_surfaces/broadcast_channel: 3 train calls across 1 repos
- browser_surfaces/cache_api: 14 train calls across 1 repos
- browser_surfaces/downloads_blob: 1 train calls across 1 repos
- browser_surfaces/history_nav: 15 train calls across 1 repos
- browser_surfaces/opfs: 12 train calls across 1 repos
- browser_surfaces/send_beacon: 1 train calls across 1 repos
- browser_surfaces/service_worker: 8 train calls across 1 repos
- browser_surfaces/session_storage: 25 train calls across 1 repos
- browser_surfaces/shadow_dom: 15 train calls across 1 repos
- browser_surfaces/shared_worker: 5 train calls across 2 repos
- browser_surfaces/websocket: 2 train calls across 1 repos

Train/eval lineage collisions: 0.
Frozen lineage collisions: 0 across 73 inputs.

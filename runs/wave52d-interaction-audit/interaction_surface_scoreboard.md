# Settled tool exchanges

## Interaction classes

| Name | Train Calls | Train Rows | Train Repos | Eval Calls | Eval Rows | Eval Repos |
|---|---:|---:|---:|---:|---:|---:|
| browser_inverted_execution | 1489 | 103 | 38 | 2040 | 293 | 41 |
| closed_loop_ui_and_physical | 609 | 107 | 18 | 328 | 58 | 9 |
| concurrent_external_mutations | 17 | 12 | 7 | 14 | 6 | 2 |
| interactive_streams_and_pipes | 188 | 32 | 7 | 704 | 102 | 2 |
| outbound_v2_effects | 134 | 41 | 12 | 298 | 110 | 5 |
| reactive_push_and_signals | 907 | 108 | 42 | 1873 | 293 | 41 |
| static_pull | 19 | 17 | 5 | 100 | 100 | 1 |

## Browser surfaces

| Name | Train Calls | Train Rows | Train Repos | Eval Calls | Eval Rows | Eval Repos |
|---|---:|---:|---:|---:|---:|---:|
| aria_focus | 544 | 103 | 38 | 1503 | 293 | 41 |
| broadcast_channel | 3 | 3 | 1 | 3 | 1 | 1 |
| cache_api | 14 | 1 | 1 | 28 | 2 | 1 |
| clipboard | 12 | 6 | 2 | 4 | 2 | 1 |
| console_errors | 254 | 28 | 11 | 216 | 39 | 7 |
| cookies | 9 | 3 | 1 | 15 | 1 | 1 |
| dialogs | 10 | 6 | 2 | 0 | 0 | 0 |
| dom_mutations | 544 | 103 | 38 | 1503 | 293 | 41 |
| downloads_blob | 1 | 1 | 1 | 2 | 2 | 1 |
| fetch_xhr | 10 | 1 | 1 | 39 | 10 | 3 |
| history_nav | 15 | 3 | 1 | 10 | 5 | 2 |
| indexeddb | 16 | 3 | 2 | 16 | 2 | 1 |
| local_storage | 76 | 24 | 13 | 67 | 45 | 13 |
| opfs | 12 | 2 | 1 | 9 | 1 | 1 |
| post_message | 176 | 28 | 8 | 24 | 9 | 4 |
| send_beacon | 1 | 1 | 1 | 6 | 3 | 1 |
| service_worker | 8 | 1 | 1 | 20 | 4 | 1 |
| session_storage | 25 | 3 | 1 | 1 | 1 | 1 |
| shadow_dom | 15 | 3 | 1 | 10 | 2 | 1 |
| shared_worker | 1 | 1 | 1 | 2 | 2 | 1 |
| sse | 14 | 10 | 3 | 4 | 2 | 1 |
| timers_raf | 262 | 36 | 12 | 55 | 16 | 6 |
| web_worker | 25 | 7 | 2 | 12 | 4 | 1 |
| websocket | 2 | 1 | 1 | 6 | 2 | 1 |

## Settled operations

| Name | Train Calls | Train Rows | Train Repos | Eval Calls | Eval Rows | Eval Repos |
|---|---:|---:|---:|---:|---:|---:|
| browser.clipboardRead | 0 | 0 | 0 | 2 | 2 | 1 |
| browser.clipboardWrite | 12 | 6 | 2 | 2 | 2 | 1 |
| browser.console | 254 | 28 | 11 | 216 | 39 | 7 |
| browser.dialog | 10 | 6 | 2 | 0 | 0 | 0 |
| browser.download | 1 | 1 | 1 | 2 | 2 | 1 |
| browser.timerCancel | 6 | 3 | 1 | 8 | 5 | 2 |
| browser.timerSchedule | 256 | 36 | 12 | 47 | 16 | 6 |
| channel.broadcast | 3 | 3 | 1 | 3 | 1 | 1 |
| channel.portPost | 176 | 28 | 8 | 24 | 9 | 4 |
| db.exec | 34 | 12 | 1 | 48 | 14 | 1 |
| db.query | 4 | 4 | 1 | 2 | 2 | 1 |
| dom.commit | 544 | 103 | 38 | 1503 | 293 | 41 |
| epics.get | 90 | 30 | 3 | 51 | 17 | 2 |
| epics.put | 60 | 30 | 3 | 34 | 17 | 2 |
| event.recv | 897 | 108 | 42 | 1873 | 293 | 41 |
| event.reply | 10 | 4 | 3 | 0 | 0 | 0 |
| fs.chmod | 4 | 4 | 3 | 0 | 0 | 0 |
| fs.lock | 3 | 1 | 1 | 18 | 4 | 1 |
| fs.readBytes | 14 | 13 | 2 | 84 | 84 | 1 |
| fs.readText | 7 | 5 | 3 | 0 | 0 | 0 |
| fs.rename | 4 | 4 | 3 | 0 | 0 | 0 |
| fs.symlink | 2 | 2 | 2 | 0 | 0 | 0 |
| fs.unlock | 2 | 1 | 1 | 12 | 4 | 1 |
| fs.writeBytes | 12 | 12 | 1 | 84 | 84 | 1 |
| fs.writeText | 12 | 12 | 2 | 100 | 100 | 1 |
| http.request | 13 | 2 | 2 | 39 | 10 | 3 |
| io.readLine | 65 | 23 | 3 | 303 | 102 | 2 |
| io.write | 69 | 25 | 5 | 401 | 102 | 2 |
| mujoco.observe | 12 | 12 | 1 | 10 | 10 | 1 |
| mujoco.step | 48 | 12 | 1 | 40 | 10 | 1 |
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
| proc.exec | 5 | 2 | 1 | 0 | 0 | 0 |
| proc.read | 20 | 7 | 2 | 0 | 0 | 0 |
| proc.spawn | 7 | 7 | 2 | 0 | 0 | 0 |
| proc.wait | 7 | 7 | 2 | 0 | 0 | 0 |
| proc.write | 20 | 7 | 2 | 0 | 0 | 0 |
| rand.bytes | 1 | 1 | 1 | 0 | 0 | 0 |
| scpi.query | 36 | 12 | 1 | 0 | 0 | 0 |
| scpi.write | 24 | 12 | 1 | 0 | 0 | 0 |
| sse.close | 4 | 4 | 1 | 2 | 2 | 1 |
| sse.connect | 10 | 10 | 3 | 2 | 2 | 1 |
| storage.cacheMatch | 5 | 1 | 1 | 8 | 2 | 1 |
| storage.cachePut | 9 | 1 | 1 | 20 | 2 | 1 |
| storage.cookieSet | 9 | 3 | 1 | 15 | 1 | 1 |
| storage.idbOpen | 3 | 3 | 2 | 2 | 2 | 1 |
| storage.idbTx | 10 | 2 | 1 | 12 | 2 | 1 |
| storage.idbUpgrade | 3 | 3 | 2 | 2 | 2 | 1 |
| storage.localClear | 7 | 3 | 1 | 0 | 0 | 0 |
| storage.localRemove | 6 | 3 | 2 | 0 | 0 | 0 |
| storage.localSet | 63 | 24 | 13 | 67 | 45 | 13 |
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
| ui.click | 81 | 31 | 7 | 22 | 15 | 2 |
| ui.key | 45 | 20 | 3 | 35 | 15 | 2 |
| ui.press | 4 | 2 | 1 | 40 | 16 | 4 |
| ui.relaunch | 9 | 9 | 3 | 7 | 7 | 2 |
| ui.reload | 14 | 14 | 7 | 8 | 8 | 4 |
| ui.type | 186 | 49 | 12 | 81 | 31 | 6 |
| worker.postMessage | 18 | 7 | 2 | 8 | 4 | 1 |
| worker.spawn | 7 | 7 | 2 | 4 | 4 | 1 |
| ws.connect | 1 | 1 | 1 | 2 | 2 | 1 |
| ws.send | 1 | 1 | 1 | 4 | 2 | 1 |

## Recorded interaction modes

| Name | Count |
|---|---:|
| live_bridge_pull | 283 |
| live_closed_loop_env | 165 |
| live_reactive_push | 401 |

## Coverage below threshold

- browser_surfaces/broadcast_channel: 3 train calls across 1 repos
- browser_surfaces/cache_api: 14 train calls across 1 repos
- browser_surfaces/cookies: 9 train calls across 1 repos
- browser_surfaces/downloads_blob: 1 train calls across 1 repos
- browser_surfaces/fetch_xhr: 10 train calls across 1 repos
- browser_surfaces/history_nav: 15 train calls across 1 repos
- browser_surfaces/opfs: 12 train calls across 1 repos
- browser_surfaces/send_beacon: 1 train calls across 1 repos
- browser_surfaces/service_worker: 8 train calls across 1 repos
- browser_surfaces/session_storage: 25 train calls across 1 repos
- browser_surfaces/shadow_dom: 15 train calls across 1 repos
- browser_surfaces/shared_worker: 1 train calls across 1 repos
- browser_surfaces/websocket: 2 train calls across 1 repos

Train/eval lineage collisions: 0.
Frozen lineage collisions: 0 across 73 inputs.

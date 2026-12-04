# Settled tool exchanges

## Interaction classes

| Name | Train Calls | Train Rows | Train Repos | Eval Calls | Eval Rows | Eval Repos |
|---|---:|---:|---:|---:|---:|---:|
| browser_inverted_execution | 3717 | 362 | 108 | 2040 | 293 | 41 |
| closed_loop_ui_and_physical | 1402 | 265 | 20 | 328 | 58 | 9 |
| concurrent_external_mutations | 29 | 16 | 8 | 22 | 10 | 3 |
| interactive_streams_and_pipes | 481 | 109 | 8 | 746 | 108 | 3 |
| outbound_v2_effects | 560 | 165 | 13 | 316 | 120 | 7 |
| reactive_push_and_signals | 2761 | 367 | 112 | 1893 | 297 | 42 |
| static_pull | 88 | 86 | 5 | 104 | 104 | 2 |

## Browser surfaces

| Name | Train Calls | Train Rows | Train Repos | Eval Calls | Eval Rows | Eval Repos |
|---|---:|---:|---:|---:|---:|---:|
| aria_focus | 2020 | 362 | 108 | 1503 | 293 | 41 |
| broadcast_channel | 17 | 7 | 2 | 3 | 1 | 1 |
| cache_api | 20 | 2 | 2 | 28 | 2 | 1 |
| clipboard | 12 | 6 | 2 | 4 | 2 | 1 |
| console_errors | 356 | 67 | 18 | 216 | 39 | 7 |
| cookies | 21 | 7 | 2 | 15 | 1 | 1 |
| dialogs | 10 | 6 | 2 | 0 | 0 | 0 |
| dom_mutations | 2020 | 362 | 108 | 1503 | 293 | 41 |
| downloads_blob | 16 | 6 | 3 | 2 | 2 | 1 |
| fetch_xhr | 14 | 5 | 2 | 39 | 10 | 3 |
| history_nav | 27 | 6 | 2 | 10 | 5 | 2 |
| indexeddb | 16 | 3 | 2 | 16 | 2 | 1 |
| local_storage | 282 | 115 | 47 | 67 | 45 | 13 |
| opfs | 28 | 5 | 2 | 9 | 1 | 1 |
| post_message | 274 | 55 | 13 | 24 | 9 | 4 |
| send_beacon | 13 | 4 | 2 | 6 | 3 | 1 |
| service_worker | 16 | 3 | 2 | 20 | 4 | 1 |
| session_storage | 34 | 6 | 2 | 1 | 1 | 1 |
| shadow_dom | 20 | 4 | 2 | 10 | 2 | 1 |
| shared_worker | 11 | 8 | 3 | 2 | 2 | 1 |
| sse | 14 | 10 | 3 | 4 | 2 | 1 |
| timers_raf | 467 | 103 | 20 | 55 | 16 | 6 |
| web_worker | 46 | 14 | 4 | 12 | 4 | 1 |
| websocket | 14 | 4 | 2 | 6 | 2 | 1 |

## Settled operations

| Name | Train Calls | Train Rows | Train Repos | Eval Calls | Eval Rows | Eval Repos |
|---|---:|---:|---:|---:|---:|---:|
| browser.clipboardRead | 0 | 0 | 0 | 2 | 2 | 1 |
| browser.clipboardWrite | 12 | 6 | 2 | 2 | 2 | 1 |
| browser.console | 356 | 67 | 18 | 216 | 39 | 7 |
| browser.dialog | 10 | 6 | 2 | 0 | 0 | 0 |
| browser.download | 16 | 6 | 3 | 2 | 2 | 1 |
| browser.timerCancel | 10 | 7 | 3 | 8 | 5 | 2 |
| browser.timerSchedule | 457 | 103 | 20 | 47 | 16 | 6 |
| channel.broadcast | 17 | 7 | 2 | 3 | 1 | 1 |
| channel.portPost | 274 | 55 | 13 | 24 | 9 | 4 |
| db.exec | 287 | 63 | 1 | 48 | 14 | 1 |
| db.query | 4 | 4 | 1 | 2 | 2 | 1 |
| dom.commit | 2020 | 362 | 108 | 1503 | 293 | 41 |
| epics.get | 129 | 43 | 3 | 51 | 17 | 2 |
| epics.put | 86 | 43 | 3 | 34 | 17 | 2 |
| event.recv | 2751 | 367 | 112 | 1885 | 297 | 42 |
| event.reply | 10 | 4 | 3 | 8 | 4 | 1 |
| fs.chmod | 4 | 4 | 3 | 0 | 0 | 0 |
| fs.lock | 25 | 5 | 2 | 18 | 4 | 1 |
| fs.readBytes | 83 | 82 | 2 | 84 | 84 | 1 |
| fs.readText | 7 | 5 | 3 | 4 | 4 | 1 |
| fs.rename | 4 | 4 | 3 | 0 | 0 | 0 |
| fs.symlink | 2 | 2 | 2 | 0 | 0 | 0 |
| fs.unlock | 15 | 5 | 2 | 12 | 4 | 1 |
| fs.writeBytes | 81 | 81 | 1 | 84 | 84 | 1 |
| fs.writeText | 81 | 81 | 2 | 100 | 100 | 1 |
| http.request | 17 | 6 | 3 | 39 | 10 | 3 |
| io.readLine | 146 | 92 | 3 | 303 | 102 | 2 |
| io.write | 219 | 94 | 5 | 401 | 102 | 2 |
| mujoco.observe | 78 | 78 | 1 | 10 | 10 | 1 |
| mujoco.step | 312 | 78 | 1 | 40 | 10 | 1 |
| nav.pushState | 24 | 6 | 2 | 8 | 5 | 2 |
| nav.replaceState | 3 | 3 | 1 | 2 | 2 | 1 |
| net.close | 2 | 2 | 1 | 4 | 4 | 1 |
| net.connect | 2 | 2 | 1 | 4 | 4 | 1 |
| net.read | 4 | 2 | 1 | 10 | 4 | 1 |
| net.sendBeacon | 13 | 4 | 2 | 6 | 3 | 1 |
| net.write | 4 | 2 | 1 | 10 | 4 | 1 |
| peer.db.lock | 4 | 4 | 1 | 2 | 2 | 1 |
| peer.db.unlock | 4 | 4 | 1 | 2 | 2 | 1 |
| peer.fs.lock | 7 | 5 | 2 | 5 | 4 | 1 |
| peer.fs.rename | 0 | 0 | 0 | 4 | 4 | 1 |
| peer.fs.unlock | 7 | 5 | 2 | 5 | 4 | 1 |
| peer.fs.writeText | 7 | 7 | 5 | 4 | 4 | 1 |
| proc.exec | 5 | 2 | 1 | 6 | 6 | 1 |
| proc.read | 43 | 15 | 3 | 15 | 6 | 1 |
| proc.spawn | 15 | 15 | 3 | 6 | 6 | 1 |
| proc.wait | 15 | 15 | 3 | 6 | 6 | 1 |
| proc.write | 43 | 15 | 3 | 15 | 6 | 1 |
| rand.bytes | 1 | 1 | 1 | 12 | 4 | 1 |
| scpi.query | 243 | 81 | 1 | 0 | 0 | 0 |
| scpi.write | 162 | 81 | 1 | 0 | 0 | 0 |
| sse.close | 4 | 4 | 1 | 2 | 2 | 1 |
| sse.connect | 10 | 10 | 3 | 2 | 2 | 1 |
| storage.cacheMatch | 5 | 1 | 1 | 8 | 2 | 1 |
| storage.cacheOpen | 6 | 1 | 1 | 0 | 0 | 0 |
| storage.cachePut | 9 | 1 | 1 | 20 | 2 | 1 |
| storage.cookieSet | 21 | 7 | 2 | 15 | 1 | 1 |
| storage.idbOpen | 3 | 3 | 2 | 2 | 2 | 1 |
| storage.idbTx | 10 | 2 | 1 | 12 | 2 | 1 |
| storage.idbUpgrade | 3 | 3 | 2 | 2 | 2 | 1 |
| storage.localClear | 7 | 3 | 1 | 0 | 0 | 0 |
| storage.localRemove | 6 | 3 | 2 | 0 | 0 | 0 |
| storage.localSet | 269 | 115 | 47 | 67 | 45 | 13 |
| storage.opfsDelete | 7 | 5 | 2 | 1 | 1 | 1 |
| storage.opfsWrite | 21 | 5 | 2 | 8 | 1 | 1 |
| storage.sessionClear | 7 | 3 | 1 | 0 | 0 | 0 |
| storage.sessionRemove | 7 | 4 | 2 | 0 | 0 | 0 |
| storage.sessionSet | 20 | 6 | 2 | 1 | 1 | 1 |
| sw.clientsClaim | 1 | 1 | 1 | 2 | 2 | 1 |
| sw.register | 9 | 3 | 2 | 6 | 4 | 1 |
| sw.respondWith | 5 | 1 | 1 | 10 | 4 | 1 |
| sw.skipWaiting | 1 | 1 | 1 | 2 | 2 | 1 |
| time.now | 13 | 7 | 2 | 8 | 4 | 1 |
| time.sleep | 21 | 7 | 2 | 14 | 4 | 1 |
| ui.click | 95 | 41 | 9 | 22 | 15 | 2 |
| ui.key | 45 | 20 | 3 | 35 | 15 | 2 |
| ui.press | 15 | 12 | 3 | 40 | 16 | 4 |
| ui.relaunch | 9 | 9 | 3 | 7 | 7 | 2 |
| ui.reload | 19 | 19 | 9 | 8 | 8 | 4 |
| ui.type | 209 | 59 | 14 | 81 | 31 | 6 |
| worker.postMessage | 29 | 13 | 4 | 8 | 4 | 1 |
| worker.spawn | 17 | 14 | 4 | 4 | 4 | 1 |
| ws.connect | 4 | 4 | 2 | 2 | 2 | 1 |
| ws.send | 10 | 4 | 2 | 4 | 2 | 1 |

## Recorded interaction modes

| Name | Count |
|---|---:|
| live_bridge_pull | 500 |
| live_closed_loop_env | 323 |
| live_reactive_push | 664 |

Train/eval lineage collisions: 0.
Frozen lineage collisions: 0 across 73 inputs.

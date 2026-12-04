# Settled tool exchanges

| Surface | Calls | Distinct rows | Repositories |
|---|---:|---:|---:|
| browser_inverted_execution | 12045 | 1923 | 244 |
| closed_loop_ui_and_physical | 3026 | 589 | 19 |
| concurrent_external_mutations | 11 | 8 | 7 |
| interactive_streams_and_pipes | 2961 | 725 | 8 |
| outbound_v2_effects | 1536 | 668 | 13 |
| reactive_push_and_signals | 12190 | 1928 | 248 |
| static_pull | 714 | 712 | 5 |

## Settled operations

| Name | Count |
|---|---:|
| browser.clipboardRead | 2 |
| browser.clipboardWrite | 2 |
| browser.console | 668 |
| browser.dialog | 2 |
| browser.download | 2 |
| browser.timerCancel | 4 |
| browser.timerSchedule | 604 |
| channel.broadcast | 3 |
| channel.portPost | 338 |
| db.exec | 325 |
| db.query | 2 |
| dom.commit | 9847 |
| epics.get | 3 |
| epics.put | 2 |
| event.recv | 12180 |
| event.reply | 10 |
| fs.chmod | 4 |
| fs.lock | 3 |
| fs.readBytes | 586 |
| fs.readText | 5 |
| fs.rename | 4 |
| fs.symlink | 2 |
| fs.unlock | 2 |
| fs.writeBytes | 584 |
| fs.writeText | 709 |
| http.request | 41 |
| io.readLine | 1128 |
| io.write | 1827 |
| mujoco.observe | 78 |
| mujoco.step | 312 |
| nav.pushState | 4 |
| nav.replaceState | 2 |
| net.close | 2 |
| net.connect | 2 |
| net.read | 4 |
| net.sendBeacon | 1 |
| net.write | 4 |
| peer.db.lock | 2 |
| peer.db.unlock | 2 |
| peer.fs.lock | 1 |
| peer.fs.unlock | 1 |
| peer.fs.writeText | 5 |
| proc.exec | 5 |
| proc.read | 2 |
| proc.spawn | 1 |
| proc.wait | 1 |
| proc.write | 2 |
| rand.bytes | 1 |
| scpi.query | 738 |
| scpi.write | 492 |
| sse.close | 2 |
| sse.connect | 2 |
| storage.cacheMatch | 8 |
| storage.cachePut | 20 |
| storage.cookieSet | 15 |
| storage.idbOpen | 2 |
| storage.idbTx | 12 |
| storage.idbUpgrade | 2 |
| storage.localRemove | 2 |
| storage.localSet | 415 |
| storage.opfsDelete | 1 |
| storage.opfsWrite | 8 |
| storage.sessionSet | 1 |
| sw.clientsClaim | 2 |
| sw.register | 6 |
| sw.respondWith | 10 |
| sw.skipWaiting | 2 |
| time.now | 1 |
| time.sleep | 2 |
| ui.click | 1281 |
| ui.relaunch | 1 |
| ui.reload | 106 |
| ui.type | 13 |
| worker.postMessage | 8 |
| worker.spawn | 4 |
| ws.connect | 2 |
| ws.send | 4 |

## Browser surfaces

| Name | Count |
|---|---:|
| aria_focus | 8269 |
| broadcast_channel | 3 |
| cache_api | 28 |
| clipboard | 4 |
| console_errors | 668 |
| cookies | 15 |
| dialogs | 2 |
| dom_mutations | 9847 |
| downloads_blob | 2 |
| fetch_xhr | 38 |
| history_nav | 6 |
| indexeddb | 16 |
| local_storage | 417 |
| opfs | 9 |
| post_message | 338 |
| send_beacon | 1 |
| service_worker | 20 |
| session_storage | 1 |
| shadow_dom | 2 |
| shared_worker | 2 |
| sse | 4 |
| timers_raf | 608 |
| web_worker | 12 |
| websocket | 6 |

## Recorded interaction modes

| Name | Count |
|---|---:|
| live_bridge_pull | 1391 |
| live_closed_loop_env | 589 |
| live_reactive_push | 1928 |

Train/eval lineage collisions: 0.
Frozen lineage collisions: 0 across 73 inputs.

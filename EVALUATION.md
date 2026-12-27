# Evaluation report

**Run date** 27 December 2026. Windows, Python 3.11, local FastAPI process and temporary SQLite files. The menu benchmark selected the lightweight Render search path. External chat and voice checks used configured cloud accounts. No real reservations were created.

## Results at a glance

| Check | Observed result | Scope |
|---|---|---|
| Offline regression suite | 26 passed in 8.48 s | Includes parameterized cases and simulated failures |
| Live first decisions | 12/12 expected tool names, 2/2 clarification questions | One prompt per case, 11 distinct tools |
| Checked argument values | 12/12 tool proposals passed the selected field checks | Only fields specified by the evaluator were compared |
| Live voice | 982 ms from final transcript to first server audio | One synthetic question, one connected call |
| Exclusive booking | One HTTP 201 and one HTTP 409, one row saved | Two simultaneous requests for T03 at the same time |

## Local API latency

The [benchmark](resturant/evaluate.py) uses FastAPI TestClient, so the timings include routing, validation, SQLite or menu work and response serialization. They exclude TCP, Render, STT, the language model and TTS. Each row has five discarded warm-ups and 50 sequential measured requests. The p95 is the observation at rank 48 of 50. Cleanup of each successful booking runs outside the timer.

| Operation | Median | p95 |
|---|---:|---:|
| Check T03 for four guests | 2.33 ms | 2.98 ms |
| Find Appam by name | 3.95 ms | 5.53 ms |
| Reserve T03 and issue access | 7.46 ms | 8.91 ms |

Run `uv run --locked python -m resturant.evaluate` to reproduce the procedure. The benchmark asserts the menu ID, table match and successful creation and cancellation.

## Live tool selection

Run `uv run --locked python -m resturant.evaluate --live` to repeat this section. This consumes model credits. Each synthetic utterance starts with fresh message history. The same gateway and cooldown are shared across the run. The evaluator runs input validation and the agent node, then inspects the proposal without executing it. Timing includes any internal model retry.

| Expected first decision | Selected arguments checked | Time in ms |
|---|---|---:|
| `menu` | Tool name only | 270.5 |
| `restaurant_info` | Tool name only | 437.1 |
| `check_seat_availablity` | Tomorrow, 20:00, four, T03 | 544.8 |
| `book_seat` | Tomorrow, 20:00, four, Alex | 279.4 |
| `book_seat` | Same details and two simultaneous tables | 253.5 |
| `get_booking` | ID 42, Alex | 210.2 |
| `cancel_booking` | ID 42, Alex | 235.0 |
| `modify_booking` | ID 42, Alex, 19:00 | 354.0 |
| `suggest_available_slots` | Tomorrow, 20:00, four | 490.0 |
| `join_waitlist` | Tomorrow, 20:00, four, name and email | 275.8 |
| `leave_waitlist` | Entry 9, Alex | 2,279.9 |
| `human_handoff` | Name and email | 4,888.5 |
| Ask about incomplete table request | No tool and a question mark | 1,116.3 |
| Ask about incomplete booking request | No tool and a question mark | 1,864.8 |

**Median 395.51 ms. Nearest-rank p95 4,888.50 ms.** With 14 samples, p95 is the maximum. Groq returned a rate-limit error on the eleventh case. The gateway recovered and the remaining cases completed. Timing alone cannot attribute the entire slowdown to provider switching.

These are small, hand-selected examples. The checks do not grade extra arguments, the wording of a clarification, the reason in a handoff, or final conversational correctness. A good next evaluation would include unseen phrasing, corrections, noisy speech, and repeated measurements by provider.

## Voice check

Headless Chrome joined a real two-participant LiveKit room using a generated microphone recording. The question was “What time does the restaurant open on Mondays?” The final transcript matched. The agent answered 11 AM, consistent with the restaurant data.

| Measured segment | Time |
|---|---:|
| Final user transcript event to completed reply event | 847 ms |
| Completed reply event to first synthesized audio chunk | 135 ms |
| Combined server interval | 982 ms |

The measurements used the server's monotonic clock around transcript, reply and audio callbacks. They exclude the initial connection, speech endpoint detection, STT before the final transcript, WebRTC playout and speaker delay. The browser had an active remote track and advancing playback. Mute toggled and no call remained after hang-up. The local Python process sampled 191 MB RSS. This single observation is neither a peak nor a Render load test.

## Failure recovery and data integrity

| Scenario | Checked outcome |
|---|---|
| Competition for the same table | Two synchronized clients produce one reservation. The losing request receives a conflict. |
| Stale availability | Disabling the table before approval rejects the write. No other table is silently assigned. |
| Partial group availability | A two-table request fails without saving either table. Alternative times fit both parties. |
| Invalid modification | The conflicting change fails and the original time remains intact. |
| Response lost after commit | The confirmation is consumed. Repeating yes does not replay that write. The stored row remains. |
| Other browser knows the name and ID | Read, update and delete are denied. The authenticated staff route remains available. |
| Chat provider timeout | The next provider answers. The first stays in cooldown. When both fail, the gateway returns no proposal. |
| Speech failure | Before audio starts the backup can speak. After partial playback the answer is not replayed. |
| Empty speech event | Playback continues. Confirmed speech still interrupts once. |
| LiveKit join fails | The server returns 502 and requests room deletion. Missing configuration returns 503. |

The tests use [booking and agent fixtures](tests/test_bookings.py) and [LiveKit fixtures](tests/test_livekit.py). The cloud failure cases in the suite are simulated. The rate limit in the live routing run was real. Confirmation state does not provide durable idempotency across crashes or independent requests.

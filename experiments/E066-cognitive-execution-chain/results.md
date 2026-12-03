# E066 Cognitive Execution Chain Results

## Verdict

**Not accepted: the requested in-request cognition/Probe execution chain did not run.** This report separates code fixes and live API observations from unimplemented scheduler/model-runtime behavior; no Probe score, restore check, or cognitive judgment is claimed.

## OBSERVED

- Baseline: `8067503b6c80e745b19c6685b40c23cf8e024982`, branch `v100-harness`; original worktree was clean at start. V100-SXM2-16GB was idle.
- Removed the extension's injected JSON context message from `serving_chat.py`. The request now retains the caller's unchanged `system-01.md` and `user-01.md`; the server's extension context remains request-side grammar/validation input. Removed the response replacement that serialized `{output, text_boundaries, token_boundaries, token_ids}` into `message.content`; output content is no longer wrapped in JSON and the final serving path returns the original generated CognitiveOutput text.
- Removed propagation of the Python `CognitiveTokenBoundaryTracker` object through `SamplingParams.custom_params` and scheduler `Req` state. A tokenizer-manager object cannot safely serve as scheduler-process live incremental state. The obsolete tracker utility/test remain for now and are not evidence of online boundary tracking.
- Protocol unit test on the project venv: `11 passed` (`test/registered/unit/entrypoints/test_operation_protocol.py`). Python compile for changed modules and `git diff --check` passed.
- First service boot was refused by the installed `sglang-kernel 0.4.3` versus source minimum `0.4.9`. Retried with `SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1` (Triton backend); LFM3-1.7B loaded on V100 with context 8192, static fraction 0.65, CUDA graphs disabled. This environment override was only for experiment execution.
- An SDK call that passed `cognitive_operation` as a direct method keyword was rejected by the stock OpenAI client (`TypeError`). Reissued it through the SDK's supported `extra_body`. The CognitiveOperation request returned HTTP success in 9.613 s; response content was a Python `str` containing raw CognitiveOutput, `finish_reason=stop`, 4463 prompt tokens and 65 completion tokens. Its model-generated repeated Recall text is a cognition-quality defect, not evidence for/against state restoration.
- Ordinary Chat Completions through stock OpenAI SDK also returned successfully in 0.704 s (`finish_reason=length`, 8 completion tokens). The intentionally tiny output limit did not test semantic quality.
- Current execution architecture observed in source: prefill and decode result processors append only the sampled/accepted tokens after model forward; grammar advances at that commit point. `CommittedTokens` auxiliary hooks consume committed tokens after that, and do not prevent the next decode forward. There is no call site for the XGrammar `try_jump_forward` interface in the repository. `Req` tracks normal FULL/SWA/Mamba allocations and retraction backup supports host copies, but it is not an isolated cheap, atomic snapshot/restore transaction for an in-place temporary forward.

## INFERRED

- The removed cross-process live object path was disconnected from the supported committed-token transport contract; deleting it avoids relying on pickle/IPC preserving one mutable tracker identity.
- Current SGLang extension hooks provide neither a supported deterministic-prefix append before sampling nor a scheduler barrier that pauses only one request on a just-committed token boundary. The required chain therefore cannot be assembled by changing the EBNF alone or fabricating tracker observations from final response IDs.
- A valid temporary Probe requires model-worker forward execution and scheduler commit control that explicitly distinguishes Append, Sampled, and Probe tokens, plus reversible FULL KV, SWA KV, and LFM3 convolution/Mamba state. Existing generic retraction acts at request scheduling/cache ownership scope and does not establish equality of post-Probe logits.

## UNRESOLVED / NOT RUN

- No fixed CognitiveReasoning/Reasoning/first-Infon header was prefetched as deterministic tokens; no same matcher state was advanced over those appended IDs.
- No live incremental lexer received Scheduler `CommittedTokens`; no single-line or fenced-Markdown Statement-completion event was observed.
- No decode suspension at Statement completion, isolated Append Probe, finite raw candidate logprob acquisition, or main-path restore was implemented or run.
- No pre/post state fingerprints or no-Probe-versus-restored logits comparison exists. Historical-context recomputation, FULL/SWA/Mamba/Conv state equivalence, and Probe exclusion from formal output are therefore unverified.
- The online CognitiveOperation smoke did not exercise Statement parsing, control continuation, or full cognitive correctness; its repeated Recall output is preserved above as a model-quality failure.
- No probe/append/sample token ledger, incremental-token count, probe latency, or per-phase latency was collected. Apart from the two end-to-end SDK request wall times above, there is no performance conclusion.

## Bounded answer

On the tested LFM3/V100 c1, ordinary SDK compatibility and raw-string CognitiveOutput response behavior were observed, and the previously injected JSON context/response envelope plus scheduler-carried mutable Tracker path were removed. The requested deterministic prefill, incremental completion boundary, same-request Probe, state restoration, and post-restore no-Probe logits equivalence **were not delivered or verified**, so E066 fails its acceptance conditions. The required next engineering unit is a scheduler-owned, request-local intervention boundary that accepts deterministic token appends before subsequent sampling and atomically preserves/restores FULL, SWA, convolution/Mamba, grammar, and sampling state around an uncommitted Probe forward; it must expose explicit token provenance and return raw Probe candidate logprobs without committing Probe tokens.

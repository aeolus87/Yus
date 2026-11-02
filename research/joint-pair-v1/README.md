# Tiny joint-pair qualification: rejected

One verifier-cleared trial on 2 November 2026. No training, cutoff rescue, retries, runtime promotion or original held-out access. Two independent reviewers agreed all64 provisional AI targets before scoring;32 calibration and32 development cases.

On16 supported development requests, the tiny joint scorer chose correctly11times(68.75%), versus the matched original encoder9times(56.25%). Both accepted zero supported requests and refused all16 unsupported requests. Overall correct action-or-refusal decisions were16/32(50%) for both. A small ranking gain did not produce usable routing.

The joint model fixes four original ranking errors but introduces two others. Its highest-scoring unsupported calibration request asks for hexadecimal text instead of bytes; the offered converter explicitly returns bytes. That semantic mismatch again pushes the frozen refusal cutoff above every supported development score. Neither joint attention nor the smaller search checkpoint supplies a demonstrated capability checker.

Joint checkpoint17.553MB; selected config/tokenizer/weights bundle18.498MB. Peak processRSS562.364MB, slightly above the original's552.616MB. Repeated whole-handler p95 at2/4/8tools:4.655/10.144/7.281ms. Fresh model-ready first-use p95(maximum of three fresh trials)124.452/359.305/304.963ms, all above100ms. Launch-to-first p95 includes research guards and imports:2.155/2.350/2.365seconds. There is no result cache in the candidate.

`summary.json` records all counts and timing summaries. `execution/` preserves the byte-identical28workeroutputs, profiles, logs and report. `execution-verification.json` independently replays all metrics without another forward. `saved-quality-analysis.json` preserves individual ranking changes.

Limits: tiny exploratory sample; related templates across ecosystems; codec direction only in calibration with both operations available, so inverse-only unsupported-request refusal remains untested; many unsupported requests are unrelated controls. Complete native descriptions peak at120tokens, not256. The isolated original uses8cache entries for actual native-text eviction and is not a production256cache qualification. Three cold trials do not establish stable population latency.

Next decision: reject this unadapted checkpoint as a router and as an unqualified supervision teacher. Do not distill its mistakes. Before any further model study, resolve a source-supported satisfaction-label objective and reserve fresh hard counterexamples including inverse-only menus, output-role/container contradictions, counts and ordinary controls. Existing errors are development witnesses only. A new method requires a separately frozen and independently reviewed protocol; no automatic training or checkpoint sweep is approved by these results.

/* Pure presentation mapping. Unreached steps are plans, never invented executions. */
(function(root){
'use strict';
const statuses={engineering_smoke_passed:'Setup works',research_gates_passed:'Research checks passed',blocked:'Needs fixing',failed:'Run error',candidate_rejected:'Did not meet the target',awaiting_report:'Waiting for report'};
const definitions=[
 ['Choose the test settings',['config'],'Choose the model, test data and limits before the experiment starts.'],
 ['Check the data',['data'],'Make sure the examples have reviewed answers, permission to reuse them, and separate learning and testing groups.'],
 ['Lock the setup',['freeze'],'Record the exact files and model version so the experiment can be repeated.'],
 ['Test the setup',['smoke','smoke-binding','smoke-score-baseline','smoke-score-candidate'],'Try artificial examples first and check that saving and loading the model works.'],
 ['Train the model',['train','candidate-binding'],'Let the model learn from the approved training examples.'],
 ['Set the confidence rule',['calibration-baseline','calibration-candidate'],'Choose when the model should answer and when it should refuse.'],
 ['Check new examples',['development-baseline','development-candidate','calibration'],'Check examples that were not used to teach the model.'],
 ['Final test',['evaluation-baseline','evaluation-candidate'],'Measure the original and new models on the reserved final test.']
];
function name(r){const n=r.name||'';if(n.startsWith('satisfaction-train-'))return 'Yus: satisfaction training pilot';if(n.startsWith('satisfaction-seed-'))return 'Training examples: independent qualification';if(n.startsWith('joint-pair-')&&r.model?.startsWith('Trained Yus'))return 'Trained Yus: three-way comparison';if(n.startsWith('joint-pair-'))return 'Tiny joint model: matched test';if(n.startsWith('fresh256-phase1-'))return '256-token model: actual test';if(n.startsWith('fresh256-source-'))return 'Fresh sources: collection gate';if(n.startsWith('long-tool-input-'))return 'Long tools: existing context';if(n.startsWith('representation-comparison-'))return 'Sentences vs named facts';if(n.startsWith('input-diagnostic-'))return 'Frozen input trace';if(n.startsWith('requirement-pilot-'))return 'Requirement evidence pilot';if(n.startsWith('training-audit-'))return 'Training reliability audit';if(n.startsWith('frozen-picker-'))return `Refusal check · attempt ${Number(n.split('-').at(-1))}`;if(n.startsWith('applicability-bce-'))return `Model experiment #${Number(n.split('-').at(-1))}`;if(n.startsWith('engineering-smoke-'))return `Setup check #${Number(n.split('-').at(-1))}`;if(n.startsWith('seed-contract-repair-'))return 'Data check · repaired seed';if(n.startsWith('source-gate-'))return n.endsWith('final')?'Data check · latest':'Data check · first attempt';if(r.kind==='data_audit')return 'Training-label review';if(n.includes('entailment'))return 'Smaller model test';if(n.includes('MiniLM'))return 'Original model test';return n;}
function state(stages){return stages.some(s=>s.status==='failed')?'failed':stages.some(s=>s.status==='blocked')?'blocked':stages.length&&stages.every(s=>s.status==='passed')?'passed':stages.length?'pending':'unreached';}
function step(title,raw,description){return {title,raw,description,status:state(raw),seconds:raw.length&&raw.every(s=>typeof s.seconds==='number')?raw.reduce((a,s)=>a+s.seconds,0):null};}
function flow(r){let nodes=[],note='Follow the arrows. Click a step for details. These are grouped phases; individual scoring jobs can be interleaved.';
 if(r.kind==='engineering_smoke'){
 const defs=[['Lock the setup',['freeze'],definitions[2][2]],['Try a tiny practice batch',['smoke'],'Use artificial requests to test learning, saving and loading. This measures the machinery, not accuracy.']];
 if(r.stages.some(s=>s.name.startsWith('smoke-score')||s.name==='smoke-binding'))defs.push(['Remember the saved model',['smoke-binding'],'Record the saved model fingerprint so later checks use the same files.'],['Check the original model',['smoke-score-baseline'],'Load and score the original model in a fresh process.'],['Check the saved test model',['smoke-score-candidate'],'Load and score the saved practice model in a fresh process.']);
 nodes=defs.map(([t,keys,d])=>step(t,r.stages.filter(s=>keys.includes(s.name)),d));
 }else if((r.name||'').startsWith('satisfaction-train-')){
 note='One fixed128-step fine-tune. These are grouped phases; fixed speed diagnostics continue after quality failure. No retuning or automatic promotion.';
 const groups=[
 ['Measure the unchanged original',s=>s.name.startsWith('baseline-')&&['calibration','development','train'].some(x=>s.name.endsWith('-'+x)),'Measure the same raw-text encoder before learning, on the same partitions.'],
 ['Teach the encoder',s=>s.name==='train','Use only 64 fitting requests for 128 steps. Verify actual tensor changes and a saved-model reload.'],
 ['Set one new refusal rule',s=>s.name==='candidate-calibration','Use 16 calibration requests after final weights are saved. No threshold search.'],
 ['Check new operations',s=>s.name==='candidate-development','Measure correct accepted answers, wrong answers and refusals on 16 development requests.'],
 ['Inspect fitting diagnostics',s=>s.name==='candidate-train','Check the 64 fitting examples separately. A fitting gain alone is not validation.'],
 ['Measure fresh first use',s=>s.name.includes('-cold-'),'Three fresh processes per arm at 2, 4 and 8 tools; load and launch-to-first are reported separately.'],
 ['Measure repeated and changed menus',s=>s.name.includes('-cost-'),'Thirty trials per condition, complete native texts and real pressure on the 8-entry research cache.']];
 nodes=groups.map(([t,f,d])=>step(t,r.stages.filter(f),d));
 if(r.checks?.development_quality_passed===false){nodes[3].status='blocked';nodes[3].explanation='Scoring completed, but the trained model missed the new-operation quality targets. This is a model result, not a software crash.';}
 if(r.checks?.fresh_first_use_passed===false){nodes[5].status='blocked';nodes[5].explanation='All fresh-process tests completed, but first use missed the100ms target.';}
 nodes.push(step('Fresh confirmation',[],'Not executed. No unknown probes or original protected examples were scored. No model is promoted.'));
 }else if((r.name||'').startsWith('satisfaction-seed-')){
 note='Data and environment qualification only. No model, tokenizer, optimizer or accuracy benchmark ran.';
 const defs=[
 ['Research trustworthy sources',['source_research'],'Compare source provenance, licenses and label limits before choosing the bounded seed.'],
 ['Freeze the tool contracts',['source_contracts'],'Fix24 complete scoped contracts and keep source components separate before writing requests.'],
 ['Run native examples',['native_fixtures'],'Run Python, JavaScript, Go and Rust fixtures. Concrete outputs support24 operation witnesses, not every natural-language label.'],
 ['Independently review every answer',['independent_labels'],'Two fresh reviewers derive complete valid tool sets without the author answers. Keep uncertainty outside training.'],
 ['Check data separation',['leakage_audit'],'Check exact duplicates, shared operation components, source hashes and disclosed related templates.'],
 ['Check the isolated environment',['environment'],'Use a separate standard-library-only data workspace with recorded native tool versions.'],
 ['Export the reviewed examples',['data_exports'],'Export fitting, calibration, development and probe files separately with exact hashes.'],
 ['Train a model',[],'Not executed. This small qualification seed does not clear a training recipe, input-token budget or general accuracy claim.']];
 nodes=defs.map(([t,keys,d])=>step(t,r.stages.filter(s=>keys.includes(s.name)),d));
 }else if((r.name||'').startsWith('joint-pair-')){
 note=(r.model||'').startsWith('Trained Yus')?'Only the trained Yus encoder ran in this extension. The other two results are reused from the frozen earlier trial. This is transfer on inspected examples, not fresh validation.':'One frozen comparison. Fixed speed diagnostics continued after quality failed; no training, retry or cutoff rescue. Original reserved examples remain untouched.';
 const groups=[
 ['Set separate refusal rules',s=>s.name.endsWith('-calibration'),'Calibrate each model once on the same 32 calibration requests, using its own score scale.'],
 ['Compare new requests',s=>s.name.endsWith('-development'),'Check 32 development requests. Forced choice and useful accepted answers are separate measures.'],
 ['Measure first use',s=>s.name.includes('-cold-'),'Three fresh processes per model at 2, 4 and 8 tools. Launch includes research guards and imports.'],
 ['Measure repeated and changed menus',s=>s.name.includes('-cost-'),'Thirty trials per condition. Joint scoring has no output cache; baseline pressure uses an 8-entry research cache.']];
 nodes=groups.map(([t,f,d])=>step(t,r.stages.filter(f),d));
 if((((r.model||'').startsWith('Trained Yus')?r.checks?.yus_useful14of16:r.checks?.joint_useful14of16)===false)){nodes[1].status='blocked';nodes[1].explanation='Scoring completed, but the useful-answer quality gate failed. This is a model result, not a software crash.';}
 if((((r.model||'').startsWith('Trained Yus')?r.checks?.yus_fresh_first100ms:r.checks?.joint_fresh_first100ms)===false)){nodes[2].status='blocked';nodes[2].explanation='Fresh-process measurements completed but missed the100ms model-ready first-use target.';}
 }else if((r.name||'').startsWith('fresh256-phase1-')){
 note='Quality failed. Approved calibration-only speed diagnostics continued; held-out evaluation was not scored.';
 const defs=[
 ['Set one refusal cutoff',['calibration'],'Score16calibration requests and set one cutoff from the8known unsupported requests. No encoder training or cutoff search.'],
 ['Check new long requests',['development'],'Check8supported and8unsupported development requests using the unchanged cutoff. These16cases share oneRuby source family.'],
 ['Check short-input compatibility',['short_compatibility'],'Compare identical short inputs at48and256limits with the same fresh cutoff. This tests compatibility, not broad short-input accuracy.'],
 ['Measure ready-model requests',['calibration_cost'],'Measure the first request before warmup, then30empty-cache,cached,one-changed and all-changed menu trials. Calibration fixtures only; serialization and validation included.'],
 ['Measure fresh-process first use',['cold_1','cold_2','cold_3'],'Three fresh processes measure model loading, first request and launch-to-first-response. OS/filesystem cache can be warm.'],
 ['Held-out quality and full cost test',[],'Not executed in phase1. No held-out targets were decoded or scored. Full4/8-option and eviction qualification also remains unexecuted.']];
 nodes=defs.map(([t,keys,d])=>step(t,r.stages.filter(s=>keys.includes(s.name)),d));
 if(nodes[1].raw.length&&r.checks?.development_quality_passed===false){nodes[1].status='blocked';nodes[1].explanation='Scoring completed, but ranking and useful-answer targets failed. This is a measured model result, not a software crash.';}
 if(nodes[4].raw.length===3&&r.checks?.fresh_first_use_passed===false){nodes[4].status='blocked';nodes[4].explanation='All three fresh processes completed; first requests missed the100ms target.';}
 if(nodes[4].raw.length>0&&nodes[4].raw.length<3&&nodes[4].status==='passed')nodes[4].status='pending';
 }else if((r.name||'').startsWith('fresh256-source-')){
 note='Source qualification only. The original mixed study failed its short-control quota; no model was tested under it.';
 const defs=[['Review the collection plan',['consultation'],'Fix source families and independent review rules before writing test requests.'],['Check new tool definitions',['source_review'],'Check24native operations and12complete menus against pinned primary documentation.'],['Check natural input sizes',['token_audit'],'Preserve every fact and count all original menus. Only one short control existed; two across two families were required.']];
 nodes=defs.map(([t,keys,d])=>step(t,r.stages.filter(s=>keys.includes(s.name)),d));
 }else if((r.name||'').startsWith('long-tool-input-')){
 note='Research and saved input counts only. No tokenizer or model was run.';
 const defs=[
 ['Consult researcher and verifier',['consultation'],'Review the simplest longer-input baseline and its information, cache, size and speed risks before execution.'],
 ['Verify unchanged evidence',['source_bindings'],'Keep exact saved text, token counts, source verdicts and all original options. No fact rewriting.'],
 ['Compare input limits',['saved_budget_accounting'],'Check which unchanged definitions fit 48, 128 and 256 tokens plus the existing character limit. Input availability is not accuracy.'],
 ['Independently replay counts',['independent_replay'],'Reproduce every original menu and exclusion from saved evidence without loading a tokenizer or model.'],
 ['Save the checked decision',['record_result'],'Record the source-only result. The same encoder is a future candidate; accuracy and total cost are still untested.'],
 ['Fresh-source quality and cost test',[],'Not run. Independently qualify fresh sources, targets, calibration, cost gates and the exact harness before any model test.']];
 nodes=defs.map(([t,keys,d])=>step(t,r.stages.filter(s=>keys.includes(s.name)),d));
 }else if((r.name||'').startsWith('representation-comparison-')){
 note='Source-only input checks. No model was scored or trained.';
 const defs=[
 ['Agree on preservation rules',['protocol_review'],'Researcher and independent verifier freeze one shared fact list and equal token accounting before curation.'],
 ['Write source-backed facts',['source_ledger'],'Account for every original definition and field without looking at requests, answers or token lengths.'],
 ['Independently check meaning',['semantic_review'],'Check operations, types, allowed values, conditions and unknowns in both formats. Software accounting alone cannot prove meaning.'],
 ['Count complete inputs',['token_accounting'],'Count exact sentences and full named-fact JSON, including keys and special tokens. Nothing is cut short.'],
 ['Check complete menus',['menu_coverage'],'Every original action must qualify for a full menu to qualify. Missing definitions and overflows stay visible.'],
 ['Qualify a new model test',['test_readiness'],'No model was run. A separate fresh-source evaluation design must be reviewed before testing again.']];
 nodes=defs.map(([t,keys,d])=>step(t,r.stages.filter(s=>keys.includes(s.name)),d));
 }else if((r.name||'').startsWith('input-diagnostic-')){
 const defs=[
 ['Verify compact inputs',['input_qualification'],'Verify the source-only compact-input subset, including unknowns and descriptions over the token limit.'],
 ['Verify reference cases',['reference_qualification'],'Verify independent enriched-contract targets and prescoring exclusions. These are selected training cases, not fresh gold.'],
 ['Score both input versions',['1-old','2-enriched','3-enriched','4-old'],'Run the unchanged original encoder in four fresh processes: old, enriched, enriched, old. Only action text changes.'],
 ['Compare individual choices',['comparison'],'Inspect each paired choice and repeat consistency. One supported reference cannot estimate accuracy or reliability.'],
 ['Check wider evidence',['confirmation_readiness'],'This tiny trace does not test the three strong schema omissions or qualify refusal, speed or deployment.'],
 ['Fresh-source confirmation',[],'No independent fresh-source model test was performed.']];
 nodes=defs.map(([t,keys,d])=>step(t,r.stages.filter(s=>keys.includes(s.name)),d));
 const scoring=nodes[2];if(scoring.raw.length>0&&scoring.raw.length<4&&scoring.status==='passed')scoring.status='pending';
 }else if(r.stages.some(s=>s.name==='label_audit')){
 const pilot=(r.name||'').startsWith('requirement-pilot-');
 const defs=pilot?[
 ['Check blind evidence',['label_audit'],'Verify independent requirement and capability judgments from requests and descriptions alone. These evidence states are not model predictions or gold labels.'],
 ['Check native schemas',['lineage_audit'],'After sealing visible reviews, compare selected training contracts with the native schemas. Hidden schema details were not available to the model.'],
 ['Check input sufficiency',['coverage_audit'],'Verify concrete omitted information and compact input prototypes. Parameter coverage does not guarantee a lossless full contract.'],
 ['Test evidence records',['contract_guard'],'Check bindings, literal evidence and complete requirement accounting. These are software checks, not semantic or accuracy guarantees.'],
 ['Check next experiment',['target_contract'],'Qualify a fixed, query-independent compact input rule before training or changing architecture. Preserve unknown and overflow cases.'],
 ['Train the next model',[],'No model training belongs to this feasibility pilot. This step has not run.']]:[
 ['Check blind labels',['label_audit'],'Verify two isolated reviews of every training request, with existing answers and model scores hidden. Agreement is not proof of correctness.'],
 ['Trace source links',['lineage_audit'],'Verify why source records share a training group. Shared tool names and menus can join different capabilities.'],
 ['Check training coverage',['coverage_audit'],'Count distinct requests, descriptions and menus; inspect repeated situations and required conditions.'],
 ['Test annotation rules',['contract_guard'],'Test an inactive guard for complete condition judgments, anchored evidence and unresolved intent. Software tests do not prove semantic truth.'],
 ['Check training readiness',['target_contract'],'A clarified target and new collection plan must be qualified before another model run. Existing labels and splits stay fixed.'],
 ['Train the next model',[],'No model training belongs to this audit. This step has not run.']];
 nodes=defs.map(([t,keys,d])=>step(t,r.stages.filter(s=>keys.includes(s.name)),d));
 }else if(r.stages.some(s=>s.name==='training_features')){
 const defs=[
 ['Read the training examples',['training_features'],'Use the original frozen model to read requests and actions. The action picker does not learn or change.'],
 ['Teach a refusal checker',['fit_refusal'],'Train a small checker on whether the selected action can really help. Hold out entire training families to inspect memorization.'],
 ['Read the calibration examples',['calibration_features'],'Read a separate group of examples without teaching the checker their answers.'],
 ['Check the refusal rule',['calibration'],'Find whether one cutoff can keep enough correct answers while limiting wrong answers and unsupported requests. Stop if none works.'],
 ['Check new examples',['development_features','development'],'Use the frozen cutoff on development examples. These have been inspected before, so they are exploratory evidence.'],
 ['Measure speed and size',['resource_verification'],'Only after quality passes, measure the complete request handler in fresh processes.'],
 ['Reserved evaluation',[],'The reserved evaluation is not available to this experiment runner.']];
 nodes=defs.map(([t,keys,d])=>step(t,r.stages.filter(s=>keys.includes(s.name)),d));
 }else if(['legacy_experiment','data_audit'].includes(r.kind)){
 note='These are recorded result checks. Their execution order was not recorded; the lines show grouping, not a timeline.';
 nodes=r.stages.map(s=>step(friendlyCheck(s.name),[s],'Check whether this recorded requirement met its target. Open the technical record for the original check name.'));
 }else nodes=definitions.map(([t,keys,d])=>step(t,r.stages.filter(s=>keys.includes(s.name)),d));
 // Preserve unknown stages rather than silently hiding future runner versions.
 const known=new Set(nodes.flatMap(n=>n.raw.map(s=>s.name)));
 for(const s of r.stages)if(!known.has(s.name))nodes.push(step(friendlyCheck(s.name),[s],'An additional recorded step from this run.'));
 if(r.kind==='experiment'&&!(r.name||'').startsWith('fresh256-phase1-')&&r.status==='candidate_rejected'&&Object.values(r.checks||{}).some(v=>v===false)){const quality=nodes.find(n=>n.raw.some(s=>s.name===(r.checks.development_reliability_passed===false?'development':'calibration')));if(quality){quality.status='blocked';quality.explanation='The scoring finished, but the model did not meet the required quality targets. This is a failed result check, not a software crash.';}}
 const stop=nodes.find(n=>['failed','blocked'].includes(n.status));
 for(const n of nodes)if(n.status==='unreached')n.explanation=stop?`This step did not run. The run stopped at “${stop.title}”. No result exists for this step.`:'No execution was recorded for this step.';
 return {nodes,note,stop,summary:statuses[r.status]||r.status};
}
function friendlyCheck(s){const k=s.replaceAll('_',' ').toLowerCase();const map={finite_gradients:'Learning calculations stayed valid',encoder_weight_changed:'The model actually changed',full_encoder_training:'The whole model could learn',token_limits_no_truncation:'No example was cut short',reload_score_equivalence:'Saved model gave the same scores',fresh_process_baseline_scoring:'Original model loaded independently',fresh_process_candidate_scoring:'Saved model loaded independently'};if(map[s])return map[s];if(k.includes('forced'))return 'Choose the correct action';if(k.includes('none')||k.includes('unsupported'))return 'Refuse when no action fits';if(k.includes('accepted')||k.includes('coverage'))return 'Answer enough useful requests';if(k.includes('latency'))return 'Answer quickly enough';if(k.includes('memory')||k.includes('size')||k.includes('parameter'))return 'Stay within the size limit';if(k.includes('context'))return 'Understand the request';if(k.includes('exact')||k.includes('agreement'))return 'Check every correct action';return k.charAt(0).toUpperCase()+k.slice(1);}
const api={flow,name,statuses,friendlyCheck};if(typeof module!=='undefined')module.exports=api;else root.YusFlow=api;
})(typeof window!=='undefined'?window:globalThis);
